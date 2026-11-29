import json
import uuid

from .store import Conflict, WorkbenchStore, timestamp


class ReviewStore:
    def __init__(self, store: WorkbenchStore) -> None:
        self.store = store
        with store.connect() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS vision_runs (
                    id TEXT PRIMARY KEY,
                    case_id TEXT NOT NULL,
                    mode TEXT NOT NULL CHECK (mode IN ('fused', 'pair', 'evidence')),
                    model TEXT NOT NULL,
                    model_revision TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'completed', 'failed')),
                    total INTEGER NOT NULL CHECK (total > 0),
                    processed INTEGER NOT NULL DEFAULT 0,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS vision_run_queue ON vision_runs(status, created_at, id);
                CREATE INDEX IF NOT EXISTS vision_case_runs ON vision_runs(case_id, created_at);
                CREATE UNIQUE INDEX IF NOT EXISTS vision_active_run
                    ON vision_runs(case_id, mode, model, model_revision)
                    WHERE status IN ('queued', 'running');
                CREATE TABLE IF NOT EXISTS vision_findings (
                    id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES vision_runs(id),
                    tile_index INTEGER NOT NULL,
                    label TEXT NOT NULL CHECK (label IN ('clear', 'seam', 'ghost', 'uncertain')),
                    box TEXT NOT NULL,
                    evidence TEXT NOT NULL,
                    source TEXT NOT NULL CHECK (source IN ('model', 'coverage')),
                    rule TEXT NOT NULL,
                    review TEXT CHECK (review IN ('confirmed', 'dismissed')),
                    reviewed_at TEXT,
                    UNIQUE(run_id, tile_index)
                );
                """
            )

    def submit(self, case_id: str, mode: str, model: str, revision: str, total: int) -> dict:
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                """
                SELECT id FROM vision_runs WHERE case_id = ? AND mode = ? AND model = ?
                    AND model_revision = ? AND status IN ('queued', 'running')
                """,
                (case_id, mode, model, revision),
            ).fetchone()
            if existing:
                run_id = existing["id"]
            else:
                run_id = uuid.uuid4().hex
                now = timestamp()
                db.execute(
                    """
                    INSERT INTO vision_runs (
                        id, case_id, mode, model, model_revision, status, total, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, 'queued', ?, ?, ?)
                    """,
                    (run_id, case_id, mode, model, revision, total, now, now),
                )
        return self.get(run_id)

    def _result(self, db, row) -> dict:
        run = dict(row)
        run["findings"] = [
            {**finding, "box": json.loads(finding["box"]), "rule": json.loads(finding["rule"])}
            for finding in db.execute(
                """
                SELECT id, tile_index, label, box, evidence, source, rule, review, reviewed_at
                FROM vision_findings WHERE run_id = ? ORDER BY tile_index
                """,
                (run["id"],),
            )
        ]
        return run

    def get(self, run_id: str) -> dict | None:
        with self.store.connect() as db:
            db.execute("BEGIN")
            row = db.execute("SELECT * FROM vision_runs WHERE id = ?", (run_id,)).fetchone()
            return self._result(db, row) if row else None

    def list(self, case_id: str, limit: int = 12) -> list[dict]:
        with self.store.connect() as db:
            db.execute("BEGIN")
            rows = db.execute(
                "SELECT * FROM vision_runs WHERE case_id = ? ORDER BY created_at DESC, id LIMIT ?",
                (case_id, limit),
            ).fetchall()
            return [self._result(db, row) for row in rows]

    def recover(self) -> None:
        with self.store.connect() as db:
            db.execute(
                "UPDATE vision_runs SET status = 'queued', processed = 0, updated_at = ? WHERE status = 'running'",
                (timestamp(),),
            )

    def claim(self) -> dict | None:
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT * FROM vision_runs WHERE status = 'queued' ORDER BY created_at, id LIMIT 1",
            ).fetchone()
            if row is None:
                return None
            db.execute(
                "UPDATE vision_runs SET status = 'running', updated_at = ? WHERE id = ?",
                (timestamp(), row["id"]),
            )
        return {**row, "status": "running"}

    def progress(self, run_id: str, processed: int) -> None:
        with self.store.connect() as db:
            db.execute(
                "UPDATE vision_runs SET processed = ?, updated_at = ? WHERE id = ? AND status = 'running'",
                (processed, timestamp(), run_id),
            )

    def finish(self, run_id: str, findings: list[dict]) -> None:
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            run = db.execute("SELECT status, total FROM vision_runs WHERE id = ?", (run_id,)).fetchone()
            if run is None or run["status"] != "running" or run["total"] != len(findings):
                raise Conflict("复核任务已变更，或检查区域不完整。")
            db.executemany(
                """
                INSERT INTO vision_findings (id, run_id, tile_index, label, box, evidence, source, rule)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        uuid.uuid4().hex, run_id, index, item["label"], json.dumps(item["box"]),
                        item["evidence"], item["source"], json.dumps(item["rule"], ensure_ascii=False, allow_nan=False),
                    )
                    for index, item in enumerate(findings)
                ],
            )
            db.execute(
                "UPDATE vision_runs SET status = 'completed', processed = total, updated_at = ? WHERE id = ?",
                (timestamp(), run_id),
            )

    def fail(self, run_id: str, error: str) -> None:
        with self.store.connect() as db:
            db.execute(
                "UPDATE vision_runs SET status = 'failed', error = ?, updated_at = ? WHERE id = ? AND status = 'running'",
                (error, timestamp(), run_id),
            )

    def adjudicate(self, run_id: str, finding_id: str, review: str) -> dict:
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                """
                SELECT r.status, f.review FROM vision_findings f
                JOIN vision_runs r ON r.id = f.run_id WHERE f.id = ? AND r.id = ?
                """,
                (finding_id, run_id),
            ).fetchone()
            if row is None:
                raise KeyError(finding_id)
            if row["status"] != "completed":
                raise Conflict("诊断完成后才能提交复核意见。")
            if row["review"] != review:
                now = timestamp()
                db.execute(
                    "UPDATE vision_findings SET review = ?, reviewed_at = ? WHERE id = ? AND run_id = ?",
                    (review, now, finding_id, run_id),
                )
                db.execute("UPDATE vision_runs SET updated_at = ? WHERE id = ?", (now, run_id))
        return self.get(run_id)
