import hashlib
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class Conflict(ValueError):
    pass


class ModelUnavailable(RuntimeError):
    pass


class WorkbenchStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = root / "workbench.sqlite3"
        with self.connect() as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS scenes (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    source TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('ready', 'review', 'rejected')),
                    details TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    scene_id TEXT NOT NULL REFERENCES scenes(id),
                    model_sha256 TEXT NOT NULL,
                    scale REAL NOT NULL,
                    tile_size INTEGER NOT NULL,
                    overlap INTEGER NOT NULL,
                    status TEXT NOT NULL CHECK (status IN (
                        'queued', 'running', 'succeeded', 'review', 'failed'
                    )),
                    progress REAL NOT NULL DEFAULT 0,
                    attempt INTEGER NOT NULL DEFAULT 0,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS jobs_queue ON jobs(status, created_at, id);
                CREATE TABLE IF NOT EXISTS job_submissions (
                    key TEXT PRIMARY KEY,
                    fingerprint TEXT NOT NULL,
                    job_ids TEXT NOT NULL
                );
                """
            )

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.db, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def scene_dir(self, scene_id: str) -> Path:
        return self.root / "scenes" / scene_id

    def scene_paths(self, scene_id: str) -> tuple[Path, Path]:
        directory = self.scene_dir(scene_id)
        return directory / "pan.tif", directory / "ms.tif"

    def add_scene(self, scene_id: str, name: str, source: str, details: dict) -> dict:
        with self.connect() as db:
            db.execute(
                "INSERT INTO scenes VALUES (?, ?, ?, ?, ?, ?)",
                (scene_id, name, source, details["status"], json.dumps(details), timestamp()),
            )
        return self.scene(scene_id)

    def _scene(self, row: sqlite3.Row) -> dict:
        scene = dict(row)
        details = json.loads(scene.pop("details"))
        scene["findings"] = details.get("findings", [])
        scene["preflight"] = details
        if (self.scene_dir(scene["id"]) / "preview.png").is_file():
            scene["preview_url"] = f"/api/scenes/{scene['id']}/preview"
        return scene

    def scene(self, scene_id: str) -> dict | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM scenes WHERE id = ?", (scene_id,)).fetchone()
        return self._scene(row) if row else None

    def scenes(self, limit: int = 100, offset: int = 0, *, ready_only: bool = False) -> list[dict]:
        with self.connect() as db:
            rows = db.execute(
                """
                SELECT * FROM scenes WHERE NOT ? OR status = 'ready'
                ORDER BY created_at DESC, id LIMIT ? OFFSET ?
                """,
                (ready_only, limit, offset),
            ).fetchall()
        return [self._scene(row) for row in rows]

    def submit(
        self, key: str, scene_ids: list[str], model_sha256: str | None, scale: float,
        tile_size: int, overlap: int,
    ) -> list[dict]:
        payload = (sorted(scene_ids), scale, tile_size, overlap)
        fingerprint = hashlib.sha256(json.dumps(payload).encode()).hexdigest()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            submitted = db.execute(
                "SELECT fingerprint, job_ids FROM job_submissions WHERE key = ?", (key,),
            ).fetchone()
            if submitted:
                if submitted["fingerprint"] != fingerprint:
                    raise Conflict("这个幂等键已用于另一组影像或推理参数。")
                ids = json.loads(submitted["job_ids"])
            else:
                if model_sha256 is None:
                    raise ModelUnavailable
                ids = []
                now = timestamp()
                for scene_id in scene_ids:
                    scene = db.execute(
                        "SELECT name, status FROM scenes WHERE id = ?", (scene_id,),
                    ).fetchone()
                    if scene is None:
                        raise KeyError(scene_id)
                    if scene["status"] != "ready":
                        raise Conflict(f"影像「{scene['name']}」的预检状态需要处理。")
                    job_id = uuid.uuid4().hex
                    db.execute(
                        """
                        INSERT INTO jobs (
                            id, scene_id, model_sha256, scale, tile_size, overlap,
                            status, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, 'queued', ?, ?)
                        """,
                        (job_id, scene_id, model_sha256, scale, tile_size, overlap, now, now),
                    )
                    ids.append(job_id)
                db.execute(
                    "INSERT INTO job_submissions VALUES (?, ?, ?)",
                    (key, fingerprint, json.dumps(ids)),
                )
        return [self.job(job_id) for job_id in ids]

    def artifact_dir(self, job: dict) -> Path:
        return self.root / "jobs" / job["id"] / str(job["attempt"])

    def _job(self, row: sqlite3.Row) -> dict:
        job = dict(row)
        published = job["status"] in {"succeeded", "review", "failed"}
        directory = self.artifact_dir(job)
        job["artifacts"] = {
            name: f"/api/jobs/{job['id']}/artifacts/{name}"
            for name in ("preview.png", "fused.tif", "report.json")
            if published and (job["status"] != "failed" or name == "report.json")
            and (directory / name).is_file()
        }
        return job

    def job(self, job_id: str) -> dict | None:
        with self.connect() as db:
            row = db.execute(
                """
                SELECT j.*, s.name AS scene_name FROM jobs j
                JOIN scenes s ON s.id = j.scene_id WHERE j.id = ?
                """,
                (job_id,),
            ).fetchone()
        return self._job(row) if row else None

    def jobs(self, limit: int = 100, offset: int = 0) -> list[dict]:
        with self.connect() as db:
            rows = db.execute(
                """
                SELECT j.*, s.name AS scene_name FROM jobs j
                JOIN scenes s ON s.id = j.scene_id
                ORDER BY j.created_at DESC, j.id LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
        return [self._job(row) for row in rows]

    def recover(self) -> int:
        with self.connect() as db:
            return db.execute(
                "UPDATE jobs SET status = 'queued', progress = 0, updated_at = ? WHERE status = 'running'",
                (timestamp(),),
            ).rowcount

    def claim(self) -> dict | None:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT id FROM jobs WHERE status = 'queued' ORDER BY created_at, id LIMIT 1",
            ).fetchone()
            if row is None:
                return None
            db.execute(
                """
                UPDATE jobs SET status = 'running', attempt = attempt + 1, updated_at = ?
                WHERE id = ?
                """,
                (timestamp(), row["id"]),
            )
        return self.job(row["id"])

    def advance(self, job: dict, progress: float) -> None:
        with self.connect() as db:
            db.execute(
                """
                UPDATE jobs SET progress = max(progress, ?), updated_at = ?
                WHERE id = ? AND attempt = ? AND status = 'running'
                """,
                (progress, timestamp(), job["id"], job["attempt"]),
            )

    def finish(self, job: dict, status: str, error: str | None = None) -> None:
        with self.connect() as db:
            db.execute(
                """
                UPDATE jobs SET status = ?, progress = CASE WHEN ? = 'succeeded' THEN 1 ELSE progress END,
                error = ?, updated_at = ? WHERE id = ? AND attempt = ? AND status = 'running'
                """,
                (status, status, error, timestamp(), job["id"], job["attempt"]),
            )

    def retry(self, job_id: str, model_sha256: str) -> dict:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT status, model_sha256 FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                raise KeyError(job_id)
            if row["status"] != "failed":
                raise Conflict("只有失败的任务可以重新排队。")
            if row["model_sha256"] != model_sha256:
                raise Conflict("当前权重版本与原任务不同，请创建新任务。")
            db.execute(
                "UPDATE jobs SET status = 'queued', progress = 0, error = NULL, updated_at = ? WHERE id = ?",
                (timestamp(), job_id),
            )
        return self.job(job_id)
