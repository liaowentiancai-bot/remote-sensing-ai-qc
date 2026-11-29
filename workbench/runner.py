import hashlib
import json
import logging
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

from .store import WorkbenchStore


LOGGER = logging.getLogger(__name__)


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def exclusive_worker(path: Path):
    """Prevent independent server processes from recovering another worker's jobs."""
    with path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class JobRunner:
    def __init__(
        self, store: WorkbenchStore, model, model_sha256: str,
        run_scene: Callable[..., dict],
    ) -> None:
        self.store = store
        self.model = model
        self.model_sha256 = model_sha256
        self.run_scene = run_scene
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True, name="ggpnet-inference")

    def loop(self) -> None:
        try:
            with exclusive_worker(self.store.root / ".worker.lock"):
                recovered = self.store.recover()
                if recovered:
                    LOGGER.info("Recovered %s interrupted jobs", recovered)
                while not self.stop.is_set():
                    try:
                        job = self.store.claim()
                        if job is not None:
                            self.perform(job)
                            continue
                    except Exception:
                        LOGGER.exception("Inference queue iteration failed")
                    self.stop.wait(0.4)
        except OSError:
            LOGGER.info("Inference queue already has a worker")

    def perform(self, job: dict) -> None:
        if job["model_sha256"] != self.model_sha256:
            self.store.finish(job, "failed", "原模型权重已更改，请使用当前版本创建新任务。")
            return

        artifact_dir = self.store.artifact_dir(job)
        last_update = 0.0

        def progress(done: int, total: int) -> None:
            nonlocal last_update
            if self.stop.is_set():
                raise InterruptedError("Worker is shutting down")
            now = time.monotonic()
            if total > 0 and (done == total or now - last_update >= 0.4):
                self.store.advance(job, min(done / total, 0.99))
                last_update = now

        try:
            artifact_dir.mkdir(parents=True, exist_ok=False)
            pan, ms = self.store.scene_paths(job["scene_id"])
            report = self.run_scene(
                pan, ms, artifact_dir, self.model, tile_size=job["tile_size"],
                overlap=job["overlap"], scale=job["scale"], progress=progress,
            )
            report["job_id"] = job["id"]
            report["scene_id"] = job["scene_id"]
            report["scene_source"] = self.store.scene(job["scene_id"])["source"]
            report["model_sha256"] = self.model_sha256
            report["attempt"] = job["attempt"]
            target = artifact_dir / "report.json"
            temporary = artifact_dir / "report.tmp"
            temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            temporary.replace(target)
            if report.get("status") == "review":
                self.store.finish(job, "review", "质检结果需要人工复核。")
            elif report.get("status") == "completed" and (artifact_dir / "fused.tif").is_file():
                self.store.finish(job, "succeeded")
            else:
                self.store.finish(job, "failed", "推理未生成可交付的影像，请查看报告。")
        except InterruptedError:
            if not self.stop.is_set():
                LOGGER.exception("Job %s was interrupted", job["id"])
                self.store.finish(job, "failed", "推理被中断，可以重新排队。")
        except Exception:
            LOGGER.exception("Job %s failed", job["id"])
            self.store.finish(job, "failed", "推理失败，请确认输入和当前计算资源后重试。")
