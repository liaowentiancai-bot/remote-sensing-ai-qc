import importlib
import logging
import os
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, BinaryIO

from fastapi import FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from workbench.agent import SceneAgent, rule_draft
from workbench.review_api import review_router, start_review
from workbench.runner import JobRunner, file_sha256
from workbench.service import inspect_scene, read_json
from workbench.store import Conflict, ModelUnavailable, WorkbenchStore


ROOT = Path(__file__).resolve().parent
LOGGER = logging.getLogger(__name__)
Id = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$")]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
EVIDENCE_FILES = {"metrics.json", "metrics.csv", "preview.png"}


@dataclass(frozen=True)
class Settings:
    state_dir: Path = ROOT / "outputs" / "workbench"
    checkpoint: Path = ROOT / "outputs" / "wv3-pilot" / "raw_pan" / "best.pt"
    evaluation_dir: Path = ROOT / "outputs" / "wv3-pilot" / "eval"
    device: str = "auto"
    max_file_bytes: int = 512 * 1024 * 1024
    ollama_url: str = ""
    ollama_model: str = ""
    vision_data_dir: Path = ROOT / "outputs" / "vision-calibration"

    @classmethod
    def from_env(cls):
        defaults = cls()
        return cls(
            state_dir=Path(os.getenv("GGP_STATE_DIR", defaults.state_dir)).resolve(),
            checkpoint=Path(os.getenv("GGP_CHECKPOINT", defaults.checkpoint)).resolve(),
            evaluation_dir=Path(os.getenv("GGP_EVALUATION_DIR", defaults.evaluation_dir)).resolve(),
            device=os.getenv("GGP_DEVICE", defaults.device),
            max_file_bytes=int(os.getenv("GGP_MAX_FILE_BYTES", defaults.max_file_bytes)),
            ollama_url=os.getenv("GGP_OLLAMA_URL", defaults.ollama_url),
            ollama_model=os.getenv("GGP_OLLAMA_MODEL", defaults.ollama_model),
            vision_data_dir=Path(os.getenv("YINGJIAN_DATA_DIR", defaults.vision_data_dir)).resolve(),
        )


class SubmitJobs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scene_ids: list[Id] = Field(min_length=1, max_length=20)
    tile_size: int = Field(default=256, ge=64, le=1024)
    overlap: int = Field(default=32, ge=0, le=128)
    scale: float = Field(default=2047.0, gt=0, le=65535, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_parameters(self):
        if len(set(self.scene_ids)) != len(self.scene_ids):
            raise ValueError("每景影像在同一个批次里只能出现一次。")
        if self.overlap * 2 >= self.tile_size:
            raise ValueError("边缘余量必须小于分块大小的一半。")
        return self


class PlanRequest(BaseModel):
    message: Text
    scene_ids: list[Id] = Field(default_factory=list, max_length=20)


class ExplainRequest(BaseModel):
    job_id: Id
    message: Text = "说明这个任务的质检结果"


def save_upload(file: BinaryIO, path: Path, max_bytes: int) -> None:
    total = 0
    with path.open("xb") as destination:
        while chunk := file.read(1024 * 1024):
            if not total and chunk[:4] not in {b"II\x2a\x00", b"MM\x00\x2a", b"II\x2b\x00", b"MM\x00\x2b"}:
                raise HTTPException(422, "请上传 TIFF 或 BigTIFF 影像。")
            total += len(chunk)
            if total > max_bytes:
                raise HTTPException(413, f"单个文件超过 {max_bytes // (1024 * 1024)} MiB。")
            destination.write(chunk)
    if not total:
        raise HTTPException(422, "上传的影像文件为空。")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    scene_agent = SceneAgent(settings.ollama_url, settings.ollama_model)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.store = WorkbenchStore(settings.state_dir)
        vision_worker = start_review(app, settings.vision_data_dir)
        app.state.geo = None
        app.state.model_sha256 = None
        app.state.model_device = None
        app.state.model_guidance = None
        app.state.model_issue = "未配置可用的模型权重。"
        runner = None
        try:
            app.state.geo = importlib.import_module("geo")
        except ImportError:
            LOGGER.exception("GeoTIFF runtime failed to load")
            app.state.model_issue = "影像处理依赖不可用。"
        if app.state.geo is not None and settings.checkpoint.is_file():
            try:
                from model.inference import load_model

                sha256 = file_sha256(settings.checkpoint)
                model = load_model(settings.checkpoint, device=settings.device)
                app.state.model_sha256 = sha256
                app.state.model_device = str(next(model.parameters()).device)
                app.state.model_guidance = getattr(model.config, "guidance", "sobel")
                app.state.model_issue = None
                runner = JobRunner(app.state.store, model, sha256, app.state.geo.run_scene)
                runner.thread.start()
            except Exception:
                LOGGER.exception("Checkpoint failed to load")
                app.state.model_sha256 = None
                app.state.model_issue = "模型权重加载失败，请核对模型配置与运行设备。"
        try:
            yield
        finally:
            vision_worker.stop.set()
            vision_worker.thread.join(timeout=10)
            if runner is not None:
                runner.stop.set()
                runner.thread.join(timeout=10)

    app = FastAPI(title="遥感影像融合与质检", version="2.0.0", lifespan=lifespan)
    app.include_router(review_router(app, settings.vision_data_dir))

    @app.get("/api/health")
    def health():
        return {
            "model_ready": app.state.model_sha256 is not None,
            "model_sha256": app.state.model_sha256,
            "model_device": app.state.model_device,
            "model_guidance": app.state.model_guidance,
            "model_issue": app.state.model_issue,
            "geo_ready": app.state.geo is not None,
            "agent_ready": True,
            "agent_mode": "ollama" if scene_agent.configured else "rules",
        }

    @app.get("/api/scenes")
    def list_scenes(limit: int = Query(100, ge=1, le=100), offset: int = Query(0, ge=0)):
        return {"items": app.state.store.scenes(limit, offset)}

    @app.post("/api/scenes", status_code=201)
    def add_scene(
        name: Annotated[str, Form(min_length=1, max_length=120)],
        pan: Annotated[UploadFile, File()],
        ms: Annotated[UploadFile, File()],
    ):
        if app.state.geo is None:
            raise HTTPException(503, "影像处理依赖不可用。")
        name = name.strip()
        if not name:
            raise HTTPException(422, "请填写影像名称。")
        store = app.state.store
        scene_id = uuid.uuid4().hex
        scene_dir = store.scene_dir(scene_id)
        scene_dir.mkdir(parents=True)
        pan_path, ms_path = store.scene_paths(scene_id)
        try:
            save_upload(pan.file, pan_path, settings.max_file_bytes)
            save_upload(ms.file, ms_path, settings.max_file_bytes)
            return inspect_scene(store, scene_id, name, "本地 GeoTIFF 上传", app.state.geo.preflight)
        except Exception:
            for path in (pan_path, ms_path, scene_dir / "preview.png"):
                path.unlink(missing_ok=True)
            scene_dir.rmdir()
            raise

    @app.get("/api/scenes/{scene_id}/preview")
    def scene_preview(scene_id: Id):
        scene = app.state.store.scene(scene_id)
        if scene is None or "preview_url" not in scene:
            raise HTTPException(404, "该影像暂无预览。")
        return FileResponse(app.state.store.scene_dir(scene_id) / "preview.png", media_type="image/png")

    @app.get("/api/jobs")
    def list_jobs(limit: int = Query(100, ge=1, le=100), offset: int = Query(0, ge=0)):
        return {"items": app.state.store.jobs(limit, offset)}

    @app.post("/api/jobs", status_code=202)
    def submit_jobs(
        payload: SubmitJobs,
        key: Annotated[str, Header(alias="Idempotency-Key", pattern=r"^[A-Za-z0-9._-]{1,96}$")],
    ):
        try:
            jobs = app.state.store.submit(
                key, payload.scene_ids, app.state.model_sha256, payload.scale, payload.tile_size, payload.overlap,
            )
        except KeyError as exc:
            raise HTTPException(404, "至少一景影像不在工作台中。") from exc
        except ModelUnavailable as exc:
            raise HTTPException(503, app.state.model_issue) from exc
        except Conflict as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"items": jobs}

    def require_job(job_id: str) -> dict:
        job = app.state.store.job(job_id)
        if job is None:
            raise HTTPException(404, "找不到该任务。")
        return job

    @app.get("/api/jobs/{job_id}")
    def job_details(job_id: Id):
        job = require_job(job_id)
        job["report"] = (
            read_json(app.state.store.artifact_dir(job) / "report.json") if "report.json" in job["artifacts"] else None
        )
        return job

    @app.post("/api/jobs/{job_id}/retry", status_code=202)
    def retry_job(job_id: Id):
        if app.state.model_sha256 is None:
            raise HTTPException(503, app.state.model_issue)
        try:
            return app.state.store.retry(job_id, app.state.model_sha256)
        except KeyError as exc:
            raise HTTPException(404, "找不到该任务。") from exc
        except Conflict as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/jobs/{job_id}/artifacts/{filename}")
    def job_artifact(job_id: Id, filename: str):
        job = require_job(job_id)
        if filename not in job["artifacts"]:
            raise HTTPException(404, "该产物尚未发布。")
        path = app.state.store.artifact_dir(job) / filename
        return FileResponse(path, filename=filename, content_disposition_type="inline" if filename == "preview.png" else "attachment")

    @app.get("/api/evaluation")
    def evaluation():
        summary = read_json(settings.evaluation_dir / "metrics.json")
        if summary is None:
            return {"available": False}
        if isinstance(summary.get("dataset"), dict) and isinstance(summary["dataset"].get("path"), str):
            summary["dataset"]["path"] = Path(summary["dataset"]["path"]).name
        for result in summary.get("models", {}).values():
            if isinstance(result.get("checkpoint"), str):
                result["checkpoint"] = Path(result["checkpoint"]).name
        links = {
            name: f"/api/evaluation/files/{name}" for name in sorted(EVIDENCE_FILES)
            if (settings.evaluation_dir / name).is_file()
        }
        return {**summary, "available": True, "files": links}

    @app.get("/api/evaluation/files/{filename}")
    def evaluation_file(filename: str):
        if filename not in EVIDENCE_FILES or not (settings.evaluation_dir / filename).is_file():
            raise HTTPException(404, "找不到该实验产物。")
        return FileResponse(settings.evaluation_dir / filename)

    @app.post("/api/agent/plan")
    def plan(payload: PlanRequest):
        empty_draft = {"available": False, "scene_ids": [], "tile_size": 256, "overlap": 32}
        if payload.scene_ids:
            scenes = [app.state.store.scene(scene_id) for scene_id in payload.scene_ids]
            if any(scene is None for scene in scenes):
                raise HTTPException(404, "至少一景影像不在工作台中。")
        else:
            scenes = app.state.store.scenes(limit=40)
        if scene_agent.configured:
            try:
                draft = scene_agent.plan(payload.message, scenes)
            except (ValueError, RuntimeError, KeyError):
                LOGGER.warning("Agent draft was invalid", exc_info=True)
            except Exception:
                LOGGER.warning("Agent service was unavailable", exc_info=True)
            else:
                return {**empty_draft, **draft.model_dump(), "available": True, "mode": "ollama"}
        rule_scenes = scenes if payload.scene_ids else app.state.store.scenes(limit=21, ready_only=True)
        draft = rule_draft(payload.message, rule_scenes, has_selection=bool(payload.scene_ids))
        return {**empty_draft, **draft.model_dump(), "available": bool(draft.scene_ids), "mode": "rules"}

    @app.post("/api/agent/explain")
    def explain(payload: ExplainRequest):
        job = job_details(payload.job_id)
        report = job["report"] or {}
        preflight = report.get("preflight", {})
        evidence = [*preflight.get("findings", []), *report.get("findings", [])]
        if evidence:
            message = f"影像「{job['scene_name']}」的报告记录了 {len(evidence)} 条检查证据。"
        elif job["error"]:
            message = job["error"]
        else:
            message = "任务暂未记录可引用的质检异常。"
        return {"message": message, "available": bool(report), "evidence": evidence, "job_id": job["id"]}

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(ROOT / "static" / "index.html", headers={"Cache-Control": "no-cache"})

    app.mount("/static", StaticFiles(directory=ROOT / "static", check_dir=False), name="static")
    return app


app = create_app()
