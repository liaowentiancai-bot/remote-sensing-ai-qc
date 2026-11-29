import logging
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, FastAPI, HTTPException, Path as RoutePath
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict

from .review_cases import CASE_IMAGES, ReviewCatalog
from .review_runner import ReviewRunner, model_revision
from .review_store import ReviewStore
from .service import read_json
from .store import Conflict
from .vision import VisionReviewer


LOGGER = logging.getLogger(__name__)
Id = Annotated[str, RoutePath(pattern=r"^[0-9a-f]{32}$")]
CaseId = Annotated[str, RoutePath(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")]

_ISSUES = {
    "disabled": "本机视觉模型已停用。",
    "model_not_installed": "本机 Ollama 尚未安装所配置的视觉模型。",
    "model_not_vision": "所配置的本机模型不支持图像输入。",
    "model_not_local": "请选择已安装的本机视觉模型。",
    "runtime_unavailable": "本机 Ollama 暂不可用。",
}


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["fused", "pair", "evidence"] = "pair"


class VerdictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    review: Literal["confirmed", "dismissed"]


def start_review(app: FastAPI, data_dir: Path) -> ReviewRunner:
    app.state.review_configuration_issue = None
    try:
        reviewer = VisionReviewer.from_env()
    except ValueError:
        LOGGER.exception("Invalid local vision configuration")
        reviewer = VisionReviewer(model=None)
        app.state.review_configuration_issue = "视觉模型配置无效，请检查本机 Ollama 地址、模型名称和超时。"
    app.state.vision_reviewer = reviewer
    app.state.vision_catalog = ReviewCatalog(app.state.store, data_dir / "cases")
    app.state.vision_runs = ReviewStore(app.state.store)
    worker = ReviewRunner(app.state.vision_runs, app.state.vision_catalog, reviewer)
    worker.thread.start()
    return worker


def review_router(app: FastAPI, data_dir: Path) -> APIRouter:
    router = APIRouter(prefix="/api/vision", tags=["多模态影像复核"])

    def required_case(case_id: str) -> dict:
        case = app.state.vision_catalog.get(case_id)
        if case is None:
            raise HTTPException(404, "找不到待复核影像。")
        return case

    @router.get("/health")
    def health():
        status = app.state.vision_reviewer.status()
        return {
            "ready": status["available"],
            "model": status["model"],
            "device": "本地 Ollama" if status["provider"] == "ollama" else None,
            "digest": status.get("digest"),
            "issue": app.state.review_configuration_issue or _ISSUES.get(status["reason"], None),
        }

    @router.get("/cases")
    def list_cases():
        catalog = app.state.vision_catalog
        return {"items": [catalog.public(case) for case in catalog.list()]}

    @router.get("/cases/{case_id}")
    def case_details(case_id: CaseId):
        case = required_case(case_id)
        return {**app.state.vision_catalog.public(case), "runs": app.state.vision_runs.list(case_id)}

    @router.get("/cases/{case_id}/images/{filename}")
    def case_image(case_id: CaseId, filename: str):
        case = required_case(case_id)
        if filename not in CASE_IMAGES:
            raise HTTPException(404, "找不到影像预览。")
        return FileResponse(case["directory"] / filename, media_type="image/png")

    @router.post("/cases/from-job/{job_id}", status_code=201)
    def review_fusion_job(job_id: Id):
        if app.state.geo is None:
            raise HTTPException(503, "影像处理依赖不可用。")
        try:
            case = app.state.vision_catalog.add_job(job_id)
        except KeyError as exc:
            raise HTTPException(404, "找不到该融合任务。") from exc
        except Conflict as exc:
            raise HTTPException(409, str(exc)) from exc
        except (OSError, ValueError) as exc:
            LOGGER.exception("Could not read fusion output for visual review %s", job_id)
            raise HTTPException(422, "融合影像无法生成对照预览。") from exc
        return app.state.vision_catalog.public(case)

    @router.post("/cases/{case_id}/runs", status_code=202)
    def submit_run(case_id: CaseId, payload: RunRequest):
        case = required_case(case_id)
        status = app.state.vision_reviewer.status()
        if not status["available"]:
            raise HTTPException(503, health()["issue"] or "本机视觉模型暂不可用。")
        return app.state.vision_runs.submit(
            case_id, payload.mode, status["model"], model_revision(status), len(case["boxes"]),
        )

    @router.get("/runs/{run_id}")
    def run_details(run_id: Id):
        run = app.state.vision_runs.get(run_id)
        if run is None:
            raise HTTPException(404, "找不到视觉复核任务。")
        return run

    @router.patch("/runs/{run_id}/findings/{finding_id}")
    def update_verdict(run_id: Id, finding_id: Id, payload: VerdictRequest):
        try:
            return app.state.vision_runs.adjudicate(run_id, finding_id, payload.review)
        except KeyError as exc:
            raise HTTPException(404, "找不到该任务下的检查结果。") from exc
        except Conflict as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.get("/evaluation")
    def evaluation():
        for name in ("evaluation.json", "baseline.json"):
            report = read_json(data_dir / name)
            if report is not None:
                return {**report, "available": True, "files": {name: f"/api/vision/evaluation/files/{name}"}}
        return {"available": False}

    @router.get("/evaluation/files/{filename}")
    def evaluation_file(filename: str):
        if filename not in {"evaluation.json", "baseline.json"} or not (data_dir / filename).is_file():
            raise HTTPException(404, "找不到质检评测记录。")
        return FileResponse(data_dir / filename, media_type="application/json")

    return router
