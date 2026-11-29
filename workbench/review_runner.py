import logging
import threading

from .review_cases import ReviewCatalog, _box_is_valid
from .review_store import ReviewStore
from .runner import exclusive_worker
from .vision import VisionInvalidResponse, VisionReviewer, VisionUnavailable
from .vision_cases import RULES, analyze_candidate, candidate_context, candidate_images, load_case


LOGGER = logging.getLogger(__name__)
PROTOCOL_VERSION = "crop-review-v1"


def model_revision(status: dict) -> str:
    return f"{PROTOCOL_VERSION}:{status.get('digest') or 'unresolved'}"


class ReviewRunner:
    def __init__(self, store: ReviewStore, catalog: ReviewCatalog, reviewer: VisionReviewer) -> None:
        self.store = store
        self.catalog = catalog
        self.reviewer = reviewer
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True, name="yingjian-review")

    def loop(self) -> None:
        try:
            with exclusive_worker(self.store.store.root / ".vision-worker.lock"):
                self.store.recover()
                while not self.stop.is_set():
                    try:
                        run = self.store.claim()
                        if run:
                            self.perform(run)
                            continue
                    except Exception:
                        LOGGER.exception("Vision queue iteration failed")
                    self.stop.wait(0.35)
        except OSError:
            LOGGER.info("Another server already owns the vision worker lock")

    def perform(self, run: dict) -> None:
        run_id = run["id"]
        try:
            status = self.reviewer.status()
            if not status["available"]:
                raise VisionUnavailable(status["reason"])
            if status["model"] != run["model"] or model_revision(status) != run["model_revision"]:
                self.store.fail(run_id, "视觉模型版本已变更，请用当前版本发起新的复核。")
                return

            case = self.catalog.get(run["case_id"])
            if case is None or len(case["boxes"]) != run["total"]:
                self.store.fail(run_id, "待复核影像或候选区域已变更。")
                return
            pan, lms, fused, scale = load_case(case["directory"])
            if fused.shape[1:] != (case["height"], case["width"]) or scale != case["scale"]:
                raise ValueError("Review manifest differs from paired arrays")
            findings = []
            for box in case["boxes"]:
                if self.stop.is_set():
                    return
                x, y, width, height = box
                crop = (slice(None), slice(y, y + height), slice(x, x + width))
                arrays = (pan[crop], lms[crop], fused[crop])
                analysis = analyze_candidate(*arrays, scale=scale)
                relative_box = analysis.get("roi")
                if _box_is_valid(relative_box, width, height):
                    col, row, extent_x, extent_y = relative_box
                    analysis["box"] = [x + col, y + row, extent_x, extent_y]
                if min(width, height) < 24 or analysis["signals"]["valid_fraction"] < RULES["minimum_valid_fraction"]:
                    result = {"label": "uncertain", "evidence": analysis["evidence"], "source": "coverage"}
                else:
                    images = candidate_images(*arrays, scale=scale)
                    selected = [images["fused"]] if run["mode"] == "fused" else images["pair"]
                    result = self.reviewer.classify(selected, candidate_context(run["mode"], analysis))
                    result["source"] = "model"
                findings.append({**result, "box": box, "rule": analysis})
                self.store.progress(run_id, len(findings))
            if not self.stop.is_set():
                self.store.finish(run_id, findings)
        except VisionInvalidResponse:
            self.store.fail(run_id, "本地模型返回了无效结构，复核结果未发布。")
        except VisionUnavailable:
            self.store.fail(run_id, "本地视觉模型不可用或处理超时，请确认服务状态后重试。")
        except Exception:
            LOGGER.exception("Vision run %s failed", run_id)
            self.store.fail(run_id, "复核未完成，请检查影像和本地运行日志。")
