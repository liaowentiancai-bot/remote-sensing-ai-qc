import json
import math
import re
import tempfile
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from .store import Conflict, WorkbenchStore


CASE_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}\Z")
CASE_IMAGES = {"original.png", "fused.png"}
REVIEW_SIZE = 512


def _box_is_valid(box, width: int, height: int) -> bool:
    if not isinstance(box, list) or len(box) != 4 or any(type(value) is not int for value in box):
        return False
    x, y, w, h = box
    return 0 <= x < width and 0 <= y < height and 0 < w <= width - x and 0 < h <= height - y


def overlapping_boxes(width: int, height: int) -> list[list[int]]:
    tile_width = math.ceil(width * 0.625) if width > 160 else width
    tile_height = math.ceil(height * 0.625) if height > 160 else height
    xs = sorted({0, width - tile_width})
    ys = sorted({0, height - tile_height})
    return [[x, y, tile_width, tile_height] for y in ys for x in xs]


class ReviewCatalog:
    def __init__(self, store: WorkbenchStore, calibration: Path) -> None:
        self.store = store
        self.imported = store.root / "vision-cases"
        self.imported.mkdir(parents=True, exist_ok=True)
        self.calibration = calibration

    def _load_case(self, root: Path, case_id: str) -> dict | None:
        directory = root / case_id
        manifest = directory / "case.json"
        if not manifest.is_file():
            return None
        try:
            raw = json.loads(manifest.read_text(encoding="utf-8"))
            width, height = raw["width"], raw["height"]
            if raw["id"] != case_id or not (
                type(width) is int and 1 <= width <= 1024 and type(height) is int and 1 <= height <= 1024
            ):
                return None
            boxes = raw.get("boxes", [raw.get("candidate_bbox", [0, 0, width, height])])
            if not 1 <= len(boxes) <= 12 or not all(_box_is_valid(box, width, height) for box in boxes):
                return None
            if not all((directory / filename).is_file() for filename in CASE_IMAGES | {"arrays.npz"}):
                return None
            scale = float(raw.get("scale", 2047.0))
            if not math.isfinite(scale) or scale <= 0:
                return None
            return {
                "id": case_id,
                "name": raw["name"],
                "source": raw["source"],
                "kind": raw["kind"],
                "job_id": raw.get("job_id"),
                "width": width,
                "height": height,
                "boxes": boxes,
                "scale": scale,
                "directory": directory,
            }
        except (KeyError, TypeError, ValueError, OSError):
            return None

    def get(self, case_id: str) -> dict | None:
        if not CASE_ID.fullmatch(case_id):
            return None
        return self._load_case(self.imported, case_id) or self._load_case(self.calibration, case_id)

    def list(self) -> list[dict]:
        cases = []
        for directory in (self.calibration, self.imported):
            if directory.is_dir():
                for candidate in sorted(directory.iterdir()):
                    case = self.get(candidate.name)
                    if case is not None:
                        cases.append(case)
        return cases

    @staticmethod
    def public(case: dict) -> dict:
        keys = ("id", "name", "source", "kind", "job_id", "width", "height")
        route = f"/api/vision/cases/{case['id']}/images"
        return {**{key: case[key] for key in keys}, "original_url": f"{route}/original.png", "fused_url": f"{route}/fused.png"}

    def add_job(self, job_id: str) -> dict:
        job = self.store.job(job_id)
        if job is None:
            raise KeyError(job_id)
        if job["status"] not in {"succeeded", "review"} or "fused.tif" not in job["artifacts"]:
            raise Conflict("该融合任务暂未生成可复核的影像。")
        case_id = uuid.uuid5(uuid.NAMESPACE_URL, f"yingjian:{job_id}:{job['attempt']}:{job['model_sha256']}").hex
        existing = self.get(case_id)
        if existing is not None:
            return existing

        scene = self.store.scene(job["scene_id"])
        pan_path, ms_path = self.store.scene_paths(job["scene_id"])
        fused_path = self.store.artifact_dir(job) / "fused.tif"
        from geo import _scale_preview

        pan, lms, fused = _sample_job(pan_path, ms_path, fused_path)
        width, height = fused.shape[2], fused.shape[1]
        rgb = [4, 2, 1]
        manifest = {
            "id": case_id, "name": job["scene_name"],
            "source": f"融合任务 · {scene['source']}", "kind": "scene", "job_id": job_id,
            "width": width, "height": height, "boxes": overlapping_boxes(width, height),
            "scale": job["scale"],
        }
        with tempfile.TemporaryDirectory(dir=self.imported, prefix=".import-") as scratch:
            staging = Path(scratch) / case_id
            staging.mkdir()
            Image.fromarray(_scale_preview(lms[rgb], lms[rgb])).save(staging / "original.png")
            Image.fromarray(_scale_preview(fused[rgb], lms[rgb])).save(staging / "fused.png")
            np.savez_compressed(staging / "arrays.npz", pan=pan, lms=lms, fused=fused, scale=job["scale"])
            (staging / "case.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            try:
                staging.rename(self.imported / case_id)
            except OSError:
                existing = self.get(case_id)
                if existing is None:
                    raise
                return existing
        return self.get(case_id)


def _sample_job(pan_path: Path, ms_path: Path, fused_path: Path) -> tuple[np.ndarray, ...]:
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import Affine

    from geo import _read, _vrt

    with rasterio.open(fused_path) as fused, rasterio.open(pan_path) as pan, rasterio.open(ms_path) as ms:
        factor = min(1.0, REVIEW_SIZE / max(fused.height, fused.width))
        width, height = max(1, round(factor * fused.width)), max(1, round(factor * fused.height))
        transform = fused.transform * Affine.scale(fused.width / width, fused.height / height)
        with _vrt(pan, fused.crs, transform, width, height, Resampling.average) as p:
            pan_values = _read(p)
        with _vrt(ms, fused.crs, transform, width, height, Resampling.bilinear) as m:
            ms_values = _read(m)
        with _vrt(fused, fused.crs, transform, width, height, Resampling.average) as f:
            fused_values = _read(f)
    return pan_values, ms_values, fused_values
