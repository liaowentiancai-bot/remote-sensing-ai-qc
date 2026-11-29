import json
from pathlib import Path
from typing import Callable

from PIL import Image

from .store import WorkbenchStore


def inspect_scene(
    store: WorkbenchStore, scene_id: str, name: str, source: str,
    preflight: Callable[..., dict],
) -> dict:
    pan_path, ms_path = store.scene_paths(scene_id)
    report = preflight(pan_path, ms_path)
    import numpy as np
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.errors import RasterioError

    try:
        with rasterio.open(pan_path) as pan:
            factor = min(1.0, 960 / max(pan.width, pan.height))
            size = (max(1, round(pan.height * factor)), max(1, round(pan.width * factor)))
            values = pan.read(1, out_shape=size, masked=True, resampling=Resampling.average)
        valid = values.compressed()
        valid = valid[np.isfinite(valid)]
        if valid.size:
            lo, hi = np.percentile(valid, (2, 98))
            values = (values.astype(np.float64).filled(lo) - lo) / max(hi - lo, 1e-6)
            gray = np.nan_to_num(values.clip(0, 1))
            Image.fromarray((gray * 255).astype(np.uint8)).save(store.scene_dir(scene_id) / "preview.png")
    except RasterioError:
        pass
    return store.add_scene(scene_id, name, source, report)


def read_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    return value if isinstance(value, dict) else None
