"""Import benchmark pixels using an explicitly non-geographic display grid."""

import argparse
import uuid
from pathlib import Path

import h5py
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin

from app import Settings
from geo import preflight
from workbench.runner import file_sha256
from workbench.service import inspect_scene
from workbench.store import WorkbenchStore


PIXEL_GRID = CRS.from_wkt(
    'LOCAL_CS["Benchmark display grid",LOCAL_DATUM["Unreferenced image pixels",0],'
    'UNIT["pixel",1],AXIS["Column",EAST],AXIS["Row",NORTH]]'
)


def write_raster(path: Path, values: np.ndarray, pixel_size: int, source: str) -> None:
    if not np.isfinite(values).all():
        raise ValueError("H5 sample contains non-finite pixels")
    with rasterio.open(
        path, "w", driver="GTiff", count=values.shape[0], height=values.shape[1],
        width=values.shape[2], dtype="float32", crs=PIXEL_GRID,
        transform=from_origin(0, values.shape[1] * pixel_size, pixel_size, pixel_size), nodata=-9999,
        compress="deflate",
    ) as raster:
        raster.write(values.astype(np.float32, copy=False))
        raster.update_tags(DATA_SOURCE=source, GEOGRAPHIC_POSITION="unavailable", GRID_KIND="engineering")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-file", type=Path, required=True)
    parser.add_argument("--indices", type=int, nargs="+", default=[0, 4, 7])
    parser.add_argument("--state-dir", type=Path, default=Settings.from_env().state_dir)
    args = parser.parse_args()
    if not args.data_file.is_file():
        parser.error("H5 file does not exist")
    sha256 = file_sha256(args.data_file)
    store = WorkbenchStore(args.state_dir)
    with h5py.File(args.data_file, "r") as dataset:
        pan = dataset["pan"]
        ms = dataset["ms"]
        if pan.ndim != 4 or ms.ndim != 4 or pan.shape[1] != 1 or ms.shape[1] != 8:
            parser.error("Expected NCHW PAN (one band) and MS (eight bands)")
        if len(pan) != len(ms) or pan.shape[2:] != tuple(side * 4 for side in ms.shape[2:]):
            parser.error("Expected paired PAN and MS at a 4:1 spatial ratio")
        if any(index < 0 or index >= len(pan) for index in args.indices):
            parser.error(f"Sample indices must be between 0 and {len(pan) - 1}")
        for index in args.indices:
            scene_id = uuid.uuid5(uuid.NAMESPACE_URL, f"ggpnet-pixel-grid:{sha256}:{index}").hex
            existing = store.scene(scene_id)
            if existing is not None:
                print(f"{scene_id} {existing['status']} {existing['name']} (existing)")
                continue
            directory = store.scene_dir(scene_id)
            directory.mkdir(parents=True, exist_ok=True)
            pan_path, ms_path = store.scene_paths(scene_id)
            source = f"h5_sha256={sha256}; sample_index={index}"
            write_raster(pan_path, pan[index], 1, source)
            write_raster(ms_path, ms[index], 4, source)
            scene = inspect_scene(store, scene_id, f"WV3 样本 {index:02d}", "归档 WV3 H5 · 像素坐标演示", preflight)
            print(f"{scene_id} {scene['status']} {scene['name']}")
            for finding in scene["findings"]:
                print(f"  {finding['code']}: {finding['message']}")


if __name__ == "__main__":
    main()
