"""Run the actual FastAPI fusion workflow on a small, offline CPU fixture."""

import argparse
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import numpy as np
import rasterio
import torch
from fastapi.testclient import TestClient
from PIL import Image
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

from app import Settings, create_app
from geo import NODATA, WV3_BANDS
from model.network import GGPNet, GGPNetConfig


CRS = "EPSG:32650"
PAN_TRANSFORM = from_origin(500_000, 4_200_000, 1, 1)
PAN_SHAPE = (112, 128)
DEMO_SEED = 2026
ARTIFACTS = ("fused.tif", "preview.png", "report.json")


def texture(height: int, width: int, spacing: float) -> np.ndarray:
    y, x = (np.indices((height, width)) + 0.5) * spacing - 0.5
    values = 650 + 160 * np.sin(x * 0.54) + 125 * np.cos(y * 0.62)
    values += 280 * np.exp(-((x - 11)**2 + (y - 16)**2) / 10)
    values += 150 * np.exp(-((x - 23)**2 + (y - 7)**2) / 6)
    return values


def write_fixture(path: Path, data: np.ndarray, transform, bands: tuple[str, ...]) -> None:
    with rasterio.open(
        path, "w", driver="GTiff", width=data.shape[2], height=data.shape[1],
        count=data.shape[0], dtype="uint16", crs=CRS, transform=transform, nodata=65535,
    ) as dataset:
        dataset.write(data.astype(np.uint16))
        dataset.descriptions = bands
        dataset.update_tags(
            SCENE_ID="synthetic-cpu-smoke", DATA_ORIGIN="Procedurally generated smoke fixture",
            SYNTHETIC_GEOREFERENCE="true",
        )


def prepare_fixture(workspace: Path) -> tuple[Path, Path, Path]:
    height, width = PAN_SHAPE
    pan = texture(height, width, 0.25)[None]
    coarse = texture(height // 4, width // 4, 1)
    ms = np.stack([coarse * (0.8 + band * 0.05) + band * 7 for band in range(len(WV3_BANDS))])
    pan[:, :4, :4] = 65535
    ms[:, 4:6, 4:6] = 65535
    pan_path, ms_path, checkpoint = (workspace / name for name in ("pan.tif", "ms.tif", "untrained-demo.pt"))
    write_fixture(pan_path, pan, PAN_TRANSFORM, ("Panchromatic",))
    write_fixture(ms_path, ms, from_origin(500_000, 4_200_000, 4, 4), WV3_BANDS)
    config = GGPNetConfig(ms_channels=8, feature_channels=4, iterations=1, blocks_per_stage=1, guidance="raw_pan")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(DEMO_SEED)
        model = GGPNet(config)
    torch.save({"model_config": vars(config), "model_state": model.state_dict()}, checkpoint)
    return pan_path, ms_path, checkpoint


def wait_for_job(client: TestClient, job_id: str) -> dict:
    deadline = monotonic() + 30
    while True:
        job = client.get(f"/api/jobs/{job_id}").raise_for_status().json()
        if job["status"] == "succeeded":
            return job
        if job["status"] not in {"queued", "running"}:
            raise RuntimeError(f"Sample job {job['status']}: {job['error']}")
        if monotonic() >= deadline:
            raise RuntimeError("Sample job did not complete within 30 seconds")
        sleep(0.1)


def download_sample(workspace: Path) -> dict[str, bytes]:
    pan, ms, checkpoint = prepare_fixture(workspace)
    settings = Settings(
        state_dir=workspace / "state", checkpoint=checkpoint, device="cpu",
        evaluation_dir=workspace / "evaluation", vision_data_dir=workspace / "vision",
    )
    with TestClient(create_app(settings)) as client:
        health = client.get("/api/health").raise_for_status().json()
        if not health["model_ready"] or health["model_device"] != "cpu":
            raise RuntimeError(f"Sample model failed to start on CPU: {health['model_issue']}")
        with pan.open("rb") as pan_file, ms.open("rb") as ms_file:
            scene = client.post(
                "/api/scenes", data={"name": "Synthetic CPU smoke sample"},
                files={"pan": ("pan.tif", pan_file, "image/tiff"), "ms": ("ms.tif", ms_file, "image/tiff")},
            ).raise_for_status().json()
        if scene["status"] != "ready":
            raise RuntimeError(f"Sample scene failed preflight: {scene['preflight']['findings']}")
        (queued,) = client.post(
            "/api/jobs", headers={"Idempotency-Key": "synthetic-cpu-smoke"},
            json={"scene_ids": [scene["id"]], "tile_size": 64, "overlap": 8},
        ).raise_for_status().json()["items"]
        job = wait_for_job(client, queued["id"])
        if job["report"]["status"] != "completed" or job["report"]["model_sha256"] != health["model_sha256"]:
            raise RuntimeError("Job report does not match the completed CPU model run")
        return {
            name: client.get(job["artifacts"][name]).raise_for_status().content
            for name in ARTIFACTS
        }


def validate_artifacts(artifacts: dict[str, bytes]) -> None:
    with MemoryFile(artifacts["fused.tif"]) as memory, memory.open() as raster:
        if (
            raster.crs != rasterio.crs.CRS.from_string(CRS) or raster.transform != PAN_TRANSFORM
            or raster.shape != PAN_SHAPE or raster.count != 8 or raster.descriptions != WV3_BANDS
            or raster.nodata != NODATA
        ):
            raise RuntimeError("The fused GeoTIFF did not preserve the expected CRS, PAN grid, bands, or NoData")
        mask = raster.dataset_mask()
        if not np.any(mask == 0) or not np.any(mask == 255):
            raise RuntimeError("The fused GeoTIFF did not retain a mix of valid and NoData pixels")
    with Image.open(BytesIO(artifacts["preview.png"])) as preview:
        preview.verify()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/smoke-sample"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    with TemporaryDirectory(prefix="ggpnet-smoke-", dir=args.output_dir.resolve()) as directory:
        artifacts = download_sample(Path(directory))
        validate_artifacts(artifacts)
    for name, data in artifacts.items():
        (args.output_dir / name).write_bytes(data)
    height, width = PAN_SHAPE
    print(f"CPU smoke passed: synthetic input, untrained demo weights, {width}x{height} pixels, 8 bands, {CRS}")
    for name in ARTIFACTS:
        print(args.output_dir / name)


if __name__ == "__main__":
    main()
