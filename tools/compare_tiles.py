"""Compare tile and whole-region predictions on the same bounded PAN grid."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import rasterio
import torch

from geo import preflight, run_scene
from model.inference import load_model, resolve_device


def _timed_run(args, model, device, output, tile_size, halo):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    report = run_scene(args.pan, args.ms, output, model, tile_size=tile_size, overlap=halo, scale=args.scale)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = perf_counter() - started
    if report["status"] != "completed":
        raise RuntimeError(f"Fusion could not complete: {report['status']}")
    return {
        "tile_size": tile_size,
        "halo_pixels_per_edge": halo,
        "core_size": report["parameters"]["core_size"],
        "processed_tiles": report["processing"]["processed_tiles"],
        "pipeline_wall_seconds": elapsed,
        "cuda_peak_allocated_mib": (
            torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
        ),
    }


def _summary(delta, selection):
    values = delta[:, selection]
    return {
        "valid_pixels": int(selection.sum()),
        "mean_absolute_delta": float(values.mean()) if values.size else None,
        "p95_absolute_delta": float(np.percentile(values, 95)) if values.size else None,
        "p99_absolute_delta": float(np.percentile(values, 99)) if values.size else None,
        "max_absolute_delta": float(values.max()) if values.size else None,
    }


def _delta(whole_path, tiled_path, core_size, seam_radius, scale):
    with rasterio.open(whole_path) as whole, rasterio.open(tiled_path) as tiled:
        if (whole.crs, whole.transform, whole.shape, whole.count) != (
            tiled.crs, tiled.transform, tiled.shape, tiled.count,
        ):
            raise ValueError("Comparison runs did not produce the same grid")
        a = whole.read(masked=True)
        b = tiled.read(masked=True)
    valid = ~(np.ma.getmaskarray(a) | np.ma.getmaskarray(b)).any(axis=0)
    delta = np.abs(b.filled(0) - a.filled(0)) / scale
    height, width = valid.shape
    seams = np.zeros((height, width), dtype=bool)
    for x in range(core_size, width, core_size):
        seams[:, max(0, x - seam_radius):x + seam_radius] = True
    for y in range(core_size, height, core_size):
        seams[max(0, y - seam_radius):y + seam_radius, :] = True
    return {
        "overall": _summary(delta, valid),
        "seam": _summary(delta, valid & seams),
        "interior": _summary(delta, valid & ~seams),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pan", type=Path, required=True)
    parser.add_argument("--ms", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Path to the JSON report")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=2, help="PyTorch CPU thread limit")
    parser.add_argument("--tile-size", type=int, default=128)
    parser.add_argument("--halos", nargs="+", type=int, default=[16, 32])
    parser.add_argument("--seam-radius", type=int, default=2, help="Compare this many pixels on either side of every core boundary")
    parser.add_argument("--scale", type=float, default=2047.0)
    args = parser.parse_args()
    if args.threads < 1 or args.seam_radius < 1 or not np.isfinite(args.scale) or args.scale <= 0:
        parser.error("threads, seam radius and scale must be positive")
    if any(not 0 <= 2 * halo < args.tile_size for halo in args.halos):
        parser.error("each halo must be nonnegative and smaller than half the tile size")

    source = preflight(args.pan, args.ms)
    if source["status"] != "ready":
        parser.error(f"the scene needs a ready preflight, got {source['status']}")
    window = source["overlap"]["window"]
    height, width = window["height"], window["width"]
    if max(height, width) > 1024:
        parser.error("whole-region comparison is limited to 1024 × 1024 overlap pixels")

    torch.set_num_threads(args.threads)
    device = resolve_device(args.device)
    model = load_model(args.checkpoint, device)
    with args.checkpoint.open("rb") as checkpoint:
        checkpoint_sha256 = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent, prefix=".compare-") as directory:
        scratch = Path(directory)
        whole = _timed_run(args, model, device, scratch / "whole", max(height, width), 0)
        experiments = []
        for index, halo in enumerate(args.halos):
            output = scratch / f"tiled-{index}"
            metrics = _timed_run(args, model, device, output, args.tile_size, halo)
            metrics["normalized_absolute_delta"] = _delta(
                scratch / "whole" / "fused.tif", output / "fused.tif",
                metrics["core_size"], args.seam_radius, args.scale,
            )
            experiments.append(metrics)

    report = {
        "coordinate_kind": source["coordinate_kind"],
        "pan_file": str(args.pan),
        "ms_file": str(args.ms),
        "pan_provenance": source["pan"]["provenance"],
        "ms_provenance": source["ms"]["provenance"],
        "overlap_width": width,
        "overlap_height": height,
        "band_count": source["ms"]["band_count"],
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": checkpoint_sha256,
        "device": str(device),
        "torch_version": torch.__version__,
        "torch_cpu_threads": args.threads,
        "dn_scale": args.scale,
        "seam_radius_pixels": args.seam_radius,
        "timing_scope": "Single sequential run per setup, whole region first. Includes preflight, inference, writing, and QC.",
        "comparison_scope": "Per-band absolute tiled minus whole-region difference on common valid pixels, divided by DN scale. Whole-region prediction is not ground truth.",
        "cuda_memory_scope": "PyTorch peak allocated memory including resident model during each pipeline run. Null on CPU.",
        "whole_region": whole,
        "tiled": experiments,
    }
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=args.output.parent, prefix=".compare-report-", delete=False,
    ) as temporary:
        json.dump(report, temporary, ensure_ascii=False, indent=2, allow_nan=False)
    Path(temporary.name).replace(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
