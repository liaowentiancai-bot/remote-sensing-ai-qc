"""Measure tiled fusion on the documented native-grid WorldView-3 crop."""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter

import numpy as np
import rasterio
from rasterio.windows import Window
import torch

from geo import run_scene
from model.inference import load_model, resolve_device
from tools.compare_tiles import _delta
from tools.fetch_worldview_scene import RATIO, file_sha256


def _peak_cuda(device):
    if device.type != "cuda":
        return None
    return {
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20,
    }


def _seam_summary(stitching):
    samples = stitching["samples"]
    weight = sum(sample["valid_comparison_pixels"] for sample in samples)
    summaries = {"sampled_boundary_count": len(samples), "valid_pixel_pairs": weight}
    for field in ("cross_boundary_mae_dn", "nearby_mae_dn"):
        summaries[f"weighted_{field}"] = (
            sum(sample[field] * sample["valid_comparison_pixels"] for sample in samples) / weight
            if weight else None
        )
    cross, nearby = (summaries[f"weighted_{field}_mae_dn"] for field in ("cross_boundary", "nearby"))
    summaries["cross_to_nearby_ratio"] = cross / nearby if nearby else None
    return summaries


def _measured_run(pan, ms, output, model, device, tile_size, halo, scale, show_progress=False):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    def progress(completed, requested):
        if completed == 1 or completed == requested or completed % 25 == 0:
            print(f"{completed}/{requested} tile cores traversed", flush=True)

    forward_calls = 0

    def record_forward(_module, _inputs, _output):
        nonlocal forward_calls
        forward_calls += 1

    counter = model.register_forward_hook(record_forward)
    started = perf_counter()
    try:
        details = run_scene(
            pan, ms, output, model, tile_size=tile_size, overlap=halo, scale=scale,
            progress=progress if show_progress else None,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    finally:
        counter.remove()
    elapsed = perf_counter() - started
    peaks = _peak_cuda(device)
    if details["status"] != "completed":
        raise RuntimeError(f"Fusion status {details['status']}; inspect {output / 'report.json'}")
    fused = output / details["artifacts"]["fused"]
    return {
        "pipeline_wall_seconds": elapsed,
        "cuda_memory": peaks,
        "parameters": details["parameters"],
        "processing": details["processing"],
        "model_forward_calls": forward_calls,
        "output": details["output"],
        "output_size_bytes": fused.stat().st_size,
        "seams": _seam_summary(details["stitching_diagnostic"]),
    }


def _copy_subwindow(path, target, window):
    with rasterio.open(path) as source:
        profile = {**source.profile, "width": int(window.width), "height": int(window.height),
                   "transform": source.window_transform(window)}
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(target, "w", **profile) as output:
            output.write(source.read(window=window))
            output.write_mask(source.dataset_mask(window=window))
            output.descriptions = source.descriptions
            output.update_tags(**source.tags())


def _compare_crop(pan, ms, scratch, model, device, size, core_size, actual_halo, scale):
    with rasterio.open(pan) as source:
        x = (source.width - size) // (2 * RATIO) * RATIO
        y = (source.height - size) // (2 * RATIO) * RATIO
    crop_pan, crop_ms = scratch / "pan.tif", scratch / "ms.tif"
    _copy_subwindow(pan, crop_pan, Window(x, y, size, size))
    _copy_subwindow(ms, crop_ms, Window(x // RATIO, y // RATIO, size // RATIO, size // RATIO))
    whole = _measured_run(crop_pan, crop_ms, scratch / "whole", model, device, size, 0, scale)
    experiments = []
    seam_radius = 2
    for halo in dict.fromkeys((0, actual_halo)):
        output = scratch / f"halo-{halo}"
        measured = _measured_run(crop_pan, crop_ms, output, model, device, core_size + 2 * halo, halo, scale)
        measured["normalized_absolute_delta"] = _delta(
            scratch / "whole" / "fused.tif", output / "fused.tif", core_size, seam_radius, scale,
        )
        experiments.append(measured)
    return {
        "pan_window_within_benchmarked_crop_xywh": [x, y, size, size],
        "comparison_scope": "Same crop and checkpoint. Fixed tile core grid across halos. Whole-crop output is a numerical reference and supplies no fused ground truth.",
        "comparison_units": "Absolute per-band differences divided by the selected source DN normalization, limited to common valid pixels.",
        "seam_radius_in_pan_pixels": seam_radius,
        "whole_crop": whole, "tiled": experiments,
    }


def _write_json(report, path):
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, prefix=".benchmark-", delete=False) as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
    Path(handle.name).replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path("outputs/large-scene/source"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/large-scene"))
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/wv3-pilot/raw_pan/best.pt"))
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--halo", type=int, default=32)
    parser.add_argument("--reference-crop-size", type=int, default=1024, help="Zero skips the reference-crop test")
    parser.add_argument("--scale", type=float, default=10000.0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.threads < 1 or not 0 <= 2 * args.halo < args.tile_size or not math.isfinite(args.scale) or args.scale <= 0:
        parser.error("invalid thread, halo, tile size or DN scale")
    size = args.reference_crop_size
    core_size = args.tile_size - 2 * args.halo
    if size and (size <= core_size or size > 1024 or size % RATIO):
        parser.error("reference crop must be a multiple of four, above the core size and at most 1024")

    started = perf_counter()
    source = json.loads((args.source_dir / "source.json").read_text(encoding="utf-8"))
    paths = {name: args.source_dir / source["crops"][name]["file"] for name in ("pan", "ms")}
    for name, path in paths.items():
        if file_sha256(path) != source["crops"][name]["sha256"]:
            raise ValueError(f"{name.upper()} crop does not match its recorded provenance")
    if size > min(source["crops"]["pan"]["shape_yx"]):
        parser.error("reference crop does not fit inside the benchmarked scene")
    checkpoint_hash = file_sha256(args.checkpoint)
    torch.set_num_threads(args.threads)
    device = resolve_device(args.device)
    load_started = perf_counter()
    model = load_model(args.checkpoint, device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    load_seconds = perf_counter() - load_started

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "tiled"
    tiled = _measured_run(paths["pan"], paths["ms"], output, model, device, args.tile_size, args.halo, args.scale,
                          show_progress=True)
    reference = None
    if size:
        with TemporaryDirectory(dir=args.output_dir, prefix=".reference-crop-") as directory:
            reference = _compare_crop(paths["pan"], paths["ms"], Path(directory), model, device, size, core_size,
                                      args.halo, args.scale)
    scope = (
        "The full native raster extent of one published WorldView-3 ARD asset pair and its source coverage mask."
        if source.get("scope") == "whole_asset" else "One contiguous native-grid window from one WorldView-3 acquisition."
    )
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "scope": scope,
        "source": source,
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": checkpoint_hash,
        "model_config": vars(model.config),
        "radiometry": "The atmospheric-compensated ARD assets use a different product encoding from the archived 11-bit training inputs. This benchmark uses the 10,000 DN observed source ceiling to avoid input clipping. Accuracy against fused ground truth was not evaluated.",
        "runtime": {
            "device": str(device), "torch_version": str(torch.__version__), "compiled_cuda_version": torch.version.cuda,
            "cuda_device": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "cuda_device_total_mib": torch.cuda.get_device_properties(device).total_memory / 2**20
            if device.type == "cuda" else None,
            "gdal_version": rasterio.__gdal_version__, "torch_cpu_threads": args.threads,
        },
        "measurement_scope": {
            "pipeline_wall_seconds": "One sequential run with no inference warm-up. Includes preflight, windowed reads, CUDA inference, GeoTIFF writes, spectral/seam diagnostics and preview. Separately measured model load and source acquisition are excluded.",
            "cuda_memory": "PyTorch peak allocated and reserved CUDA memory including resident model weights. Driver/context overhead and other processes are excluded. No reported CUDA memory on CPU.",
            "seams": "Weighted means from the pipeline's sampled tile boundaries and adjacent in-tile jumps. Both can contain genuine scene edges. The bounded crop also compares with the single-pass prediction.",
        },
        "model_load_seconds": load_seconds,
        "benchmark_wall_seconds": perf_counter() - started,
        "tiled_scene": tiled,
        "reference_crop": reference,
        "artifacts": {
            "fused": str(output / "fused.tif"), "preview": str(output / "preview.png"),
            "pipeline_report": str(output / "report.json"),
        },
    }
    path = args.output_dir / "benchmark.json"
    _write_json(report, path)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
