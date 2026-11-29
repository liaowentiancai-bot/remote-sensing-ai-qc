import argparse
import csv
import json
import math
import re
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import PansharpeningDataset, describe_h5, file_sha256, subset_indices
from metrics import METRIC_NAMES, image_metrics
from model.inference import load_model, resolve_device, restore_model


def legacy_evaluation(args, device: torch.device) -> None:
    model = load_model(args.checkpoint, device)
    loader = DataLoader(
        PansharpeningDataset(args.data_file, args.scale),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    squared_error = 0.0
    value_count = 0

    with torch.no_grad():
        for lms, pan, target in loader:
            prediction = model(lms.to(device), pan.to(device))
            difference = prediction - target.to(device)
            squared_error += difference.square().sum().item()
            value_count += difference.numel()

    mse = squared_error / value_count
    rmse = math.sqrt(mse)
    psnr = float("inf") if mse == 0 else 10.0 * math.log10(1.0 / mse)
    print(f"samples={len(loader.dataset)} PSNR={psnr:.4f} RMSE={rmse:.6f}")


def named_checkpoint(value: str) -> tuple[str, Path]:
    name, delimiter, path = value.partition("=")
    if not delimiter or not path or not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", name):
        raise argparse.ArgumentTypeError("checkpoints must use NAME=PATH with a lowercase identifier")
    if name in {"lms", "gt", "pan", "sample_indices"}:
        raise argparse.ArgumentTypeError(f"{name} is reserved for an evaluation artifact")
    return name, Path(path)


def validate_holdout(checkpoint: dict, source: dict, selected: list[int], scale: float) -> dict:
    if "scale" in checkpoint and checkpoint["scale"] != scale:
        raise ValueError("evaluation scale differs from checkpoint training scale")
    data = checkpoint.get("data", {})
    summary = {}
    selected_ids = set(selected)
    for name, split in data.items():
        digest = split["source"]["sha256"]
        indices = split["indices"]
        if digest == source["sha256"] and selected_ids.intersection(indices):
            raise ValueError(f"held-out evaluation overlaps checkpoint {name} samples")
        summary[name] = {"sha256": digest, "sample_count": len(indices)}
    return summary


def _display(array: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    scaled = np.clip((array - lower[:, None, None]) / np.maximum(upper - lower, 1e-8)[:, None, None], 0, 1)
    return (np.moveaxis(scaled, 0, -1) * 255).astype(np.uint8)


def save_grid(path: Path, sample_ids: list[int], examples: dict[str, np.ndarray], names: list[str]) -> list[int]:
    from PIL import Image, ImageDraw

    bands = [4, 2, 1] if examples["gt"].shape[1] >= 5 else [0] * 3
    columns = ["pan", *names, "gt"]
    thumb = 160
    gap = 10
    row_height = thumb + 34
    titles = {"pan": "PAN", "lms": "LMS", "raw_pan": "Raw PAN", "sobel": "Sobel", "gt": "Reference GT"}
    canvas = Image.new("RGB", (gap + len(columns) * (thumb + gap), gap + len(sample_ids) * row_height), "#eef3f2")
    draw = ImageDraw.Draw(canvas)
    for row, sample_id in enumerate(sample_ids):
        y = gap + row * row_height
        lower, upper = np.quantile(examples["gt"][row, bands], [0.02, 0.98], axis=(1, 2))
        pan_limits = np.quantile(examples["pan"][row], [0.02, 0.98])
        for col, name in enumerate(columns):
            x = gap + col * (thumb + gap)
            title = titles.get(name, name)
            draw.text((x, y), f"#{sample_id}  {title}", fill="#203132")
            if name == "pan":
                pan = np.repeat(examples[name][row], 3, axis=0)
                pixels = _display(pan, np.repeat(pan_limits[0], 3), np.repeat(pan_limits[1], 3))
            else:
                pixels = _display(examples[name][row, bands], lower, upper)
            image = Image.fromarray(pixels)
            image.thumbnail((thumb, thumb), Image.Resampling.BILINEAR)
            canvas.paste(image, (x, y + 18))
    canvas.save(path)
    return [channel + 1 for channel in bands]


def _json_number(value: float | None) -> float | None:
    return value if value is not None and math.isfinite(value) else None


def compare_models(args, device: torch.device, specs: list[tuple[str, Path]]) -> None:
    source = describe_h5(args.data_file)
    selected = subset_indices(source["sample_count"], args.max_samples, args.subset_seed)
    dataset = PansharpeningDataset(args.data_file, args.scale, indices=selected)
    models = {}
    metadata = {"lms": {"checkpoint": None}}
    for name, path in specs:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        training = validate_holdout(checkpoint, source, selected, args.scale)
        models[name] = restore_model(checkpoint, device)
        metadata[name] = {
            "checkpoint": str(path.resolve()), "checkpoint_sha256": file_sha256(path),
            "checkpoint_epoch": checkpoint.get("epoch"), "model_config": checkpoint["model_config"],
            "training": training or None,
        }

    rows = []
    samples = {name: [] for name in ("pan", "lms", *models, "gt")}
    artifact_count = min(args.preview_count, len(dataset))
    offset = 0
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    with torch.inference_mode():
        for lms, pan, gt in loader:
            predictions = {"lms": lms.numpy()}
            if models:
                lms_device, pan_device = lms.to(device), pan.to(device)
                for name, model in models.items():
                    predictions[name] = model(lms_device, pan_device).clamp(0, 1).cpu().numpy()
            gt = gt.numpy()
            pan = pan.numpy()
            for batch_index, target in enumerate(gt):
                sample_index = selected[offset]
                for name, prediction in predictions.items():
                    measured = image_metrics(prediction[batch_index], target, ratio=args.ratio)
                    rows.append({"sample_index": sample_index, "model": name, **measured})
                if offset < artifact_count:
                    for name, prediction in predictions.items():
                        samples[name].append(prediction[batch_index])
                    samples["pan"].append(pan[batch_index])
                    samples["gt"].append(target)
                offset += 1

    for name, info in metadata.items():
        model_rows = [row for row in rows if row["model"] == name]
        for metric in METRIC_NAMES:
            values = [row[metric] for row in model_rows if row[metric] is not None]
            info[metric] = _json_number(fmean(values)) if values else None
        print(name, json.dumps({metric: info[metric] for metric in METRIC_NAMES}))

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=["sample_index", "model", *METRIC_NAMES])
        writer.writeheader()
        writer.writerows(rows)
    arrays = {name: np.stack(images) for name, images in samples.items()}
    shown = selected[:artifact_count]
    np.savez_compressed(output / "samples.npz", sample_indices=np.asarray(shown), **arrays)
    display_bands = save_grid(output / "preview.png", shown, arrays, ["lms", *models])
    summary = {
        "sample_count": len(selected), "sample_indices": selected, "dataset": source,
        "models": metadata, "files": {"metrics_csv": "metrics.csv", "samples_npz": "samples.npz", "preview_png": "preview.png"},
        "protocol": {
            "task": "reduced-resolution full-reference pansharpening", "ratio": args.ratio,
            "dn_scale": args.scale, "subset_seed": args.subset_seed, "device": str(device),
            "aggregation": "arithmetic mean of per-image metric values", "data_range": 1.0,
            "normalization": "clip input and reference DN to [0,dn_scale]; normalize and clip predictions to [0,1]",
            "sam": "mean angle in degrees, excluding zero reference spectra; zero prediction on valid truth is 90 degrees",
            "ergas": "ratio-aware per-band error excluding zero-mean truth bands",
            "holdout": "recorded matching-file split overlap is rejected; scene independence requires additional provenance",
            "preview_rgb_bands_one_based": display_bands, "preview_sample_indices": shown,
            "preview_stretch": "shared GT channel 2–98th percentiles per sample; PAN has its own stretch",
        },
    }
    (output / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-file", required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--compare", action="append", type=named_checkpoint, default=[])
    parser.add_argument("--output-dir")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--subset-seed", type=int, default=3047)
    parser.add_argument("--preview-count", type=int, default=4)
    parser.add_argument("--scale", type=float, default=2047.0)
    parser.add_argument("--ratio", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if min(args.batch_size, args.preview_count, args.ratio) < 1:
        parser.error("batch size, preview count and scale ratio must be positive")
    if not args.output_dir and not args.checkpoint:
        parser.error("--checkpoint is required for legacy evaluation; use --output-dir for a comparison")
    if (args.compare or args.max_samples is not None) and not args.output_dir:
        parser.error("--compare and --max-samples require --output-dir")
    device = resolve_device(args.device)
    if not args.output_dir:
        legacy_evaluation(args, device)
        return
    specs = [("model", args.checkpoint)] if args.checkpoint else []
    specs.extend(args.compare)
    if len(specs) != len({name for name, _ in specs}):
        parser.error("comparison names must be unique")
    compare_models(args, device, specs)


if __name__ == "__main__":
    main()
