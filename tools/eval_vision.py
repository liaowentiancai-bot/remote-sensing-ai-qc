"""Build labeled WV3 pixel calibration cases and compare rule and vision review."""

import argparse
import hashlib
import json
import random
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

from workbench.vision_cases import (
    RULES, analyze_candidate, candidate_context, candidate_images, load_case, read_geo_candidate,
)


LABELS = ("clear", "seam", "ghost")
MODES = ("fused", "pair", "evidence")
SCALE = 2047.0
DATASET_VERSION = "wv3-injected-calibration-1"


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    Path(stream.name).replace(path)


def _archive_jobs(state_dir, limit):
    found = set()
    for path in sorted((state_dir / "jobs").glob("*/*/report.json")):
        report = _read_json(path)
        scene_id = report.get("scene_id")
        if (
            not isinstance(scene_id, str) or scene_id in found or report.get("status") != "completed"
            or report.get("coordinate_kind") != "engineering" or not report.get("pan", {}).get("provenance", {}).get("data_source")
        ):
            continue
        scene = state_dir / "scenes" / scene_id
        if not all(path.is_file() for path in (scene / "pan.tif", scene / "ms.tif", path.parent / "fused.tif")):
            continue
        found.add(scene_id)
        yield scene, path.parent / "fused.tif", report
        if len(found) >= limit:
            return


def _inject(fused, label, source_index, scale):
    height, width = fused.shape[1:]
    if label == "clear":
        return fused.copy(), None, {
            "operation": "none",
            "meaning": "Unmodified fusion control. No human defect-free annotation or field reference.",
        }
    if label == "seam":
        output = fused.copy()
        horizontal = bool(source_index % 2)
        amplitude = (0.040, -0.045, 0.052)[source_index % 3]
        offset = round((height if horizontal else width) * 0.52)
        if horizontal:
            output[:, offset:, :] += amplitude * scale
            bbox = [0, offset - 2, width, 4]
        else:
            output[:, :, offset:] += amplitude * scale
            bbox = [offset - 2, 0, 4, height]
        return np.clip(output, 0, scale), bbox, {
            "operation": "radiometric_step", "axis": "horizontal" if horizontal else "vertical",
            "offset_px": offset, "amplitude_normalized": amplitude,
        }

    x0, y0, x1, y1 = round(width * 0.16), round(height * 0.14), round(width * 0.84), round(height * 0.84)
    dx, dy = ((3, -2), (-4, 1), (2, 3))[source_index % 3]
    weight = np.zeros((height, width), dtype=np.float32)
    distance_x = np.minimum(np.arange(x1 - x0) + 1, np.arange(x1 - x0, 0, -1))
    distance_y = np.minimum(np.arange(y1 - y0) + 1, np.arange(y1 - y0, 0, -1))
    strength = 0.45
    weight[y0:y1, x0:x1] = strength * np.minimum(np.minimum(distance_y[:, None], distance_x) / 5, 1)
    shifted = np.roll(fused, (dy, dx), axis=(1, 2))
    output = np.where((weight > 0) & np.isfinite(shifted), fused * (1 - weight) + shifted * weight, fused)
    return np.clip(output, 0, scale), [x0, y0, x1 - x0, y1 - y0], {
        "operation": "localized_shifted_copy_blend", "shift_x_px": dx, "shift_y_px": dy,
        "blend_fraction": strength, "feather_px": 5,
    }


def _save_case(root, entry, pan, lms, fused, scale):
    directory = root / "cases" / entry["id"]
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / "arrays.npz", pan=pan, lms=lms, fused=fused, scale=np.float64(scale))
    image_set = candidate_images(pan, lms, fused, scale=scale)
    for name, image in zip(("pan", "lms", "fused"), image_set["pair"]):
        image.save(directory / f"{name}.png")
    image_set["pair"][1].save(directory / "original.png")
    _write_json(directory / "case.json", entry)


def build_dataset(root, state_dir, max_scenes=3, seed=20261127):
    cases = []
    for source_index, (scene, fused_path, report) in enumerate(_archive_jobs(state_dir, max_scenes)):
        width = report["output"]["width"]
        height = report["output"]["height"]
        w, h = min(width, 120), min(height, 120)
        if min(w, h) < 32:
            continue
        source_window = ((width - w) // 2, (height - h) // 2, w, h)
        pan, lms, raw_fused = read_geo_candidate(scene / "pan.tif", scene / "ms.tif", fused_path, source_window)
        source_provenance = report["pan"]["provenance"]
        with fused_path.open("rb") as stream:
            fused_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        labels = list(LABELS)
        random.Random(seed + source_index).shuffle(labels)
        for label in labels:
            identifier = hashlib.sha256(
                f"{DATASET_VERSION}:{seed}:{scene.name}:{fused_sha}:{source_window}:{label}".encode()
            ).hexdigest()[:16]
            fused, defect_bbox, injection = _inject(raw_fused, label, source_index, SCALE)
            entry = {
                "id": identifier,
                "name": f"WV3 校准裁片 {len(cases) + 1:02d}",
                "kind": "calibration",
                "source": "归档 WV3 H5 像素 · 工程坐标 · 程序注入校准",
                "width": w, "height": h, "scale": SCALE, "label": label,
                "label_provenance": "deterministic_injected_defect" if label != "clear" else "unmodified_control",
                "candidate_bbox": [0, 0, w, h],
                "defect_bbox": defect_bbox,
                "images": {name: f"{name}.png" for name in ("original", "fused", "pan", "lms")},
                "arrays": "arrays.npz",
                "provenance": {
                    "source_scene_id": scene.name,
                    "source_job_id": report.get("job_id"),
                    "source_model_sha256": report.get("model_sha256"),
                    "source_fused_sha256": fused_sha,
                    "source_image_tags": source_provenance,
                    "source_window": list(source_window),
                    "coordinate_kind": report["coordinate_kind"],
                    "injection": injection,
                },
            }
            _save_case(root, entry, pan, lms, fused, SCALE)
            cases.append(identifier)
    if not cases:
        raise RuntimeError("No eligible completed archived WV3 pixel-grid jobs found.")
    manifest = {
        "dataset_version": DATASET_VERSION,
        "seed": seed,
        "case_ids": cases,
        "case_count": len(cases),
        "label_definition": (
            "Truth records only the perturbation applied to archived WV3 fusion pixels. "
            "The clear class is an unmodified control. These are engineering-grid calibration cases, without human or field labels."
        ),
        "roi_order": "[x, y, width, height] in candidate pixels. Defect ROI is for evidence verification only.",
    }
    _write_json(root / "manifest.json", manifest)
    return manifest


def summarize(predictions):
    per_class = {}
    for label in LABELS:
        tp = sum(row["prediction"] == label and row["truth"] == label for row in predictions)
        fp = sum(row["prediction"] == label and row["truth"] != label for row in predictions)
        fn = sum(row["prediction"] != label and row["truth"] == label for row in predictions)
        per_class[label] = _metrics(tp, fp, fn)
    tp, fp, fn = (sum(per_class[label][key] for label in ("seam", "ghost")) for key in ("tp", "fp", "fn"))
    count = len(predictions)
    reviews = sum(row["prediction"] == "uncertain" for row in predictions)
    manual_candidates = sum(row["prediction"] != "clear" for row in predictions)
    return {
        "count": count,
        "reviews": reviews,
        "review_rate": reviews / count if count else None,
        "manual_candidates": manual_candidates,
        "coverage": (count - reviews) / count if count else None,
        "by_class": per_class,
        "defect_micro": _metrics(tp, fp, fn),
    }


def _metrics(tp, fp, fn):
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
    }


def _assisted(rules, evidence):
    combined = []
    for rule, model in zip(rules, evidence, strict=True):
        if rule["case_id"] != model["case_id"] or rule["truth"] != model["truth"]:
            raise ValueError("Cannot combine results from different evaluation cases")
        inputs = {"rules": rule["prediction"], "evidence": model["prediction"]}
        positives = set(inputs.values()) & {"seam", "ghost"}
        if len(positives) == 1:
            prediction = next(iter(positives))
        elif len(positives) == 2 or "uncertain" in inputs.values():
            prediction = "uncertain"
        else:
            prediction = "clear"
        combined.append({
            "case_id": rule["case_id"], "truth": rule["truth"], "prediction": prediction,
            "evidence": f"规则={inputs['rules']}，视觉证据模式={inputs['evidence']}。",
            "inputs": inputs,
        })
    return combined


def derive_workload(report):
    """Recompute counters and assisted outcomes without making another model request."""
    methods = {
        name: {**method, "metrics": summarize(method["samples"])}
        for name, method in report["methods"].items() if name != "assisted"
    }
    if "rules" in methods and "evidence" in methods:
        samples = _assisted(methods["rules"]["samples"], methods["evidence"]["samples"])
        methods["assisted"] = {"metrics": summarize(samples), "samples": samples}
    return {
        **report,
        "manual_workload_counting": (
            "Manual candidates count all non-clear results, including explicit defect flags and uncertain results. "
            "Reviews count uncertain results only. This is routing workload, not completed human assessment."
        ),
        "assisted_policy": (
            "Offline union of rules and the evidence context on the same case. One distinct positive type retains its label. "
            "Conflicting positive types or uncertainty without a positive become uncertain. "
            "Clear requires both methods to report clear. No further inference or human response is simulated."
        ),
        "methods": methods,
    }


def evaluate(root, modes=(), max_cases=None):
    manifest = _read_json(root / "manifest.json")
    cases = manifest["case_ids"][:max_cases]
    reviewer = None
    if modes:
        from workbench.vision import VisionInvalidResponse, VisionReviewer, VisionUnavailable

        reviewer = VisionReviewer.from_env()
    methods = dict.fromkeys(("rules", *modes))
    methods = {method: [] for method in methods}
    for case_id in cases:
        directory = root / "cases" / case_id
        metadata = _read_json(directory / "case.json")
        pan, lms, fused, scale = load_case(directory)
        started = perf_counter()
        analysis = analyze_candidate(pan, lms, fused, scale=scale)
        row = {"case_id": case_id, "truth": metadata["label"]}
        methods["rules"].append({
            **row, "prediction": analysis["label"], "evidence": analysis["evidence"],
            "signals": analysis["signals"], "roi": analysis["roi"], "seconds": perf_counter() - started,
        })
        if reviewer is None:
            continue
        images = candidate_images(pan, lms, fused, scale=scale)
        for mode in modes:
            panels = [images["fused"]] if mode == "fused" else images["pair"]
            started = perf_counter()
            try:
                result = reviewer.classify(panels, candidate_context(mode, analysis))
                prediction = result["label"]
                evidence = result["evidence"]
                exception = None
            except (VisionInvalidResponse, VisionUnavailable) as error:
                prediction, evidence, exception = "uncertain", "", type(error).__name__
            methods[mode].append({
                **row, "prediction": prediction, "evidence": evidence,
                "error": exception, "seconds": perf_counter() - started,
            })
    return derive_workload({
        "dataset": manifest,
        "evaluated_case_ids": cases,
        "benchmark_scope": "Controlled calibration, not external validation. All methods use the same cases within this report.",
        "rule_thresholds": RULES,
        "review_counting": "Uncertain results are separately counted as reviews and count as FN for missed true class. Wrong defect types incur FP and FN.",
        "model": reviewer.status() if reviewer is not None else None,
        "methods": {method: {"samples": rows} for method, rows in methods.items()},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("outputs/vision-calibration"))
    parser.add_argument("--state-dir", type=Path, default=Path("outputs/workbench"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--derive-from", type=Path, help="Add workload metrics to a saved report without making model calls")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--max-scenes", type=int, default=3)
    parser.add_argument("--max-cases", type=int)
    parser.add_argument("--modes", choices=MODES, nargs="+", default=[])
    args = parser.parse_args()
    if args.max_scenes < 1 or (args.max_cases is not None and args.max_cases < 1):
        parser.error("scene and case limits must be positive")
    if len(set(args.modes)) != len(args.modes):
        parser.error("repeated evaluation modes")
    if args.derive_from is not None:
        if args.build or args.modes or args.max_cases is not None:
            parser.error("deriving from a saved report cannot rebuild, subset or rerun it")
        report = derive_workload(_read_json(args.derive_from))
        output = args.output or args.derive_from
    else:
        if args.build:
            build_dataset(args.dataset_dir, args.state_dir, args.max_scenes)
        report = evaluate(args.dataset_dir, args.modes, args.max_cases)
        output = args.output or args.dataset_dir / ("evaluation.json" if args.modes else "baseline.json")
    _write_json(output, report)
    print(f"Saved {output}")
    for method, result in report["methods"].items():
        metrics = result["metrics"]
        print(method, metrics["defect_micro"], "reviews=", metrics["reviews"],
              "manual_candidates=", metrics["manual_candidates"])


if __name__ == "__main__":
    main()
