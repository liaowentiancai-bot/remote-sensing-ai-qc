"""Fit and evaluate review routing on local WV3 pixels with injected defects."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
import torch

from model.inference import load_model
from workbench.qc_gate import FEATURES, LightGate, calibrate_threshold, extract_features, metrics


LABELS = ("unmodified", "seam", "ghost")
SCALE = 2047.0
TILE = 64
METHODS = ("review_all", "rules", "light_gate", "rules_or_light_gate")
_DEFAULT_EXCLUSIONS = (0, 4, 7, 12)
_EXPERIMENT_VERSION = "wv3-local-qc-gate-v1"


def _hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _hash_crop(pan, lms):
    digest = hashlib.sha256()
    for image in (pan, lms):
        digest.update(np.asarray(image, dtype="<f4").tobytes(order="C"))
    return digest.hexdigest()


def _write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def split_indices(fit_available, holdout_available, *, fit_count, calibration_count, holdout_count, seed, excluded):
    fit_pool = np.random.default_rng(seed).permutation(fit_available)
    held_pool = sorted(set(range(holdout_available)) - set(excluded))
    if min(fit_count, calibration_count, holdout_count) < 1:
        raise ValueError("all splits need source chips")
    if len(fit_pool) < fit_count + calibration_count or len(held_pool) < holdout_count:
        raise ValueError("requested split has too few eligible source chips")
    held = np.random.default_rng(seed + 1).permutation(held_pool)[:holdout_count]
    return {
        "fit": fit_pool[:fit_count].tolist(),
        "calibration": fit_pool[fit_count:fit_count + calibration_count].tolist(),
        "holdout": held.tolist(),
    }


def inject(fused, label, rng):
    """Perturb only the fused raster. Input references and unmodified controls remain unchanged."""
    h, w = fused.shape[1:]
    if label == "unmodified":
        return fused.copy(), {"operation": "none", "bbox": None}
    if label == "seam":
        horizontal = bool(rng.integers(0, 2))
        image = fused.transpose(0, 2, 1) if horizontal else fused
        height, width = image.shape[1:]
        x = int(rng.integers(round(width * 0.34), round(width * 0.66) + 1))
        span = round(height * rng.uniform(0.48, 0.97))
        y = int(rng.integers(0, height - span + 1))
        signed_amplitude = float(rng.uniform(0.012, 0.070) * (-1 if rng.integers(0, 2) else 1))
        edge = np.minimum(np.arange(span) + 1, np.arange(span, 0, -1))
        weights = np.minimum(edge / 4, 1)
        changed = image.copy()
        changed[:, y:y + span, x:] += SCALE * signed_amplitude * weights[None, :, None]
        bbox = [x - 2, y, 4, span]
        if horizontal:
            changed = changed.transpose(0, 2, 1)
            bbox = [y, x - 2, span, 4]
        return np.clip(changed, 0, SCALE), {
            "operation": "local_tone_step",
            "direction": "horizontal" if horizontal else "vertical",
            "normalized_step": signed_amplitude,
            "bbox": bbox,
        }
    if label != "ghost":
        raise ValueError(f"unsupported perturbation: {label}")
    bbox_w = min(w - 14, round(w * rng.uniform(0.53, 0.79)))
    bbox_h = min(h - 14, round(h * rng.uniform(0.52, 0.8)))
    x = int(rng.integers(7, w - bbox_w - 6))
    y = int(rng.integers(7, h - bbox_h - 6))
    shifts = [(dx, dy) for dx in range(-6, 7) for dy in range(-6, 7) if 4 <= dx * dx + dy * dy <= 36]
    dx, dy = shifts[int(rng.integers(len(shifts)))]
    blend = float(rng.uniform(0.20, 0.56))
    axis_x = np.minimum(np.arange(bbox_w) + 1, np.arange(bbox_w, 0, -1))
    axis_y = np.minimum(np.arange(bbox_h) + 1, np.arange(bbox_h, 0, -1))
    feather = np.minimum(np.minimum(axis_x[None, :], axis_y[:, None]) / 4, 1) * blend
    observed = fused.copy()
    center = fused[:, y:y + bbox_h, x:x + bbox_w]
    offset = fused[:, y - dy:y - dy + bbox_h, x - dx:x - dx + bbox_w]
    observed[:, y:y + bbox_h, x:x + bbox_w] = center * (1 - feather) + offset * feather
    return np.clip(observed, 0, SCALE), {
        "operation": "feathered_shifted_copy", "shift_pixels": [dx, dy], "blend": blend,
        "bbox": [x, y, bbox_w, bbox_h],
    }


def _sample_count(path):
    with h5py.File(path, "r") as dataset:
        pan, lms = dataset["pan"], dataset["lms"]
        if (
            pan.ndim != 4 or pan.shape[1] != 1 or lms.ndim != 4 or lms.shape[1] != 8
            or pan.shape[0] != lms.shape[0] or pan.shape[2:] != lms.shape[2:]
            or min(pan.shape[2:]) < TILE
        ):
            raise ValueError("expected aligned WV3 PAN and LMS in NCHW layout")
        return len(pan)


def _cases(path, indices, split, model, *, seed, source_hash):
    rows = []
    with h5py.File(path, "r") as dataset, torch.inference_mode():
        for index in indices:
            pan = np.asarray(dataset["pan"][index], dtype=np.float32)
            lms = np.asarray(dataset["lms"][index], dtype=np.float32)
            if not (np.isfinite(pan).all() and np.isfinite(lms).all()):
                raise ValueError(f"non-finite source pixels at {path.name}:{index}")
            pan = np.clip(pan, 0, SCALE)
            lms = np.clip(lms, 0, SCALE)
            _, height, width = lms.shape
            rng = np.random.default_rng(np.random.SeedSequence([seed, index, int(source_hash[:8], 16)]))
            left = int(rng.integers(max(0, (width - TILE) // 4), (width - TILE) * 3 // 4 + 1))
            top = int(rng.integers(max(0, (height - TILE) // 4), (height - TILE) * 3 // 4 + 1))
            selected = np.s_[:, top:top + TILE, left:left + TILE]
            fused = model(
                torch.from_numpy(lms[None] / SCALE), torch.from_numpy(pan[None] / SCALE),
            )[0].clamp(0, 1).numpy() * SCALE
            if not np.isfinite(fused).all():
                raise ValueError(f"non-finite fusion pixels at {path.name}:{index}")
            pan, lms, fused = pan[selected], lms[selected], fused[selected]
            crop_hash = _hash_crop(pan, lms)
            for label in LABELS:
                candidate, perturbation = inject(fused, label, rng)
                started = perf_counter()
                rule, features, forced = extract_features(pan, lms, candidate, scale=SCALE)
                case_id = hashlib.sha256(f"{_EXPERIMENT_VERSION}:{seed}:{source_hash}:{index}:{label}".encode()).hexdigest()[:16]
                rows.append({
                    "case_id": case_id,
                    "split": split,
                    "source_chip": f"{source_hash[:16]}:{index}",
                    "source_index": index,
                    "source_window": [left, top, TILE, TILE],
                    "pan_and_lms_crop_sha256": crop_hash,
                    "target": label,
                    "perturbation": perturbation,
                    "rules_label": rule["label"],
                    "forced_review": forced,
                    "features": features.tolist(),
                    "feature_wall_seconds": perf_counter() - started,
                })
    return rows


def _targets(rows):
    return np.array([row["target"] != "unmodified" for row in rows], dtype=bool)


def _features(rows):
    return np.array([row["features"] for row in rows], dtype=np.float64)


def _route(rows, model, cutoff):
    scores = model.scores(_features(rows))
    for row, score in zip(rows, scores, strict=True):
        rules = row["rules_label"] != "clear"
        candidate = row["forced_review"] or score >= cutoff
        row["gate_score"] = float(score)
        row["routes"] = {
            "review_all": True,
            "rules": rules,
            "light_gate": bool(candidate),
            "rules_or_light_gate": bool(rules or candidate),
        }


def _aggregate(rows):
    truth = _targets(rows)
    result = {}
    for method in METHODS:
        routed = np.array([row["routes"][method] for row in rows], dtype=bool)
        result[method] = metrics(truth, routed)
        result[method]["missed_by_type"] = {
            kind: sum(row["target"] == kind and not row["routes"][method] for row in rows)
            for kind in ("seam", "ghost")
        }
    return result


def _intervals(rows, seed, draws=2000):
    """Bootstrap sampling units at the source-chip level, keeping sibling variants together."""
    groups = {}
    for row in rows:
        groups.setdefault(row["source_chip"], []).append(row)
    chips = list(groups.values())
    draws_by_chip = np.random.default_rng(seed).integers(0, len(chips), size=(draws, len(chips)))
    result = {}
    rules_slots = np.array([sum(row["routes"]["rules"] for row in chip) for chip in chips])
    case_slots = np.array([len(chip) for chip in chips])
    defect_slots = np.array([sum(row["target"] != "unmodified" for row in chip) for chip in chips])

    def pair(values):
        return np.quantile(values, [0.025, 0.975]).tolist()

    boot_cases = case_slots[draws_by_chip].sum(axis=1)
    boot_defects = defect_slots[draws_by_chip].sum(axis=1)
    for method in METHODS:
        workload = np.array([sum(row["routes"][method] for row in chip) for chip in chips])
        misses = np.array([
            sum(row["target"] != "unmodified" and not row["routes"][method] for row in chip)
            for chip in chips
        ])
        result[method] = {
            "cluster_bootstrap_review_fraction_95": pair(workload[draws_by_chip].sum(axis=1) / boot_cases),
            "cluster_bootstrap_known_defect_miss_fraction_95": pair(misses[draws_by_chip].sum(axis=1) / boot_defects),
            "cluster_bootstrap_review_fraction_minus_rules_95": pair(
                (workload - rules_slots)[draws_by_chip].sum(axis=1) / boot_cases,
            ),
            "chips_with_any_known_miss": int(np.count_nonzero(misses)),
            "zero_observed_miss_chip_one_sided_95_upper": (
                1 - 0.05**(1 / len(chips)) if method != "review_all" and not np.count_nonzero(misses) else None
            ),
        }
    return result


def run(args):
    if (args.fit_chips + args.calibration_chips + args.holdout_chips) * len(LABELS) > 100:
        raise ValueError("this lightweight experiment supports at most 100 cases")
    if args.fit_h5.resolve() == args.holdout_h5.resolve():
        raise ValueError("fit and holdout require separate source files")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    fusion = load_model(args.checkpoint, "cpu")
    fit_hash = _hash_file(args.fit_h5)
    checkpoint_hash = _hash_file(args.checkpoint)
    fit_order = np.random.default_rng(args.seed).permutation(_sample_count(args.fit_h5))
    if len(fit_order) < args.fit_chips + args.calibration_chips:
        raise ValueError("fit file has too few distinct chips")
    fit_indices = fit_order[:args.fit_chips].tolist()
    cal_indices = fit_order[args.fit_chips:args.fit_chips + args.calibration_chips].tolist()
    fitting = _cases(args.fit_h5, fit_indices, "fit", fusion, seed=args.seed, source_hash=fit_hash)
    calibrated = _cases(args.fit_h5, cal_indices, "calibration", fusion, seed=args.seed, source_hash=fit_hash)
    model = LightGate.fit(_features(fitting), _targets(fitting))
    cutoff = calibrate_threshold(
        model.scores(_features(calibrated)), _targets(calibrated), [row["forced_review"] for row in calibrated],
    )
    policy = {
        "experiment_version": _EXPERIMENT_VERSION,
        "seed": args.seed,
        "fit_source_sha256": fit_hash,
        "fusion_checkpoint_sha256": checkpoint_hash,
        "fit_indices": fit_indices,
        "calibration_indices": cal_indices,
        "model": model.export(),
        "policy": "force review for uncertain input; otherwise score >= cutoff",
        "cutoff": cutoff,
        "selection": "highest cutoff with zero calibration misses, frozen before opening holdout",
    }
    _write_json(args.output_dir / "frozen_gate.json", policy)

    held_hash = _hash_file(args.holdout_h5)
    if fit_hash == held_hash:
        raise ValueError("the fit and holdout dataset bytes are identical")
    indices = split_indices(
        len(fit_order), _sample_count(args.holdout_h5), fit_count=args.fit_chips,
        calibration_count=args.calibration_chips, holdout_count=args.holdout_chips,
        seed=args.seed, excluded=args.exclude_holdout,
    )
    held = _cases(args.holdout_h5, indices["holdout"], "holdout", fusion, seed=args.seed, source_hash=held_hash)
    crop_sets = [
        {row["pan_and_lms_crop_sha256"] for row in split} for split in (fitting, calibrated, held)
    ]
    if crop_sets[0] & crop_sets[1] or crop_sets[0] & crop_sets[2] or crop_sets[1] & crop_sets[2]:
        raise ValueError("an identical selected crop crosses an experiment split")
    for rows in (fitting, calibrated, held):
        _route(rows, model, cutoff)
    scores = _aggregate(held)
    report = {
        "experiment_version": _EXPERIMENT_VERSION,
        "total_cases": len(fitting) + len(calibrated) + len(held),
        "case_definition": "One unmodified fused control, one local seam, and one local ghost injection per archived WV3 source chip.",
        "ground_truth": "Defect labels describe programmatic injections only. Controls have no independent human defect-free label.",
        "split_evidence": "Fitting and calibration use disjoint chip indices. Holdout uses a separately archived H5 file. Exact selected crop hashes do not overlap. Neither file identifies geographic scenes or acquisition events.",
        "fusion_entanglement": "The existing fusion checkpoint is reused for all variants. The holdout archive has previously been used to evaluate the fusion model; those prior fusion metrics were not used to fit or calibrate this review gate.",
        "license_scope": "The input H5 and pixel derivatives remain local. Reports contain indices, hashes, parameters and metrics without imagery.",
        "fit_source": {"name": args.fit_h5.name, "sha256": fit_hash, "indices": fit_indices},
        "calibration_source": {"name": args.fit_h5.name, "sha256": fit_hash, "indices": cal_indices},
        "holdout_source": {
            "name": args.holdout_h5.name, "sha256": held_hash, "indices": indices["holdout"],
            "excluded_prior_demo_indices": args.exclude_holdout,
        },
        "fusion": {"checkpoint": args.checkpoint.name, "sha256": checkpoint_hash, "device": "cpu",
                   "torch": torch.__version__, "threads": args.threads},
        "policy": policy,
        "metrics": {"fit": _aggregate(fitting), "calibration": _aggregate(calibrated), "holdout": scores},
        "holdout_uncertainty": _intervals(held, args.seed + 2),
        "uncertainty_scope": "Descriptive source-chip bootstrap. The zero-miss upper bound assumes independent chips; undocumented geography and synthetic perturbations limit inference.",
        "workload_scope": "A manual candidate is a routed tile. Review-all needs one review per case by definition. Routing a labeled defect is not the same as a human detecting it. This deliberately enriched sample is not an operational prevalence estimate.",
        "holdout_zero_known_miss_workload_ceiling": 1 - float(_targets(held).mean()),
        "ceiling_scope": "Two of three cases are known injected defects. Zero known misses requires reviewing at least those two from every chip, limiting reduction versus review-all to one third.",
        "routing_advice": "Shadow or advisory only. Do not enable automatic clearance until prospectively verified on acquisition-separated, human-annotated field scenes.",
        "cases": fitting + calibrated + held,
    }
    _write_json(args.output_dir / "evaluation.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-h5", type=Path, required=True)
    parser.add_argument("--holdout-h5", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/qc-gate"))
    parser.add_argument("--fit-chips", type=int, default=11)
    parser.add_argument("--calibration-chips", type=int, default=6)
    parser.add_argument("--holdout-chips", type=int, default=16)
    parser.add_argument("--exclude-holdout", type=int, nargs="*", default=list(_DEFAULT_EXCLUSIONS))
    parser.add_argument("--seed", type=int, default=11292026)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if min(args.fit_chips, args.calibration_chips, args.holdout_chips, args.threads) < 1 or args.seed < 0:
        parser.error("positive split and thread counts and a nonnegative seed are required")
    report = run(args)
    print(f"Saved {args.output_dir / 'evaluation.json'} ({report['total_cases']} cases)")
    for method, result in report["metrics"]["holdout"].items():
        print(method, f"manual={result['manual_candidates']}/{result['cases']}",
              f"known misses={result['known_defects_missed']}/{result['known_defects']}")


if __name__ == "__main__":
    main()
