"""Experimental lightweight review gate. The application does not activate it."""

from dataclasses import dataclass

import numpy as np

from workbench.vision_cases import analyze_candidate


FEATURES = (
    "baseline_seam_step",
    "baseline_seam_log_ratio",
    "baseline_ghost_correlation",
    "baseline_ghost_energy",
    "local_coherent_seam_step",
    "local_coherent_seam_strength",
    "local_shift_fit",
    "local_shift_explained_amplitude",
    "residual_abs_p90",
)


def _gray(rgb):
    return rgb[0] * 0.299 + rgb[1] * 0.587 + rgb[2] * 0.114


def _local_seam(residual):
    peak = strength = 0.0
    for image in (residual, residual.T):
        height, width = image.shape
        span = max(10, round(height * 0.48))
        offsets = {0, (height - span) // 2, height - span}
        for top in sorted(offsets):
            signed = np.diff(image[top:top + span], axis=1)
            line = np.ma.median(np.ma.masked_invalid(signed), axis=0).filled(np.nan)
            for x in range(6, width - 7):
                jump = abs(float(line[x]))
                neighbors = np.r_[line[x - 5:x - 1], line[x + 2:x + 6]]
                neighbors = neighbors[np.isfinite(neighbors)]
                if not np.isfinite(jump) or neighbors.size < 4:
                    continue
                ratio = jump / max(float(np.median(np.abs(neighbors))), 0.0015)
                peak = max(peak, jump)
                strength = max(strength, jump * min(ratio / 3, 1))
    return peak, strength


def _local_shift(reference, residual, radius=7):
    height, width = reference.shape
    usable_height, usable_width = height - 2 * radius, width - 2 * radius
    patch_height = min(usable_height, round(height * 0.60))
    patch_width = min(usable_width, round(width * 0.60))
    offsets = {
        (radius + round((usable_height - patch_height) * y), radius + round((usable_width - patch_width) * x))
        for x, y in ((0.50, 0.50), (0.15, 0.15), (0.85, 0.15), (0.15, 0.85), (0.85, 0.85))
    }
    best_fit = best_amplitude = 0.0
    for y, x in sorted(offsets):
        a = reference[y:y + patch_height, x:x + patch_width]
        b = residual[y:y + patch_height, x:x + patch_width]
        valid = np.isfinite(a) & np.isfinite(b)
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if not 4 <= dx * dx + dy * dy <= radius * radius:
                    continue
                shifted = reference[y - dy:y - dy + patch_height, x - dx:x - dx + patch_width]
                usable = valid & np.isfinite(shifted)
                if usable.sum() < max(64, valid.size * 0.6):
                    continue
                model = (shifted - a)[usable]
                observed = b[usable]
                model -= model.mean()
                observed -= observed.mean()
                energy = float(np.mean(model * model))
                observed_energy = float(np.mean(observed * observed))
                if min(energy, observed_energy) < 1e-8:
                    continue
                covariance = float(np.mean(model * observed))
                blend = covariance / energy
                if not 0.10 <= blend <= 0.90:
                    continue
                fit = float(np.clip(covariance / np.sqrt(energy * observed_energy), 0, 1))
                amplitude = covariance / np.sqrt(energy)
                best_fit = max(best_fit, fit)
                best_amplitude = max(best_amplitude, amplitude * fit)
    return best_fit, best_amplitude


def extract_features(pan, lms, fused, *, scale):
    """Run frozen rules and derive additional local evidence from aligned images."""
    baseline = analyze_candidate(pan, lms, fused, scale=scale)
    signals = baseline["signals"]
    if "seam" not in signals:
        return baseline, np.zeros(len(FEATURES), dtype=np.float64), True
    lms = np.asarray(lms, dtype=np.float32)
    fused = np.asarray(fused, dtype=np.float32)
    rgb = [4, 2, 1] if lms.shape[0] == 8 else [0, 1, 2]
    reference = _gray(lms[rgb] / scale)
    residual = _gray((fused[rgb] - lms[rgb]) / scale)
    invalid = ~np.isfinite(np.asarray(pan).squeeze()) | ~np.isfinite(lms).all(axis=0) | ~np.isfinite(fused).all(axis=0)
    reference[invalid] = np.nan
    residual[invalid] = np.nan
    seam_step, seam_strength = _local_seam(residual)
    shift_fit, shift_amplitude = _local_shift(reference, residual)
    seam = signals["seam"]
    ghost = signals["ghost"]
    features = np.array([
        seam["step_normalized"],
        np.log1p(seam["local_ratio"]),
        ghost["correlation"],
        ghost["blend_fraction"] * ghost["shift_texture_normalized"],
        seam_step,
        seam_strength,
        shift_fit,
        shift_amplitude,
        np.nanpercentile(np.abs(residual), 90),
    ], dtype=np.float64)
    return baseline, features, baseline["label"] == "uncertain"


def _sigmoid(value):
    return 1 / (1 + np.exp(-np.clip(value, -40, 40)))


@dataclass(frozen=True)
class LightGate:
    center: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    bias: float
    l2: float

    @classmethod
    def fit(cls, features, targets, *, l2=1.0):
        features = np.asarray(features, dtype=np.float64)
        targets = np.asarray(targets, dtype=np.float64)
        if features.shape != (len(targets), len(FEATURES)) or set(targets) != {0, 1}:
            raise ValueError("fit needs aligned features and both target classes")
        if not np.isfinite(features).all() or not np.isfinite(l2) or l2 <= 0:
            raise ValueError("fit needs finite features and positive L2")
        center = features.mean(axis=0)
        scale = np.maximum(features.std(axis=0), 1e-8)
        design = np.column_stack((np.ones(len(targets)), (features - center) / scale))
        penalty = np.diag([0.0, *([l2] * len(FEATURES))])
        beta = np.zeros(design.shape[1])
        for _ in range(30):
            probability = _sigmoid(design @ beta)
            variance = np.maximum(probability * (1 - probability), 1e-8)
            gradient = design.T @ (probability - targets) + penalty @ beta
            hessian = design.T @ (variance[:, None] * design) + penalty
            update = np.linalg.solve(hessian, gradient)
            beta -= update
            if np.linalg.norm(update) < 1e-8:
                break
        return cls(center, scale, beta[1:], float(beta[0]), float(l2))

    def scores(self, features):
        return _sigmoid(((np.asarray(features) - self.center) / self.scale) @ self.weights + self.bias)

    def export(self):
        return {
            "type": "L2 logistic regression on image evidence",
            "feature_names": list(FEATURES),
            "center": self.center.tolist(),
            "scale": self.scale.tolist(),
            "weights": self.weights.tolist(),
            "bias": self.bias,
            "l2": self.l2,
        }


def calibrate_threshold(scores, defects, forced, *, max_misses=0):
    """Pick the greatest score cutoff satisfying the labeled calibration budget."""
    scores = np.asarray(scores, dtype=float)
    defects = np.asarray(defects, dtype=bool)
    forced = np.asarray(forced, dtype=bool)
    if scores.shape != defects.shape or defects.shape != forced.shape or not defects.any():
        raise ValueError("calibration requires aligned scores and known positive examples")
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError("invalid probability scores")
    candidates = np.r_[0.0, np.unique(scores), np.nextafter(1.0, 2)]
    for threshold in sorted(candidates, reverse=True):
        review = forced | (scores >= threshold)
        if np.count_nonzero(defects & ~review) <= max_misses:
            return float(threshold)
    raise ValueError("invalid miss budget")


def metrics(defects, routed):
    defects = np.asarray(defects, dtype=bool)
    routed = np.asarray(routed, dtype=bool)
    if defects.shape != routed.shape:
        raise ValueError("defects and routes must describe the same cases")
    count = int(defects.size)
    known_defects = int(defects.sum())
    manual = int(routed.sum())
    detected = int(np.count_nonzero(defects & routed))
    missed = known_defects - detected
    return {
        "cases": count,
        "known_defects": known_defects,
        "manual_candidates": manual,
        "known_defects_routed": detected,
        "known_defects_missed": missed,
        "controls_routed": manual - detected,
        "review_fraction": manual / count if count else None,
        "workload_reduction_vs_review_all": 1 - manual / count if count else None,
        "known_defect_recall": detected / known_defects if known_defects else None,
    }
