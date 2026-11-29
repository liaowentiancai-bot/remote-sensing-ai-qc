"""Shared pixel evidence for remote-sensing defect review."""

import math
from pathlib import Path

import numpy as np
from PIL import Image


RULES = {
    "minimum_valid_fraction": 0.6,
    "seam_min_step_normalized": 0.020,
    "seam_min_local_ratio": 3.5,
    "ghost_min_correlation": 0.58,
    "ghost_min_shift_texture": 0.018,
    "ghost_blend_fraction": [0.18, 0.85],
    "ghost_search_radius_pixels": 5,
}


def _as_arrays(pan, lms, fused):
    pan = np.asarray(pan, dtype=np.float32)
    lms = np.asarray(lms, dtype=np.float32)
    fused = np.asarray(fused, dtype=np.float32)
    if pan.ndim == 2:
        pan = pan[np.newaxis]
    if (
        pan.ndim != 3 or pan.shape[0] != 1 or lms.ndim != 3 or lms.shape[0] not in {3, 8}
        or lms.shape != fused.shape or pan.shape[1:] != lms.shape[1:]
    ):
        raise ValueError("expected aligned CHW PAN (one band) and LMS/fused (three or eight bands)")
    return pan, lms, fused


def _rgb(image):
    return image[[4, 2, 1]] if image.shape[0] == 8 else image


def read_geo_candidate(pan_path, ms_path, fused_path, window=None):
    """Read aligned source/fused bands for (x, y, width, height) in the fused raster."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import Window

    from geo import _read, _vrt

    with rasterio.open(pan_path) as pan, rasterio.open(ms_path) as ms, rasterio.open(fused_path) as fused:
        if window is None:
            window = (0, 0, fused.width, fused.height)
        x, y, width, height = window
        if min(width, height) < 1 or min(x, y) < 0 or x + width > fused.width or y + height > fused.height:
            raise ValueError("candidate crop is outside the fused image")
        region = Window(x, y, width, height)
        transform = fused.window_transform(region)
        with _vrt(pan, fused.crs, transform, width, height, Resampling.bilinear) as aligned_pan:
            pan_array = _read(aligned_pan)
        with _vrt(ms, fused.crs, transform, width, height, Resampling.bilinear) as aligned_ms:
            lms_array = _read(aligned_ms)
        return _as_arrays(pan_array, lms_array, _read(fused, window=region))


def candidate_windows(width, height, *, size=112, limit=4):
    """Use repeatable bounded crops for ordinary job review."""
    width, height = int(width), int(height)
    if min(width, height, size, limit) < 1:
        raise ValueError("candidate dimensions, size and limit must be positive")
    w, h = min(width, size), min(height, size)
    points = ((0.5, 0.5), (0.15, 0.15), (0.85, 0.85), (0.85, 0.15), (0.15, 0.85))
    windows = dict.fromkeys((round((width - w) * x), round((height - h) * y), w, h) for x, y in points)
    return list(windows)[:limit]


def _seam_signal(relative):
    result = {"axis": None, "offset_pixels": None, "step_normalized": 0.0, "local_ratio": 0.0, "bbox": None}
    height, width = relative.shape[1:]
    for axis, number in (("horizontal", 1), ("vertical", 2)):
        differences = np.abs(np.diff(relative, axis=number))
        aggregate = tuple(dimension for dimension in range(differences.ndim) if dimension != number)
        profile = np.ma.median(np.ma.masked_invalid(differences), axis=aggregate).filled(np.nan)
        for offset in range(8, len(profile) - 8):
            step = float(profile[offset])
            nearby = np.r_[profile[offset - 5:offset - 1], profile[offset + 2:offset + 6]]
            nearby = nearby[np.isfinite(nearby)]
            if not math.isfinite(step) or nearby.size < 4:
                continue
            ratio = step / max(float(np.median(nearby)), 0.002)
            score = step if ratio >= RULES["seam_min_local_ratio"] else step * 0.2
            previous = result["step_normalized"]
            prior_score = previous if result["local_ratio"] >= RULES["seam_min_local_ratio"] else previous * 0.2
            if score > prior_score:
                line = offset + 1
                bbox = [line - 2, 0, 4, height] if axis == "vertical" else [0, line - 2, width, 4]
                result = {"axis": axis, "offset_pixels": line, "step_normalized": step,
                          "local_ratio": ratio, "bbox": bbox}
    return result


def _gray(image):
    return np.sum(image * np.array([0.299, 0.587, 0.114], dtype=np.float32)[:, None, None], axis=0)


def _ghost_signal(reference, observed, valid):
    radius = RULES["ghost_search_radius_pixels"]
    height, width = reference.shape
    result = {"shift_x_pixels": 0, "shift_y_pixels": 0, "correlation": 0.0,
              "blend_fraction": 0.0, "shift_texture_normalized": 0.0, "bbox": None}
    if min(height, width) <= 3 * radius:
        return result
    central_width, central_height = round(width * 0.66), round(height * 0.66)
    boxes = [
        (radius, radius, width - 2 * radius, height - 2 * radius),
        ((width - central_width) // 2, (height - central_height) // 2, central_width, central_height),
    ]
    for x, y, w, h in boxes:
        x0, y0 = max(radius, x), max(radius, y)
        x1, y1 = min(width - radius, x + w), min(height - radius, y + h)
        base = reference[y0:y1, x0:x1]
        residual = observed[y0:y1, x0:x1] - base
        mask = valid[y0:y1, x0:x1]
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if not 2 <= math.hypot(dx, dy) <= radius:
                    continue
                shifted = reference[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
                available = mask & np.isfinite(shifted)
                if available.sum() < max(64, available.size * RULES["minimum_valid_fraction"]):
                    continue
                a = (shifted - base)[available]
                b = residual[available]
                a -= a.mean()
                b -= b.mean()
                energy_a, energy_b = float(np.mean(a * a)), float(np.mean(b * b))
                if min(energy_a, energy_b) <= 1e-9:
                    continue
                texture = math.sqrt(energy_a)
                cross = float(np.mean(a * b))
                correlation = cross / math.sqrt(energy_a * energy_b)
                blend = cross / energy_a
                lo, hi = RULES["ghost_blend_fraction"]
                if (
                    texture >= RULES["ghost_min_shift_texture"] and lo <= blend <= hi
                    and correlation > result["correlation"]
                ):
                    result = {
                        "shift_x_pixels": dx, "shift_y_pixels": dy, "correlation": min(correlation, 1.0),
                        "blend_fraction": blend, "shift_texture_normalized": texture,
                        "bbox": [x0, y0, x1 - x0, y1 - y0],
                    }
    return result


def analyze_candidate(pan, lms, fused, *, scale=2047.0):
    """Compare fixed image rules on aligned pixels without any reference labels."""
    pan, lms, fused = _as_arrays(pan, lms, fused)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    valid = np.isfinite(pan[0]) & np.isfinite(lms).all(axis=0) & np.isfinite(fused).all(axis=0)
    fraction = float(valid.mean())
    signals = {"valid_fraction": fraction}
    if fraction < RULES["minimum_valid_fraction"] or min(valid.shape) < 24:
        return {"label": "uncertain", "evidence": "共同有效像元或可判读的裁片范围不足。", "signals": signals, "roi": None}

    baseline = _rgb(lms) / scale
    result = _rgb(fused) / scale
    baseline[:, ~valid] = np.nan
    result[:, ~valid] = np.nan
    seam = _seam_signal(result - baseline)
    ghost = _ghost_signal(_gray(baseline), _gray(result), valid)
    signals.update(seam=seam, ghost=ghost)
    seam_hit = (
        seam["step_normalized"] >= RULES["seam_min_step_normalized"]
        and seam["local_ratio"] >= RULES["seam_min_local_ratio"]
    )
    ghost_hit = ghost["correlation"] >= RULES["ghost_min_correlation"]
    if seam_hit and ghost_hit:
        return {
            "label": "uncertain", "evidence": "接缝与偏移叠影信号同时超过阈值，需人工区分。",
            "signals": signals, "roi": seam["bbox"],
        }
    if seam_hit:
        return {
            "label": "seam",
            "evidence": f"融合与 LMS 的差值在连续线附近突变，局部跳变为相邻位置的 {seam['local_ratio']:.1f} 倍。",
            "signals": signals, "roi": seam["bbox"],
        }
    if ghost_hit:
        return {
            "label": "ghost",
            "evidence": f"融合残差与偏移 LMS 的双边缘变化相关（r={ghost['correlation']:.2f}）。",
            "signals": signals, "roi": ghost["bbox"],
        }
    return {"label": "clear", "evidence": "该裁片未触发固定接缝或叠影阈值。", "signals": signals, "roi": None}


def _stretch(image, reference):
    channels = []
    for channel, sample in zip(image, reference):
        valid = sample[np.isfinite(sample)]
        lo, hi = np.percentile(valid, [2, 98]) if valid.size else (0, 1)
        value = np.clip((channel - lo) / max(hi - lo, 1e-6), 0, 1)
        channels.append(np.uint8(np.nan_to_num(value) * 255))
    return np.stack(channels, axis=-1)


def candidate_images(pan, lms, fused, *, scale=2047.0):
    """Return identical fused pixels across the fused-only and paired conditions."""
    pan, lms, fused = _as_arrays(pan, lms, fused)
    fused_rgb = np.clip(_rgb(fused), 0, scale)
    lms_rgb = np.clip(_rgb(lms), 0, scale)
    pan = np.clip(pan, 0, scale)
    p = Image.fromarray(np.repeat(_stretch(pan, pan), 3, axis=2))
    m = Image.fromarray(_stretch(lms_rgb, fused_rgb))
    f = Image.fromarray(_stretch(fused_rgb, fused_rgb))
    return {"fused": f, "pair": [p, m, f]}


def candidate_context(mode, analysis=None):
    if mode == "fused":
        return "只提供一张待检查的融合影像。按可见内容判断连续的亮度断层或局部偏移叠影；证据不足可选 uncertain。"
    base = (
        "三张同一区域图像依次为 PAN、上采样 MS (LMS)、待检查的融合结果。"
        "用输入定位地物边缘，区分正常自然边界、连续接缝和局部偏移叠影；证据不足可选 uncertain。"
    )
    if mode == "pair":
        return base
    if mode != "evidence" or analysis is None:
        raise ValueError("unsupported candidate context")
    signals = analysis["signals"]
    evidence = f"共同有效像元比例 {signals['valid_fraction']:.3f}。"
    if "seam" in signals:
        seam, ghost = signals["seam"], signals["ghost"]
        evidence += (
            f"规则候选线方向 {seam['axis']}，位置 {seam['offset_pixels']} 像素，"
            f"归一化跳变 {seam['step_normalized']:.4f}，相对邻域比 {seam['local_ratio']:.2f}；"
            f"规则位移 dx={ghost['shift_x_pixels']}, dy={ghost['shift_y_pixels']} 像素，"
            f"残差信号相关 {ghost['correlation']:.3f}，估计叠加比例 {ghost['blend_fraction']:.3f}。"
        )
    return base + " 以下仅是同裁片的数值信号，需要结合原图核查。" + evidence


def load_case(case_directory):
    """Read the aligned arrays saved by the calibration builder."""
    with np.load(Path(case_directory) / "arrays.npz", allow_pickle=False) as arrays:
        pan, lms, fused = _as_arrays(arrays["pan"], arrays["lms"], arrays["fused"])
        return pan, lms, fused, float(arrays["scale"])
