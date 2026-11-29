"""Full-reference metrics for one reduced-resolution multispectral example."""

import math

import numpy as np


METRIC_NAMES = ("psnr", "sam_deg", "ergas", "rmse")


def image_metrics(prediction, truth, *, ratio: int = 4, data_range: float = 1.0) -> dict[str, float | None]:
    predicted = np.asarray(prediction, dtype=np.float64)
    expected = np.asarray(truth, dtype=np.float64)
    if predicted.ndim != 3 or predicted.shape != expected.shape or min(predicted.shape) < 1:
        raise ValueError("metrics expect nonempty, equally shaped CHW arrays")
    if ratio <= 0 or not math.isfinite(data_range) or data_range <= 0:
        raise ValueError("metric scale ratio and data_range must be positive")
    if not np.isfinite(predicted).all() or not np.isfinite(expected).all():
        raise ValueError("metric inputs must be finite")

    band_mse = np.square(predicted - expected).mean(axis=(1, 2))
    mse = float(band_mse.mean())
    expected_norm = np.linalg.norm(expected, axis=0)
    predicted_norm = np.linalg.norm(predicted, axis=0)
    valid_spectra = expected_norm > 0
    magnitudes = expected_norm * predicted_norm
    cosine = np.divide(
        (predicted * expected).sum(axis=0), magnitudes, out=np.zeros_like(magnitudes), where=magnitudes > 0,
    )
    sam = np.degrees(np.arccos(np.clip(cosine[valid_spectra], -1, 1)))
    expected_band_means = expected.mean(axis=(1, 2))
    valid_bands = expected_band_means != 0
    normalized_band_mse = band_mse[valid_bands] / np.square(expected_band_means[valid_bands])
    return {
        "psnr": math.inf if mse == 0 else 10 * math.log10(data_range**2 / mse),
        "sam_deg": float(sam.mean()) if sam.size else None,
        "ergas": 100.0 / ratio * math.sqrt(float(normalized_band_mse.mean())) if normalized_band_mse.size else None,
        "rmse": math.sqrt(mse),
    }
