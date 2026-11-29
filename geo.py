"""Preflight and windowed GGPNet inference for a PAN/MS GeoTIFF pair."""

import itertools
import json
import math
import tempfile
from contextlib import contextmanager
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import rasterio
import torch
from PIL import Image, ImageDraw
from rasterio.enums import MaskFlags, Resampling
from rasterio.errors import RasterioError
from rasterio.io import MemoryFile
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT
from rasterio.warp import calculate_default_transform, transform_bounds
from rasterio.windows import Window, from_bounds


WV3_BANDS = ("Coastal", "Blue", "Green", "Yellow", "Red", "Red Edge", "NIR1", "NIR2")
_BAND_ALIASES = (
    {"coastal", "coastalblue"}, {"blue"}, {"green"}, {"yellow"}, {"red"}, {"rededge"},
    {"nir1", "nearinfrared1", "nearir1"}, {"nir2", "nearinfrared2", "nearir2"},
)
_RGB = [5, 3, 2]
NODATA = -9999.0


def _finding(report, code, severity, message):
    report["findings"].append({"code": code, "severity": severity, "message": message})


def _status(report):
    severities = {finding["severity"] for finding in report["findings"]}
    if "error" in severities:
        return "rejected"
    if "warning" in severities:
        return "review"
    return "ready"


def _json_numbers(values):
    return [str(value) if value is not None and not math.isfinite(value) else value for value in values]


def _metadata(source, path):
    tags = {key.lower(): value for key, value in source.tags().items()}
    provenance = {
        key: tags[key] for key in (
            "scene_id", "product_id", "catalog_id", "acquisition_time", "acquisition_date",
            "sensor", "data_origin", "data_source", "area_or_point", "synthetic_georeference",
            "geographic_position", "grid_kind",
        ) if key in tags
    }
    return {
        "file": Path(path).name,
        "width": source.width,
        "height": source.height,
        "band_count": source.count,
        "band_descriptions": list(source.descriptions),
        "dtypes": list(source.dtypes),
        "nodata": _json_numbers(source.nodatavals),
        "mask_flags": [[flag.name for flag in flags] for flags in source.mask_flag_enums],
        "crs": source.crs.to_string() if source.crs else None,
        "transform": _json_numbers(source.transform[:6]),
        "bounds": _json_numbers(source.bounds),
        "resolution": _json_numbers(source.res),
        "provenance": provenance,
    }


def _window_json(window):
    return {"col_off": int(window.col_off), "row_off": int(window.row_off),
            "width": int(window.width), "height": int(window.height)}


def _report_window(report):
    return Window(**report["overlap"]["window"])


def _intersection_window(source, bounds):
    left = max(source.bounds.left, bounds[0])
    bottom = max(source.bounds.bottom, bounds[1])
    right = min(source.bounds.right, bounds[2])
    top = min(source.bounds.top, bounds[3])
    if left >= right or bottom >= top:
        return None
    window = from_bounds(left, bottom, right, top, source.transform)
    epsilon = 1e-7
    x0 = max(0, math.ceil(window.col_off - epsilon))
    y0 = max(0, math.ceil(window.row_off - epsilon))
    x1 = min(source.width, math.floor(window.col_off + window.width + epsilon))
    y1 = min(source.height, math.floor(window.row_off + window.height + epsilon))
    return Window(x0, y0, x1 - x0, y1 - y0) if x1 > x0 and y1 > y0 else None


def _north_up(transform):
    return (
        all(math.isfinite(value) for value in transform[:6])
        and transform.a > 0 and transform.e < 0
        and abs(transform.b) < abs(transform.a) * 1e-8
        and abs(transform.d) < abs(transform.e) * 1e-8
    )


class _WarpedDataBands:
    def __init__(self, dataset, count):
        self.dataset = dataset
        self.nodatavals = dataset.nodatavals[:count]

    def read(self, *, indexes=None, **options):
        if indexes is None:
            indexes = list(range(1, len(self.nodatavals) + 1))
        return self.dataset.read(indexes, **options)


def _mask_as_alpha(source):
    """Expose an independent dataset mask as alpha so GDAL also applies the NoData value."""
    filename = escape(Path(source.name).resolve().as_posix())

    def simple_band(index):
        return (
            f'<SimpleSource><SourceFilename relativeToVRT="0">{filename}</SourceFilename>'
            f"<SourceBand>{index}</SourceBand></SimpleSource>"
        )

    bands = []
    for index, nodata in enumerate(source.nodatavals, 1):
        value = f"<NoDataValue>{nodata}</NoDataValue>" if nodata is not None else ""
        bands.append(f'<VRTRasterBand dataType="Float32" band="{index}">{value}{simple_band(index)}</VRTRasterBand>')
    bands.append(
        f'<VRTRasterBand dataType="Byte" band="{source.count + 1}">'
        f'<ColorInterp>Alpha</ColorInterp>{simple_band("mask,1")}</VRTRasterBand>'
    )
    crs = escape(source.crs.to_wkt())
    transform = ",".join(map(str, source.transform.to_gdal()))
    return (
        f'<VRTDataset rasterXSize="{source.width}" rasterYSize="{source.height}">'
        f"<SRS>{crs}</SRS><GeoTransform>{transform}</GeoTransform>{''.join(bands)}</VRTDataset>"
    ).encode("utf-8")


@contextmanager
def _vrt(source, crs, transform, width, height, method):
    options = {
        "crs": crs, "transform": transform, "width": int(width), "height": int(height),
        "dtype": "float32", "nodata": np.nan, "resampling": method, "UNIFIED_SRC_NODATA": "PARTIAL",
    }
    has_dataset_mask = any(MaskFlags.per_dataset in flags for flags in source.mask_flag_enums)
    if source.nodata is not None and has_dataset_mask:
        with MemoryFile(_mask_as_alpha(source), ext=".vrt") as intermediate, intermediate.open() as reader:
            with WarpedVRT(reader, src_alpha=reader.count, **options) as warped:
                yield _WarpedDataBands(warped, source.count)
    else:
        with WarpedVRT(source, **options) as warped:
            yield warped


def _scale_transform(transform, x, y):
    return Affine(
        transform.a * x, transform.b * y, transform.c,
        transform.d * x, transform.e * y, transform.f,
    )


def _read(source, *, indexes=None, **options):
    values = source.read(indexes=indexes, masked=True, out_dtype="float32", **options).filled(np.nan)
    if isinstance(indexes, int):
        nodata = source.nodatavals[indexes - 1]
        if nodata is not None and math.isfinite(nodata):
            values[values == nodata] = np.nan
    else:
        nodata_values = source.nodatavals if indexes is None else [source.nodatavals[i - 1] for i in indexes]
        for band, nodata in zip(values, nodata_values):
            if nodata is not None and math.isfinite(nodata):
                band[band == nodata] = np.nan
    return values


def _edges(image):
    dx = image[1:-1, 2:] - image[1:-1, :-2]
    dy = image[2:, 1:-1] - image[:-2, 1:-1]
    return np.hypot(dx, dy)


def _correlation(pan_edges, ms_edges, dx, dy):
    height, width = pan_edges.shape
    x0, x1 = max(0, -dx), min(width, width - dx)
    y0, y1 = max(0, -dy), min(height, height - dy)
    pan = pan_edges[y0:y1, x0:x1]
    ms = ms_edges[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
    valid = np.isfinite(pan) & np.isfinite(ms)
    if valid.sum() < max(64, 0.35 * pan.size):
        return None
    a = pan[valid].astype(np.float64)
    b = ms[valid].astype(np.float64)
    a -= a.mean()
    b -= b.mean()
    variance = float(np.mean(a * a) * np.mean(b * b))
    if variance <= 1e-12:
        return None
    return float(np.clip(np.mean(a * b) / math.sqrt(variance), -1, 1))


def _alignment_sample(pan, ms, window, sample_stride):
    width = int(window.width) // sample_stride
    height = int(window.height) // sample_stride
    if min(width, height) < 16:
        return None
    transform = _scale_transform(pan.window_transform(window), sample_stride, sample_stride)
    with _vrt(pan, pan.crs, transform, width, height, Resampling.average) as pan_sample:
        pan_edges = _edges(_read(pan_sample, indexes=1))
    with _vrt(ms, pan.crs, transform, width, height, Resampling.bilinear) as ms_sample:
        ms_edges = _edges(_read(ms_sample, indexes=[2, 3, 4, 5]).mean(axis=0))
    baseline = _correlation(pan_edges, ms_edges, 0, 0)
    if baseline is None:
        return None
    search = 8 // sample_stride
    best = (baseline, 0, 0)
    for dy in range(-search, search + 1):
        for dx in range(-search, search + 1):
            if not (dx or dy):
                continue
            score = _correlation(pan_edges, ms_edges, dx, dy)
            if score is not None and score > best[0]:
                best = (score, dx, dy)
    return {
        "window": _window_json(window),
        "shift_x_pan_pixels": best[1] * sample_stride,
        "shift_y_pan_pixels": best[2] * sample_stride,
        "zero_shift_correlation": round(baseline, 4),
        "best_correlation": round(best[0], 4),
        "correlation_gain": round(best[0] - baseline, 4),
    }


def _check_alignment(report, pan, ms, overlap):
    width, height = min(192, int(overlap.width)), min(192, int(overlap.height))
    stride = 2 if min(width, height) >= 64 else 1
    positions = {
        (int(overlap.col_off + fraction * (overlap.width - width)),
         int(overlap.row_off + fraction * (overlap.height - height)))
        for fraction in (0.17, 0.5, 0.83)
    }
    samples = [
        result for x, y in sorted(positions)
        if (result := _alignment_sample(pan, ms, Window(x, y, width, height), stride)) is not None
    ]
    report["alignment"] = {
        "method": "PAN gradient magnitude compared with bilinear visible-band mean gradients",
        "sample_stride_pan_pixels": stride,
        "search_radius_pan_pixels": 8,
        "offset_convention": "Positive x is right and positive y is down for MS content relative to PAN.",
        "samples": samples,
    }
    suspect = [
        sample for sample in samples if sample["best_correlation"] >= 0.45
        and sample["correlation_gain"] >= 0.08
        and math.hypot(sample["shift_x_pan_pixels"], sample["shift_y_pan_pixels"]) >= 2
    ]
    if suspect:
        _finding(report, "content_shift", "warning", "影像内容出现可疑残余偏移，请核对配准样窗。")
    elif not samples or max(sample["zero_shift_correlation"] for sample in samples) < 0.30:
        _finding(report, "alignment_uncertain", "warning", "有效纹理不足或零偏移相关过弱，不能确认地物对齐。")


def _preflight_sources(pan, ms, pan_path, ms_path):
    report = {"findings": [], "pan": _metadata(pan, pan_path), "ms": _metadata(ms, ms_path)}
    if pan.driver != "GTiff" or ms.driver != "GTiff":
        _finding(report, "format", "error", "PAN 和 MS 均须为 GeoTIFF。")
    if pan.count != 1 or ms.count != 8:
        _finding(report, "band_count", "error", "需要一波段 PAN 和八波段 WV3 顺序的 MS。")
    if any(np.dtype(dtype).kind not in "uif" for dtype in pan.dtypes + ms.dtypes):
        _finding(report, "dtype", "error", "输入必须为实数栅格波段。")
    if not pan.crs or not ms.crs:
        _finding(report, "missing_crs", "error", "两个输入都必须明确声明 CRS 或工程坐标。")
    if not (_north_up(pan.transform) and _north_up(ms.transform)):
        _finding(report, "unsupported_grid", "error", "当前支持北向上、无旋转的仿射栅格。")
    if _status(report) == "rejected":
        report["status"] = "rejected"
        return report

    is_earth = lambda crs: crs.is_geographic or crs.is_projected
    report["coordinate_kind"] = "geographic_reference" if is_earth(pan.crs) else "engineering"
    if not (is_earth(pan.crs) and is_earth(ms.crs)):
        if pan.crs != ms.crs:
            _finding(report, "engineering_crs_mismatch", "error", "工程坐标仅可在完全相同的 CRS 中处理。")
        else:
            _finding(report, "engineering_coordinates", "info", "输入使用工程坐标，结果只有局部像素几何。")

    known_bands = 0
    for index, description in enumerate(ms.descriptions):
        label = "".join(char for char in (description or "").casefold() if char.isalnum())
        if label in _BAND_ALIASES[index]:
            known_bands += 1
        elif any(label in aliases for aliases in _BAND_ALIASES):
            _finding(report, "band_order", "error", f"MS 第 {index + 1} 波段标记为 {description}，预期为 {WV3_BANDS[index]}。")
    report["band_order"] = {"expected": list(WV3_BANDS), "verified_positions": known_bands}
    if known_bands != 8:
        _finding(report, "band_order_unverified", "info", "未识别的波段名按 WV3 标准位置接收，需用供应方资料核对。")

    for field in ("scene_id", "acquisition_date", "acquisition_time"):
        pan_value = report["pan"]["provenance"].get(field)
        ms_value = report["ms"]["provenance"].get(field)
        if pan_value and ms_value and pan_value.strip() != ms_value.strip():
            _finding(report, f"{field}_mismatch", "warning", f"PAN 与 MS 的元数据字段 {field} 不同。")

    if _status(report) != "rejected":
        ms_bounds = ms.bounds
        ms_resolution = ms.res
        if pan.crs != ms.crs:
            ms_bounds = transform_bounds(ms.crs, pan.crs, *ms.bounds)
            transformed, _, _ = calculate_default_transform(ms.crs, pan.crs, ms.width, ms.height, *ms.bounds)
            ms_resolution = transformed.a, abs(transformed.e)
            _finding(report, "crs_reprojection", "info", "MS 将重投影到 PAN CRS。")
        ratio = [ms_resolution[axis] / pan.res[axis] for axis in range(2)]
        report["resolution_ratio_ms_to_pan"] = ratio
        if any(not math.isclose(value, 4, rel_tol=0.12) for value in ratio):
            _finding(report, "resolution_ratio", "error", "该 WV3 模型要求两轴的 MS/PAN 像元分辨率接近 4:1。")
        overlap = _intersection_window(pan, ms_bounds)
        if overlap is None:
            _finding(report, "no_overlap", "error", "找不到足以容纳 PAN 像元的共同覆盖区域。")
        else:
            report["overlap"] = {
                "window": _window_json(overlap),
                "bounds": list(pan.window_bounds(overlap)),
                "transform": list(pan.window_transform(overlap))[:6],
                "pan_fraction": float((overlap.width * overlap.height) / (pan.width * pan.height)),
            }
            if report["overlap"]["pan_fraction"] < 0.999:
                _finding(report, "partial_overlap", "info", "只处理 PAN 和 MS 共同覆盖的区域。")
            if _status(report) != "rejected":
                _check_alignment(report, pan, ms, overlap)
    report["status"] = _status(report)
    return report


def preflight(pan_path, ms_path):
    """Inspect local raster metadata and sampled georeferenced texture agreement."""
    report = {"pan": {"file": Path(pan_path).name}, "ms": {"file": Path(ms_path).name}, "findings": []}
    if not (Path(pan_path).is_file() and Path(ms_path).is_file()):
        _finding(report, "missing_input", "error", "找不到本地 PAN 或 MS 文件。")
    else:
        try:
            with rasterio.open(pan_path) as pan, rasterio.open(ms_path) as ms:
                return _preflight_sources(pan, ms, pan_path, ms_path)
        except (RasterioError, OSError, ValueError, OverflowError) as error:
            _finding(report, "unreadable_input", "error", f"读取输入或计算地理变换失败（{type(error).__name__}）。")
    report["status"] = "rejected"
    return report


def _render_tiles(pan, ms, output, overlap, model, tile_size, halo, scale, progress):
    step = tile_size - 2 * halo
    width, height = int(overlap.width), int(overlap.height)
    pixel_count = 0
    clipped_inputs = 0
    clipped_outputs = 0
    processed = 0
    tiles = math.ceil(width / step) * math.ceil(height / step)
    parameter = next(itertools.chain(model.parameters(), model.buffers()), None)
    device = parameter.device if parameter is not None else torch.device("cpu")
    dtype = parameter.dtype if parameter is not None and parameter.is_floating_point() else torch.float32
    originally_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for y in range(0, height, step):
                for x in range(0, width, step):
                    x1, y1 = min(x + step, width), min(y + step, height)
                    hx, hy = max(0, x - halo), max(0, y - halo)
                    ex, ey = min(width, x1 + halo), min(height, y1 + halo)
                    read_window = Window(overlap.col_off + hx, overlap.row_off + hy, ex - hx, ey - hy)
                    p = _read(pan, window=read_window)
                    m = _read(ms, window=read_window)
                    valid = np.isfinite(p[0]) & np.isfinite(m).all(axis=0)
                    sy, sx = slice(y - hy, y1 - hy), slice(x - hx, x1 - hx)
                    core_valid = valid[sy, sx]
                    values = np.full((8, y1 - y, x1 - x), NODATA, dtype=np.float32)
                    if core_valid.any():
                        for raster in (m, p):
                            core = raster[:, sy, sx]
                            clipped_inputs += int(((core < 0) | (core > scale))[:, core_valid].sum())
                            raster[:, ~valid] = 0
                            np.clip(raster, 0, scale, out=raster)
                            raster /= scale
                        prediction = model(
                            torch.from_numpy(m[None]).to(device=device, dtype=dtype),
                            torch.from_numpy(p[None]).to(device=device, dtype=dtype),
                        )
                        if not isinstance(prediction, torch.Tensor) or prediction.shape != (1, 8, ey - hy, ex - hx):
                            raise ValueError("model output does not match the expected NCHW shape")
                        core_output = prediction[0, :, sy, sx].float().cpu().numpy()[:, core_valid]
                        if not np.isfinite(core_output).all():
                            raise ValueError("model output includes non-finite values for valid input")
                        clipped_outputs += int(((core_output < 0) | (core_output > 1)).sum())
                        values[:, core_valid] = np.clip(core_output, 0, 1) * scale
                        pixel_count += int(core_valid.sum())
                    output.write(values, window=Window(x, y, x1 - x, y1 - y))
                    processed += 1
                    if progress is not None:
                        progress(processed, tiles)
    finally:
        model.train(originally_training)
    return {
        "device": str(device),
        "processed_tiles": processed,
        "valid_pixels": pixel_count,
        "nodata_pixels": width * height - pixel_count,
        "valid_fraction": pixel_count / (width * height),
        "clipped_input_values": clipped_inputs,
        "clipped_output_values": clipped_outputs,
    }


def _spectral_diagnostic(fused, ms):
    coarse_bounds = fused.bounds if fused.crs == ms.crs else transform_bounds(fused.crs, ms.crs, *fused.bounds)
    region = _intersection_window(ms, coarse_bounds)
    if region is None:
        return {"valid_native_ms_pixels": 0}
    absolute = np.zeros(8, dtype=np.float64)
    squared = np.zeros(8, dtype=np.float64)
    valid_count = 0
    angle_sum = 0.0
    angle_count = 0
    with _vrt(fused, ms.crs, ms.transform, ms.width, ms.height, Resampling.average) as downsampled:
        for y in range(0, int(region.height), 256):
            for x in range(0, int(region.width), 256):
                window = Window(region.col_off + x, region.row_off + y,
                                min(256, region.width - x), min(256, region.height - y))
                reference = _read(ms, window=window)
                candidate = _read(downsampled, window=window)
                valid = np.isfinite(reference).all(axis=0) & np.isfinite(candidate).all(axis=0)
                a = reference[:, valid].astype(np.float64)
                b = candidate[:, valid].astype(np.float64)
                difference = a - b
                absolute += np.abs(difference).sum(axis=1)
                squared += np.square(difference).sum(axis=1)
                valid_count += a.shape[1]
                norms = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)
                nonzero = norms > 0
                cosines = np.sum(a[:, nonzero] * b[:, nonzero], axis=0) / norms[nonzero]
                angle_sum += float(np.degrees(np.arccos(np.clip(cosines, -1, 1))).sum())
                angle_count += int(nonzero.sum())
    return {
        "method": "Area-weighted fused output downsampled to the native MS grid, with common valid pixels.",
        "valid_native_ms_pixels": valid_count,
        "per_band_mae_dn": (absolute / valid_count).tolist() if valid_count else None,
        "per_band_rmse_dn": np.sqrt(squared / valid_count).tolist() if valid_count else None,
        "mean_sam_degrees": angle_sum / angle_count if angle_count else None,
        "ground_truth_available": False,
    }


def _seam_diagnostic(fused, core_size):
    samples = []
    for direction, length, cross_length in (
        ("vertical", fused.width, fused.height), ("horizontal", fused.height, fused.width),
    ):
        boundaries = range(core_size, length - 1, core_size)
        cross_width = min(cross_length, 1024)
        cross_offset = (cross_length - cross_width) // 2
        for boundary in boundaries[::max(1, math.ceil(len(boundaries) / 8))]:
            if boundary < 2:
                continue
            if direction == "vertical":
                window = Window(boundary - 2, cross_offset, 4, cross_width)
                image = _read(fused, window=window).transpose(0, 2, 1)
            else:
                window = Window(cross_offset, boundary - 2, cross_width, 4)
                image = _read(fused, window=window)
            differences = np.abs(np.diff(image, axis=1))
            valid = np.isfinite(differences).all(axis=(0, 1))
            if valid.any():
                differences = differences[:, :, valid]
                samples.append({
                    "direction": direction, "offset_in_output_pixels": boundary,
                    "valid_comparison_pixels": int(valid.sum()),
                    "cross_boundary_mae_dn": float(differences[:, 1].mean()),
                    "nearby_mae_dn": float((differences[:, 0].mean() + differences[:, 2].mean()) / 2),
                })
    return {
        "method": "Sampled boundary jumps versus adjacent in-tile jumps; scene edges can also cause differences.",
        "samples": samples,
    }


def _scale_preview(values, reference):
    bands = []
    for channel, original in zip(values, reference):
        valid = original[np.isfinite(original)]
        lo, hi = np.percentile(valid, (2, 98)) if valid.size else (0, 1)
        normalized = np.clip((channel - lo) / max(hi - lo, 1e-6), 0, 1)
        bands.append((np.nan_to_num(normalized) * 255).astype(np.uint8))
    return np.stack(bands, axis=-1)


def _preview(pan, ms, fused, output_path):
    factor = min(1.0, 480 / max(fused.width, fused.height))
    width, height = max(1, round(fused.width * factor)), max(1, round(fused.height * factor))
    transform = _scale_transform(fused.transform, fused.width / width, fused.height / height)
    with _vrt(pan, fused.crs, transform, width, height, Resampling.average) as resized:
        p = _read(resized)
    with _vrt(ms, fused.crs, transform, width, height, Resampling.bilinear) as resized:
        m = _read(resized, indexes=_RGB)
    with _vrt(fused, fused.crs, transform, width, height, Resampling.average) as resized:
        f = _read(resized, indexes=_RGB)
    preview = Image.new("RGB", (width * 3 + 16, height + 25), "#172027")
    draw = ImageDraw.Draw(preview)
    panels = (
        ("PAN", np.repeat(_scale_preview(p, p), 3, axis=2)),
        ("MS", _scale_preview(m, m)),
        ("FUSED", _scale_preview(f, m)),
    )
    for index, (label, image) in enumerate(panels):
        left = index * (width + 8)
        draw.text((left + 4, 4), label, fill="white")
        preview.paste(Image.fromarray(image), (left, 25))
    preview.save(output_path)


def _write_report(report, output_dir):
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", prefix=".report-", suffix=".json", dir=output_dir, delete=False,
    ) as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
    Path(handle.name).replace(output_dir / "report.json")
    return report


def run_scene(pan_path, ms_path, output_dir, model, *, tile_size=256, overlap=32, scale=2047.0, progress=None):
    """Fuse common valid coverage on the PAN grid and write a GeoTIFF, preview, and report."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = preflight(pan_path, ms_path)
    report["preflight_status"] = report["status"]
    report["artifacts"] = {"report": "report.json"}
    if report["status"] != "ready":
        return _write_report(report, output_dir)
    if type(tile_size) is not int or type(overlap) is not int or not (
        tile_size > 0 and 0 <= 2 * overlap < tile_size
        and isinstance(scale, (float, int)) and not isinstance(scale, bool) and math.isfinite(scale) and scale > 0
    ):
        _finding(report, "parameters", "error", "tile_size 必须大于两倍 overlap，scale 须为有限正数。")
        report["status"] = "rejected"
        return _write_report(report, output_dir)
    report["parameters"] = {
        "tile_size": tile_size, "halo_pixels_per_edge": overlap, "core_size": tile_size - 2 * overlap,
        "normalization_max_dn": scale, "ms_resampling": "bilinear",
        "stitching": "overlapping context, write only each disjoint tile core",
        "model": type(model).__name__,
    }
    checkpoint_id = getattr(model, "checkpoint_id", None)
    if isinstance(checkpoint_id, str):
        report["parameters"]["checkpoint_id"] = checkpoint_id
    window = _report_window(report)
    try:
        with tempfile.TemporaryDirectory(dir=output_dir, prefix=".fusion-") as staging:
            fused_path = Path(staging) / "fused.tif"
            preview_path = Path(staging) / "preview.png"
            with rasterio.open(pan_path) as pan, rasterio.open(ms_path) as ms:
                profile = {
                    "driver": "GTiff", "dtype": "float32", "count": 8, "nodata": NODATA,
                    "width": int(window.width), "height": int(window.height),
                    "transform": pan.window_transform(window), "crs": pan.crs,
                    "compress": "deflate", "predictor": 3, "tiled": True,
                    "blockxsize": 256, "blockysize": 256, "BIGTIFF": "IF_SAFER",
                }
                with rasterio.open(fused_path, "w", **profile) as output, _vrt(
                    ms, pan.crs, pan.transform, pan.width, pan.height, Resampling.bilinear,
                ) as aligned:
                    for index, band in enumerate(ms.descriptions, 1):
                        output.set_band_description(index, band or WV3_BANDS[index - 1])
                    output.update_tags(
                        SOURCE_PAN=Path(pan_path).name, SOURCE_MS=Path(ms_path).name,
                        COORDINATE_KIND=report["coordinate_kind"], DN_SCALE=str(scale),
                        AREA_OR_POINT=pan.tags().get("AREA_OR_POINT", "Area"),
                    )
                    report["processing"] = _render_tiles(pan, aligned, output, window, model, tile_size, overlap, scale, progress)
                if report["processing"]["valid_pixels"] == 0:
                    _finding(report, "empty_valid_overlap", "error", "共同覆盖范围内没有同时有效的 PAN/MS 像元。")
                    report["status"] = "rejected"
                    return _write_report(report, output_dir)
                with rasterio.open(fused_path) as fused:
                    report["spectral_diagnostic"] = _spectral_diagnostic(fused, ms)
                    report["stitching_diagnostic"] = _seam_diagnostic(fused, tile_size - 2 * overlap)
                    _preview(pan, ms, fused, preview_path)
            fused_path.replace(output_dir / "fused.tif")
            preview_path.replace(output_dir / "preview.png")
    except InterruptedError:
        raise
    except (RasterioError, OSError, RuntimeError, ValueError) as error:
        _finding(report, "inference_failed", "error", f"融合或产物写入失败（{type(error).__name__}）。")
        report["status"] = "failed"
    else:
        report["status"] = "completed"
        report["artifacts"].update({"fused": "fused.tif", "preview": "preview.png"})
        report["output"] = {
            "crs": report["pan"]["crs"], "transform": report["overlap"]["transform"],
            "width": int(window.width), "height": int(window.height), "band_count": 8, "nodata": NODATA,
            "dtype": "float32", "units": "input digital numbers",
        }
    return _write_report(report, output_dir)
