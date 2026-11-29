import json

import numpy as np
import pytest
import rasterio
import torch
from PIL import Image
from rasterio.crs import CRS
from rasterio.transform import from_origin

from geo import NODATA, WV3_BANDS, preflight, run_scene


class LmsBaseline(torch.nn.Module):
    def forward(self, lms, pan):
        assert lms.shape[0] == 1 and lms.shape[1] == 8
        assert pan.shape[1] == 1 and pan.shape[-2:] == lms.shape[-2:]
        return lms


def _surface():
    y, x = np.mgrid[:28, :32]
    coarse = 650 + 160 * np.sin(x * 0.54) + 125 * np.cos(y * 0.62)
    coarse += 280 * np.exp(-((x - 11) ** 2 + (y - 16) ** 2) / 10)
    coarse += 150 * np.exp(-((x - 23) ** 2 + (y - 7) ** 2) / 6)
    return coarse


def _upsample(coarse):
    height, width = coarse.shape
    xp = (np.arange(width * 4) + 0.5) / 4 - 0.5
    yp = (np.arange(height * 4) + 0.5) / 4 - 0.5
    horizontal = np.stack([np.interp(xp, np.arange(width), row) for row in coarse])
    return np.stack([np.interp(yp, np.arange(height), column) for column in horizontal.T], axis=1)


def _raster(path, data, crs, transform, descriptions):
    with rasterio.open(
        path, "w", driver="GTiff", width=data.shape[2], height=data.shape[1], count=data.shape[0],
        dtype="uint16", nodata=65535, crs=crs, transform=transform,
    ) as dataset:
        dataset.write(data.astype(np.uint16))
        dataset.descriptions = descriptions
        dataset.update_tags(SCENE_ID="synthetic-fixture", DATA_ORIGIN="test-pattern")


def _pair(tmp_path, *, shift=0, crop=0, descriptions=WV3_BANDS, crs="EPSG:32650", flat=False):
    coarse = _surface()
    if flat:
        coarse[:] = 500
    pan = np.roll(_upsample(coarse), shift, axis=1)[None]
    ms = np.stack([coarse * (0.8 + band * 0.05) + band * 7 for band in range(8)])
    pan[:, :4, :4] = 65535
    ms[:, 4:6, 4:6] = 65535
    pan_path, ms_path = tmp_path / "pan.tif", tmp_path / "ms.tif"
    _raster(pan_path, pan, crs, from_origin(500000, 4200000, 1, 1), ("Panchromatic",))
    _raster(ms_path, ms[:, :, crop:], crs, from_origin(500000 + crop * 4, 4200000, 4, 4), descriptions)
    return pan_path, ms_path


def test_geotiff_output_keeps_pan_crop_and_nodata(tmp_path):
    pan, ms = _pair(tmp_path, crop=1)
    checked = preflight(pan, ms)
    assert checked["status"] == "ready", checked
    assert checked["overlap"]["window"] == {"col_off": 4, "row_off": 0, "width": 124, "height": 112}
    progress = []
    output = tmp_path / "output"
    report = run_scene(
        pan, ms, output, LmsBaseline(), tile_size=48, overlap=6,
        progress=lambda done, total: progress.append((done, total)),
    )
    assert report["status"] == "completed", report
    assert report["processing"]["nodata_pixels"] > 0
    assert progress[-1] == (16, 16)
    with rasterio.open(output / "fused.tif") as fused:
        assert fused.crs.to_epsg() == 32650
        assert fused.transform == from_origin(500004, 4200000, 1, 1)
        assert (fused.width, fused.height, fused.count) == (124, 112, 8)
        assert fused.descriptions == WV3_BANDS
        assert fused.nodata == NODATA
        valid = fused.read(masked=True)
        assert valid.mask[:, 20, 16].all()
        assert not valid.mask[:, 40, 40].any()
    assert Image.open(output / "preview.png").size == (388, 137)
    assert report["spectral_diagnostic"]["valid_native_ms_pixels"] > 0
    assert report["stitching_diagnostic"]["samples"]
    assert json.loads((output / "report.json").read_text(encoding="utf-8")) == report


def test_visible_shift_is_routed_to_review_without_fusion(tmp_path):
    pan, ms = _pair(tmp_path, shift=4)
    report = run_scene(pan, ms, tmp_path / "output", LmsBaseline())
    assert report["status"] == "review", report
    assert "content_shift" in {finding["code"] for finding in report["findings"]}
    assert abs(report["alignment"]["samples"][0]["shift_x_pan_pixels"]) >= 2
    assert report["artifacts"] == {"report": "report.json"}
    assert not (tmp_path / "output" / "fused.tif").exists()


def test_explicit_wrong_band_order_and_missing_crs_are_rejected(tmp_path):
    wrong = ("Red", *WV3_BANDS[1:])
    pan, ms = _pair(tmp_path, descriptions=wrong)
    report = preflight(pan, ms)
    assert report["status"] == "rejected"
    assert "band_order" in {finding["code"] for finding in report["findings"]}
    pan, ms = _pair(tmp_path, crs=None)
    report = preflight(pan, ms)
    assert report["status"] == "rejected"
    assert "missing_crs" in {finding["code"] for finding in report["findings"]}


def test_textureless_pair_needs_review(tmp_path):
    pan, ms = _pair(tmp_path, flat=True)
    report = preflight(pan, ms)
    assert report["status"] == "review", report
    assert "alignment_uncertain" in {finding["code"] for finding in report["findings"]}


def test_explicit_engineering_crs_keeps_relative_geometry(tmp_path):
    crs = CRS.from_wkt(
        'LOCAL_CS["Synthetic pixel grid",LOCAL_DATUM["Arbitrary image coordinates",0],'
        'UNIT["pixel",1],AXIS["Easting",EAST],AXIS["Northing",NORTH]]'
    )
    pan, ms = _pair(tmp_path, crs=crs)
    output = tmp_path / "output"
    report = run_scene(pan, ms, output, LmsBaseline())
    assert report["status"] == "completed", report
    assert report["coordinate_kind"] == "engineering"
    with rasterio.open(output / "fused.tif") as fused:
        assert not (fused.crs.is_projected or fused.crs.is_geographic)


def test_raster_dataset_mask_is_respected(tmp_path):
    pan, ms = _pair(tmp_path)
    with rasterio.open(ms, "r+") as raster:
        valid = np.full((raster.height, raster.width), 255, dtype=np.uint8)
        valid[10:14, 10:14] = 0
        raster.write_mask(valid)
    output = tmp_path / "output"
    report = run_scene(pan, ms, output, LmsBaseline())
    assert report["status"] == "completed", report
    with rasterio.open(output / "fused.tif") as fused:
        assert fused.read(masked=True).mask[:, 47, 47].all()


def test_worker_shutdown_can_interrupt_at_tile_boundary(tmp_path):
    pan, ms = _pair(tmp_path)
    output = tmp_path / "output"

    def stop_worker(_done, _total):
        raise InterruptedError("shutting down")

    with pytest.raises(InterruptedError, match="shutting down"):
        run_scene(pan, ms, output, LmsBaseline(), progress=stop_worker)
    assert not (output / "fused.tif").exists()
