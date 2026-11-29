import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from tools.benchmark_large_scene import _seam_summary
from tools import fetch_worldview_scene
from tools.fetch_worldview_scene import CATALOG_ID, MS_BANDS, prepare_crop


def test_native_crop_preserves_projected_grid_values_and_mask(tmp_path, monkeypatch):
    """Synthetic arrays check copy mechanics, independently of the live data benchmark."""
    workspace = tmp_path / "crops"
    workspace.mkdir()
    monkeypatch.setattr(fetch_worldview_scene, "STRIP_ROWS", fetch_worldview_scene.SAMPLE_STRIDE)
    items = {}
    inputs = {}
    vendor_order = list(reversed(MS_BANDS))
    for name, resolution, size, bands in (
        ("pan_analytic", 0.5, 32, ["BAND_P"]), ("ms_analytic", 2, 8, vendor_order),
    ):
        path = tmp_path / f"{name}.tif"
        transform = from_origin(660000, 1550000, resolution, resolution)
        values = np.stack([np.arange(size * size, dtype=np.uint16).reshape(size, size) + index * 50
                           for index in range(len(bands))])
        mask = np.ones((size, size), dtype=bool)
        mask[size // 4, size // 4] = False
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(
            path, "w", driver="GTiff", crs="EPSG:32647", transform=transform,
            width=size, height=size, count=len(bands), dtype=values.dtype,
        ) as output:
            output.write(values)
            output.write_mask(mask)
        inputs[name] = path
        items[name] = {"proj:shape": [size, size], "proj:transform": list(transform),
                       "eo:bands": [{"name": band} for band in bands]}

    stac = {"properties": {"platform": "WV03", "catalog_id": CATALOG_ID, "datetime": "2025-02-14 04:02:15Z",
                           "proj:epsg": 32647}, "assets": items}
    result = prepare_crop(stac, inputs, workspace, x=8, y=8, size=16)
    assert result["pan"]["source_window_xywh"] == [8, 8, 16, 16]
    assert result["ms"]["source_window_xywh"] == [2, 2, 4, 4]
    assert result["pan"]["bounds"] == result["ms"]["bounds"]
    assert result["pan"]["valid_pixel_count"] == 255
    assert result["ms"]["valid_pixel_count"] == 15
    assert result["ms"]["source_band_indexes"] == [8, 7, 6, 5, 4, 3, 2, 1]
    with rasterio.open(workspace / "ms.tif") as copied:
        assert copied.descriptions == tuple(MS_BANDS.values())
        assert copied.crs.to_epsg() == 32647
        assert copied.read(1)[0, 1] == 2 * 8 + 3 + 7 * 50
        assert copied.dataset_mask()[0, 0] == 0
    with pytest.raises(ValueError, match="multiples of four"):
        prepare_crop(stac, inputs, workspace, x=7, y=8, size=16)


def test_seam_aggregate_weights_by_valid_pairs_and_handles_empty():
    summary = _seam_summary({"samples": [
        {"valid_comparison_pixels": 10, "cross_boundary_mae_dn": 6.0, "nearby_mae_dn": 4.0},
        {"valid_comparison_pixels": 30, "cross_boundary_mae_dn": 2.0, "nearby_mae_dn": 2.0},
    ]})
    assert summary == {
        "sampled_boundary_count": 2, "valid_pixel_pairs": 40,
        "weighted_cross_boundary_mae_dn": 3.0, "weighted_nearby_mae_dn": 2.5,
        "cross_to_nearby_ratio": 1.2,
    }
    assert _seam_summary({"samples": []})["cross_to_nearby_ratio"] is None
