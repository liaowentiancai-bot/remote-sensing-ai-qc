"""Copy a contiguous native PAN/MS window from one Maxar Open Data WorldView-3 acquisition."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import rasterio
from rasterio.windows import Window


CATALOG_ID = "10400100A4C67F00"
COLLECTION_URL = "https://registry.opendata.aws/digital-globe-open-data/"
BASE_URL = (
    "https://maxar-opendata.s3.amazonaws.com/events/Earthquake-Myanmar-March-2025/ard/"
    f"47/122022102203/2025-02-14/{CATALOG_ID}"
)
SOURCE_STAC = BASE_URL + ".json"
SOURCE_ASSETS = {"pan_analytic": BASE_URL + "-pan.tif", "ms_analytic": BASE_URL + "-ms.tif"}
MS_BANDS = {
    "BAND_C": "Coastal", "BAND_B": "Blue", "BAND_G": "Green", "BAND_Y": "Yellow",
    "BAND_R": "Red", "BAND_RE": "Red Edge", "BAND_N": "NIR1", "BAND_N2": "NIR2",
}
RATIO = 4
SAMPLE_STRIDE = 7
STRIP_ROWS = 256 * SAMPLE_STRIDE


def file_sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _validate_source(source, asset, epsg, count):
    if source.count != count or source.crs is None or source.crs.to_epsg() != epsg:
        raise ValueError("Raster band count or CRS disagrees with the acquisition metadata")
    if [source.height, source.width] != asset["proj:shape"] or not np.allclose(
        source.transform[:6], asset["proj:transform"][:6], rtol=0, atol=1e-8,
    ):
        raise ValueError("Raster grid disagrees with the acquisition metadata")


def _copy_window(source, window, path, indexes, descriptions, provenance):
    width, height = int(window.width), int(window.height)
    if window.col_off + width > source.width or window.row_off + height > source.height:
        raise ValueError("The requested native window runs outside the source raster")
    if {source.dtypes[index - 1] for index in indexes} != {"uint16"}:
        raise ValueError("Expected the native unsigned 16-bit ARD data type")
    valid_count = 0
    smallest = [65535] * len(indexes)
    largest = [0] * len(indexes)
    above_pilot_scale = [0] * len(indexes)
    samples = [[] for _ in indexes]
    with rasterio.open(
        path, "w", driver="GTiff", count=len(indexes), width=width, height=height,
        dtype="uint16", transform=source.window_transform(window), crs=source.crs,
        tiled=True, blockxsize=256, blockysize=256, compress="deflate",
    ) as target:
        for y in range(0, height, STRIP_ROWS):
            strip_height = min(STRIP_ROWS, height - y)
            source_window = Window(window.col_off, window.row_off + y, width, strip_height)
            target_window = Window(0, y, width, strip_height)
            values = source.read(indexes, window=source_window)
            common = np.all(source.read_masks(indexes, window=source_window) != 0, axis=0)
            target.write(values, window=target_window)
            target.write_mask(common, window=target_window)
            count = int(common.sum())
            valid_count += count
            if not count:
                continue
            sample_mask = common[::SAMPLE_STRIDE, ::SAMPLE_STRIDE]
            for index, band in enumerate(values):
                valid = band[common]
                smallest[index] = min(smallest[index], int(valid.min()))
                largest[index] = max(largest[index], int(valid.max()))
                above_pilot_scale[index] += np.count_nonzero(valid > 2047)
                samples[index].append(band[::SAMPLE_STRIDE, ::SAMPLE_STRIDE][sample_mask])
        target.update_tags(**provenance)
        for index, description in enumerate(descriptions, 1):
            target.set_band_description(index, description)
    if not valid_count:
        raise ValueError("The requested native window contains no valid source coverage")
    if path.with_suffix(path.suffix + ".msk").exists():
        raise RuntimeError("GeoTIFF export produced an external mask")
    statistics = []
    for index, description in enumerate(descriptions):
        sampled = np.concatenate(samples[index])
        quantiles = np.quantile(sampled, (0.5, 0.99, 0.999)).tolist() if sampled.size else None
        statistics.append({
            "band": description, "min": smallest[index], "max": largest[index],
            "sampled_q50_q99_q999": quantiles,
            "fraction_above_pilot_dn_scale_2047": float(above_pilot_scale[index] / valid_count),
        })
    return {
        "file": path.name, "sha256": file_sha256(path), "bytes": path.stat().st_size,
        "shape_yx": [height, width], "transform": list(source.window_transform(window)[:6]),
        "source_window_xywh": list(window.flatten()), "source_band_indexes": indexes,
        "bounds": list(source.window_bounds(window)), "dtype": "uint16",
        "valid_pixel_count": valid_count, "valid_fraction": valid_count / (width * height),
        "source_scales": list(source.scales), "source_offsets": list(source.offsets),
        "statistics_sample_stride": SAMPLE_STRIDE, "band_statistics": statistics,
    }


def prepare_crop(stac, inputs, output, x, y, size):
    if min(x, y) < 0 or size <= 0 or any(number % RATIO for number in (x, y, size)):
        raise ValueError("PAN offset and size must be multiples of four within the native grid")
    properties = stac["properties"]
    if properties["platform"] != "WV03" or properties["catalog_id"] != CATALOG_ID:
        raise ValueError("Metadata belongs to a different sensor or acquisition")
    pan_asset, ms_asset = (stac["assets"][item] for item in SOURCE_ASSETS)
    band_ids = [band["name"] for band in ms_asset["eo:bands"]]
    if len(band_ids) != len(MS_BANDS) or set(band_ids) != set(MS_BANDS):
        raise ValueError("The source does not list exactly the expected WorldView-3 VNIR bands")
    ms_indexes = [band_ids.index(band) + 1 for band in MS_BANDS]
    pan_window = Window(x, y, size, size)
    ms_window = Window(x // RATIO, y // RATIO, size // RATIO, size // RATIO)
    provenance = {
        "SCENE_ID": CATALOG_ID, "SENSOR": "WorldView-3", "ACQUISITION_TIME": properties["datetime"],
        "DATA_ORIGIN": "Maxar Open Data Program", "AREA_OR_POINT": "Area",
    }
    with rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_TIFF_INTERNAL_MASK=True,
        GDAL_HTTP_TIMEOUT="45", GDAL_HTTP_MAX_RETRY="2", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
    ), rasterio.open(inputs["pan_analytic"]) as pan, rasterio.open(inputs["ms_analytic"]) as ms:
        _validate_source(pan, pan_asset, properties["proj:epsg"], 1)
        _validate_source(ms, ms_asset, properties["proj:epsg"], 8)
        if not np.allclose(pan.window_bounds(pan_window), ms.window_bounds(ms_window), rtol=0, atol=1e-7):
            raise ValueError("The selected PAN and MS windows do not cover the same geographic bounds")
        return {
            "pan": _copy_window(
                pan, pan_window, output / "pan.tif", [1], ["PAN"],
                {**provenance, "DATA_SOURCE": SOURCE_ASSETS["pan_analytic"]},
            ),
            "ms": _copy_window(
                ms, ms_window, output / "ms.tif", ms_indexes, list(MS_BANDS.values()),
                {**provenance, "DATA_SOURCE": SOURCE_ASSETS["ms_analytic"]},
            ),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/large-scene/source"))
    parser.add_argument("--x", type=int, default=5120)
    parser.add_argument("--y", type=int, default=6656)
    parser.add_argument("--size", type=int, default=4096)
    parser.add_argument("--whole-asset", action="store_true", help="Keep the entire native raster extent and mask")
    parser.add_argument("--local-source", type=Path, help="Directory containing the three original Maxar assets")
    args = parser.parse_args()
    if not args.whole_asset and not 64 <= args.size <= 8192:
        parser.error("size must be between 64 and 8192 pixels")

    stac_name = CATALOG_ID + ".json"
    if args.local_source:
        stac_bytes = (args.local_source / stac_name).read_bytes()
        inputs = {key: args.local_source / url.rsplit("/", 1)[-1] for key, url in SOURCE_ASSETS.items()}
    else:
        with urlopen(SOURCE_STAC, timeout=20) as response:
            stac_bytes = response.read(64 * 1024 + 1)
        inputs = {key: "/vsicurl/" + url for key, url in SOURCE_ASSETS.items()}
    if len(stac_bytes) > 64 * 1024:
        raise ValueError("Unexpected oversized STAC item")
    stac = json.loads(stac_bytes)
    x, y, size = args.x, args.y, args.size
    if args.whole_asset:
        height, width = stac["assets"]["pan_analytic"]["proj:shape"]
        if height != width:
            raise ValueError("The full asset must cover the square published native grid")
        x, y, size = 0, 0, width
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir, prefix=".native-crop-") as directory:
        staging = Path(directory)
        crops = prepare_crop(stac, inputs, staging, x, y, size)
        scope = "whole_asset" if args.whole_asset else "contiguous_window"
        report = {
            "source": "Maxar Open Data Program", "catalog": COLLECTION_URL,
            "license": "CC BY-NC 4.0", "stac_url": SOURCE_STAC,
            "stac_sha256": hashlib.sha256(stac_bytes).hexdigest(), "asset_urls": SOURCE_ASSETS,
            "catalog_id": CATALOG_ID, "scene_location": "Bangkok, Thailand", "properties": stac["properties"],
            "native_shape_yx": {key: stac["assets"][key]["proj:shape"] for key in SOURCE_ASSETS},
            "local_originals": ({
                key: {"bytes": path.stat().st_size, "sha256": file_sha256(path)} for key, path in inputs.items()
            } if args.local_source else None),
            "scope": scope,
            "method": "The original analytic windows and their masks are copied at native resolution. Pixel values are preserved, with MS bands ordered as documented by the item STAC.",
            "crops": crops,
        }
        (staging / stac_name).write_bytes(stac_bytes)
        (staging / "source.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        for name in ("pan.tif", "ms.tif", stac_name, "source.json"):
            (staging / name).replace(args.output_dir / name)
    print(f"Saved {size} × {size} PAN and {size // RATIO} × {size // RATIO} MS in {args.output_dir}")


if __name__ == "__main__":
    main()
