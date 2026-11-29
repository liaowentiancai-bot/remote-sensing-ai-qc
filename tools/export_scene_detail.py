"""Render a shared-stretch PAN/MS/fusion detail from georeferenced rasters."""

import argparse
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw
from rasterio.enums import Resampling
from rasterio.windows import Window

from geo import _RGB, _read, _scale_preview, _vrt


def export_detail(pan_path, ms_path, fused_path, window, output, source):
    x, y, width, height = map(int, window.flatten())
    with rasterio.open(pan_path) as pan, rasterio.open(ms_path) as ms, rasterio.open(fused_path) as fused:
        if x < 0 or y < 0 or not (1 <= width <= 1024 and 1 <= height <= 1024):
            raise ValueError("Choose a positive detail window of at most 1024 pixels per side")
        if x + width > fused.width or y + height > fused.height:
            raise ValueError("The detail window extends outside the fused raster")
        if pan.crs is None or ms.crs is None or fused.crs is None or min(ms.count, fused.count) < max(_RGB):
            raise ValueError("Expected a georeferenced PAN and 8-band MS/fusion pair")

        transform = fused.window_transform(window)
        with _vrt(pan, fused.crs, transform, width, height, Resampling.bilinear) as aligned:
            pan_crop = _read(aligned, indexes=[1])
        with _vrt(ms, fused.crs, transform, width, height, Resampling.bilinear) as aligned:
            ms_crop = _read(aligned, indexes=_RGB)
        fused_crop = _read(fused, window=window, indexes=_RGB)

    panels = (
        ("PAN", np.repeat(_scale_preview(pan_crop, pan_crop), 3, axis=2)),
        ("MS | bilinear", _scale_preview(ms_crop, ms_crop)),
        ("GGPNet | fused", _scale_preview(fused_crop, ms_crop)),
    )
    size = min(1, 420 / max(width, height))
    panel_width, panel_height = max(1, round(width * size)), max(1, round(height * size))
    margin, gap = 18, 10
    canvas = Image.new("RGB", (2 * margin + 2 * gap + 3 * panel_width, panel_height + 94), "#eef2f7")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 13), "WorldView-3 detail | same location and pixel grid", fill="#19283b", font_size=16)
    for index, (label, pixels) in enumerate(panels):
        left = margin + index * (panel_width + gap)
        draw.text((left, 39), label, fill="#235994", font_size=14)
        panel = Image.fromarray(pixels).resize((panel_width, panel_height), Image.Resampling.LANCZOS)
        canvas.paste(panel, (left, 59))
    draw.text((margin, panel_height + 69), source, fill="#4d6075", font_size=12)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pan", required=True, type=Path)
    parser.add_argument("--ms", required=True, type=Path)
    parser.add_argument("--fused", required=True, type=Path)
    parser.add_argument("--window", required=True, type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source", required=True, help="Attribution shown below the comparison")
    args = parser.parse_args()
    export_detail(args.pan, args.ms, args.fused, Window(*args.window), args.output, args.source)


if __name__ == "__main__":
    main()
