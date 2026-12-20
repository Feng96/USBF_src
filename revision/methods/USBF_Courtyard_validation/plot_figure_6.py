"""Render Figure 6 from the archived RGB crops and WGS 84 building polygons."""

import argparse
import csv
from datetime import date
from functools import lru_cache
from pathlib import Path
from string import ascii_lowercase

import numpy as np
from matplotlib import get_data_path
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont
from pyproj import Transformer
import rasterio
from shapely import from_wkb
from shapely.ops import transform, unary_union


ROOT = Path(__file__).resolve().parent
PANEL_WIDTH = 972
PANEL_HEIGHT = 930
OUTLINE_COLORS = ['#ffc65a', '#2af2e0', '#e9a5ff']


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


@lru_cache(maxsize=None)
def font(size, bold=False):
    size *= 2
    # Prefer the same bundled font on Linux, macOS and Windows.
    preferred = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    alternatives = ['LiberationSans-Bold.ttf', 'arialbd.ttf'] if bold else ['LiberationSans-Regular.ttf', 'arial.ttf']
    for name in [Path(get_data_path()) / 'fonts' / 'ttf' / preferred, preferred, *alternatives]:
        try:
            return ImageFont.truetype(str(name), size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def get_cases():
    crop_dir = ROOT / 'naip_crops'
    crops = {row['usbf_id']: row for row in read_rows(crop_dir / 'index.csv')}
    for source in sorted(read_rows(ROOT / 'figure_6_sources.csv'), key=lambda row: row['panels']):
        crop = crops[source['usbf_id']]
        if (crop['figure_6_panels'], crop['acquisition_date'], crop['naip_item_id']) != (
            source['panels'], source['date'], source['naip_asset']
        ):
            raise ValueError(f"Crop index and Figure 6 source record disagree for {crop['case_id']}")
        if source['location'] == 'San Marcos':
            path = ROOT.parent / 'USBF_SpaceNet7_validation/data/geometry_triples.parquet'
            keys = ['gba_wkb', 'usbf_wkb', 'reference_wkb']
            filters = [('usbf_id', '=', crop['usbf_id']), ('reference_id', '=', source['reference_feature_id'])]
            record, = pq.read_table(path, columns=keys, filters=filters).to_pylist()
            polygons = [from_wkb(record[key]) for key in keys]
            lon, lat = polygons[2].centroid.coords[0]
        else:
            keys = ['gba', 'usbf', 'county_building']
            filters = [('usbf_id', '=', crop['usbf_id']), ('best_county_id', '=', int(source['reference_feature_id']))]
            record, = pq.read_table(ROOT / 'la_comparison.parquet', columns=[*keys, 'cx', 'cy'], filters=filters).to_pylist()
            polygons = [from_wkb(record[key]) for key in keys]
            lon, lat = record['cx'], record['cy']
        heading = f"{source['location']}, California   •   {lat:.5f}° N, {-lon:.5f}° W"
        taken = date.fromisoformat(crop['acquisition_date'])
        label = f"{taken.day} {['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'][taken.month - 1]} {taken.year}"
        yield crop_dir / crop['filename'], heading, label, polygons


def draw_row(canvas, index, crop_path, heading, date_label, footprints):
    top = 166 + 1080 * index
    draw = ImageDraw.Draw(canvas)
    draw.text((24, top), heading, font=font(34, True), fill='#18252e')
    draw.text((canvas.width - 30, top + 4), date_label, font=font(33), anchor='ra', fill='#415463')

    with rasterio.open(crop_path) as ds:
        project = Transformer.from_crs(4326, ds.crs, always_xy=True).transform
        polygons = [transform(project, geom) for geom in footprints]
        x0, y0, x1, y1 = unary_union(polygons).bounds
        width = max((x1 - x0) * 1.12, (y1 - y0) * 1.12 * PANEL_WIDTH / PANEL_HEIGHT)
        height = width * PANEL_HEIGHT / PANEL_WIDTH
        left = (x0 + x1) / 2 - width / 2
        upper = (y0 + y1) / 2 + height / 2
        window = rasterio.windows.from_bounds(left, upper - height, left + width, upper, ds.transform)
        rgb = ds.read([1, 2, 3], window=window, out_shape=(3, PANEL_HEIGHT, PANEL_WIDTH),
                      resampling=rasterio.enums.Resampling.bilinear, boundless=True)
    photo = Image.fromarray(np.moveaxis(rgb, 0, 2).astype('uint8'))
    for column in range(4):
        panel = photo.copy()
        draw = ImageDraw.Draw(panel)
        if column:
            geom = polygons[column - 1]
            for polygon in geom.geoms if geom.geom_type == 'MultiPolygon' else [geom]:
                for ring in [polygon.exterior, *polygon.interiors]:
                    line = [((x - left) * PANEL_WIDTH / width, (upper - y) * PANEL_HEIGHT / height)
                            for x, y, *_ in ring.coords]
                    draw.line(line, fill='#26323c', width=12, joint='curve')
                    draw.line(line, fill=OUTLINE_COLORS[column - 1], width=8, joint='curve')
        draw.rectangle([0, 0, 108, 104], fill='#142731')
        draw.text((54, 46), ascii_lowercase[index * 4 + column], fill='white', font=font(32, True), anchor='mm')
        if column == 0:
            unit = max(n for n in [1, 2, 5, 10, 20, 50, 100] if n <= .25 * width)
            scale = unit * PANEL_WIDTH / width
            draw.text((34, PANEL_HEIGHT - 124), f'{unit} m', font=font(29, True), fill='white',
                      stroke_width=6, stroke_fill='#20252a')
            endpoints = (34, PANEL_HEIGHT - 34, 34 + scale, PANEL_HEIGHT - 34)
            draw.line(endpoints, width=16, fill='#18242c')
            draw.line(endpoints, width=8, fill='white')
        if column == 3:
            name = 'SpaceNet 7' if index == 0 else 'Los Angeles County'
            draw.text((PANEL_WIDTH - 20, PANEL_HEIGHT - 20), name, anchor='rs',
                      font=font(27, True), fill='white', stroke_width=6, stroke_fill='#142731')
        canvas.paste(panel, (24 + column * (PANEL_WIDTH + 28), top + 98))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('Figure_6_reproduced.png'))
    args = parser.parse_args()
    canvas = Image.new('RGB', (4020, 2284), 'white')
    draw = ImageDraw.Draw(canvas)
    for column, title in enumerate(['NAIP imagery', 'GBA', 'USBF', 'Reference']):
        draw.text((24 + column * (PANEL_WIDTH + 28), 20), title, font=font(43, True), fill='#15273a')
    for index, case in enumerate(get_cases()):
        draw_row(canvas, index, *case)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output, format='PNG', dpi=(600, 600))


if __name__ == '__main__':
    main()
