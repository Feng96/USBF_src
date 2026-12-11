"""Test geographic overlap with model-development windows and summarize both courtyard samples.

Inputs: the 31-building Los Angeles GeoParquet (WGS84) and documented_model_patch_bounds.csv
from the five-site validation package. Requires PyArrow, Shapely 2, and pyproj.
"""
from argparse import ArgumentParser
import csv
from pathlib import Path
from statistics import mean, median
import pyarrow.parquet as pq
from pyproj import Transformer
from shapely import from_wkb
from shapely.geometry import box
from shapely.ops import transform
from shapely.strtree import STRtree


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def pieces(geometry):
    if geometry is None or geometry.is_empty:
        return []
    if geometry.geom_type == 'Polygon':
        return [geometry]
    return [p for part in geometry.geoms for p in pieces(part)]


def iou(a, b):
    return a.intersection(b).area / a.union(b).area


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('la_comparison', type=Path)
    cli.add_argument('patch_bounds', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with args.patch_bounds.open() as f:
        patches = list(csv.DictReader(f))
    tree = STRtree([box(*[float(p[k]) for k in ('west', 'south', 'east', 'north')]) for p in patches])
    project = Transformer.from_crs(4326, 5070, always_xy=True).transform
    output = []
    for case in pq.read_table(args.la_comparison).to_pylist():
        g, u = from_wkb(case['gba']), from_wkb(case['usbf'])
        hits = sorted(set(tree.query(g, predicate='intersects')) | set(tree.query(u, predicate='intersects')))
        material = str(case['material_cut']).lower() == 'true'
        ref = from_wkb(case['county_local_courtyard'])
        cut = from_wkb(case['new_cut'])
        cut_area = transform(project, cut) if cut is not None else None
        local = None
        if material:
            max_patch = max(pieces(cut_area), key=lambda part: part.area)
            local = max((iou(max_patch, transform(project, part)) for part in pieces(ref)), default=0.0)
        before = after = None
        if material and case['building_match_status'] == 'unique':
            county = transform(project, from_wkb(case['county_building']))
            footprint = transform(project, g)
            before = iou(footprint, county)
            after = iou(footprint.difference(cut_area), county)
        output.append(dict(case_id=case['case_id'], usbf_id=case['usbf_id'],
                           intersects_model_window=bool(hits), window_count=len(hits),
                           patch_ids='|'.join(patches[j]['patch_id'] for j in hits),
                           patch_splits='|'.join(sorted({patches[j]['split'] for j in hits})),
                           material=material, local_county_opening_iou=local,
                           whole_gba_iou=before, whole_courtyard_only_iou=after))
    summaries = []
    for label, rows in [('county_tagged', output),
                        ('outside_documented_development_windows', [r for r in output if not r['intersects_model_window']])]:
        eligible = [r for r in rows if r['material']]
        matched = [r for r in eligible if r['local_county_opening_iou'] >= 0.5]
        whole = [r for r in eligible if r['whole_gba_iou'] is not None]
        before = mean(r['whole_gba_iou'] for r in whole)
        after = mean(r['whole_courtyard_only_iou'] for r in whole)
        summaries.append(dict(sample=label, model_windows=len(patches), tagged=len(rows),
                              material=len(eligible), matched_county_opening=len(matched),
                              median_opening_iou_matched=median(r['local_county_opening_iou'] for r in matched),
                              unambiguous_whole_buildings=len(whole), mean_gba_iou=before,
                              mean_courtyard_only_iou=after, mean_change_pp=100*(after-before),
                              whole_iou_increased=sum(r['whole_courtyard_only_iou']>r['whole_gba_iou'] for r in whole),
                              whole_iou_decreased=sum(r['whole_courtyard_only_iou']<r['whole_gba_iou'] for r in whole)))
    write_csv(args.output/'development_window_intersections.csv', output)
    write_csv(args.output/'courtyard_development_sensitivity.csv', summaries)


if __name__ == '__main__':
    main()
