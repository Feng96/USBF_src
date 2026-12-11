"""Reproduce site translation, spatial holdout, area bounds and changed-area support."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyproj
import shapely
from shapely.affinity import translate

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'code'))
from scoring import score_frame

SITES = ('contra_costa', 'san_marcos', 'benton', 'clark', 'fulton')
ID = ['site_slug', 'source', 'upstream_id', 'usbf_id', 'reference_id', 'modification_type']
METRICS = ('iou', 'bf1_1m', 'bf1_2m')
TO_METRIC = pyproj.Transformer.from_crs(4326, 5070, always_xy=True)


def project(wkb):
    return shapely.transform(shapely.from_wkb(wkb.to_numpy()), TO_METRIC.transform, interleaved=False)


def bound(area, reference_area):
    return np.minimum(area, reference_area) / np.maximum(area, reference_area)


def iou(footprint, reference):
    return shapely.area(shapely.intersection(footprint, reference)) / shapely.area(shapely.union(footprint, reference))


def site_results(site, rows):
    original, delivered, reference = (project(rows[c]) for c in ('gba_wkb', 'usbf_wkb', 'reference_wkb'))
    edited = rows.modified.to_numpy(dtype=bool)
    assert np.array_equal(edited, ~shapely.equals(original, delivered))
    original_centers = shapely.get_coordinates(shapely.centroid(original))
    residual = shapely.get_coordinates(shapely.centroid(reference)) - original_centers
    assert len(residual) == len(rows)
    calibration = ~edited
    dx, dy = np.median(residual[calibration], axis=0)
    changes = rows.loc[edited, ID].copy().reset_index(drop=True)
    calibration_row = dict(site_slug=site, calibration_buildings=int(calibration.sum()),
                           edited_test_buildings=len(changes), dx_m=dx, dy_m=dy)

    # Split on GBA centroid coordinates, then fit outside each test quadrant.
    split = np.median(original_centers, axis=0)
    quadrants = np.char.add(np.where(original_centers[:, 1] >= split[1], 'N', 'S'),
                            np.where(original_centers[:, 0] >= split[0], 'E', 'W'))
    holdout_offsets = []
    holdout_score = np.full(len(rows), np.nan)
    for quadrant in ('NE', 'NW', 'SE', 'SW'):
        fit = calibration & (quadrants != quadrant)
        test = edited & (quadrants == quadrant)
        assert fit.any() and not np.any(fit & test)
        sx, sy = np.median(residual[fit], axis=0)
        holdout_offsets.append(dict(site_slug=site, quadrant=quadrant, split_x_m=split[0],
                                    split_y_m=split[1], calibration_buildings=int(fit.sum()),
                                    edited_test_buildings=int(test.sum()), dx_m=sx, dy_m=sy))
        shifted = [translate(p, xoff=sx, yoff=sy) for p in original[test]]
        holdout_score[test] = iou(shifted, reference[test])

    original, delivered, reference = (p[edited] for p in (original, delivered, reference))
    scored = []
    for gba, usbf, ref in zip(original, delivered, reference):
        native = score_frame(gba, usbf, ref)
        shifted = score_frame(translate(gba, xoff=dx, yoff=dy), usbf, ref)
        record = {}
        for metric in METRICS:
            record['gba_'+metric] = native['gba_'+metric]
            record['translated_gba_'+metric] = shifted['gba_'+metric]
            record['usbf_'+metric] = native['usbf_'+metric]
            assert abs(native['usbf_'+metric] - shifted['usbf_'+metric]) < 1e-9
        scored.append(record)
    translation = changes.join(pd.DataFrame(scored))
    translation['held_out_quadrant'] = quadrants[edited]
    translation['held_out_translated_gba_iou'] = holdout_score[edited]
    assert translation.held_out_translated_gba_iou.notna().all()

    area = changes.copy()
    area['reference_m2'], area['gba_m2'], area['usbf_m2'] = map(shapely.area, (reference, original, delivered))
    area['gba_iou'], area['usbf_iou'] = iou(original, reference), iou(delivered, reference)
    np.testing.assert_allclose(area[['gba_iou','usbf_iou']], translation[['gba_iou','usbf_iou']], atol=1e-10, rtol=0)
    for product in ('gba', 'usbf'):
        area[product+'_translation_bound'] = bound(area[product+'_m2'], area.reference_m2)
        assert (area[product+'_iou'] <= area[product+'_translation_bound'] + 1e-10).all()
    tolerance = 0.01 + 1e-12
    area['usbf_above_gba_bound'] = area.usbf_iou - area.gba_translation_bound > tolerance
    area['gba_above_usbf_bound'] = area.gba_iou - area.usbf_translation_bound > tolerance
    assert not (area.usbf_above_gba_bound & area.gba_above_usbf_bound).any()
    added, removed = shapely.difference(delivered, original), shapely.difference(original, delivered)
    area['added_m2'] = shapely.area(added)
    area['added_inside_reference_m2'] = shapely.area(shapely.intersection(added, reference))
    area['removed_m2'] = shapely.area(removed)
    area['removed_outside_reference_m2'] = shapely.area(shapely.difference(removed, reference))
    np.testing.assert_allclose(area.usbf_m2 - area.gba_m2, area.added_m2 - area.removed_m2, atol=1e-5, rtol=0)
    return calibration_row, holdout_offsets, translation, area


def rebuild(output):
    output.mkdir(parents=True, exist_ok=True)
    fixed = pd.read_parquet(ROOT/'data/geometry_triples.parquet')
    offsets, holdouts, scores, areas = [], [], [], []
    for site in SITES:
        fit, holdout, scored, area = site_results(site, fixed.loc[fixed.site_slug.eq(site)])
        offsets.append(fit)
        holdouts.extend(holdout)
        scores.append(scored)
        areas.append(area)
    scored = pd.concat(scores, ignore_index=True)
    area = pd.concat(areas, ignore_index=True)
    assert len(scored) == len(area) == fixed.modified.sum()
    assert scored.usbf_id.is_unique and scored.reference_id.is_unique
    combined = dict(site_slug='all', calibration_buildings=int((~fixed.modified).sum()),
                    edited_test_buildings=len(scored), dx_m=np.nan, dy_m=np.nan)
    offsets.append(combined)

    means, bounds, strips = [], [], []
    for site in (*SITES, 'all'):
        group = scored if site == 'all' else scored.loc[scored.site_slug.eq(site)]
        changed = area if site == 'all' else area.loc[area.site_slug.eq(site)]
        scores_to_average = [p+'_'+m for m in METRICS for p in ('gba','translated_gba','usbf')]
        scores_to_average.append('held_out_translated_gba_iou')
        means.append(dict(site_slug=site, edited=len(group), **group[scores_to_average].mean().to_dict()))
        forward, reverse = changed[['usbf_above_gba_bound','gba_above_usbf_bound']].sum()
        bounds.append(dict(site_slug=site, edited=len(changed), usbf_above_gba_bound=forward,
                           gba_above_usbf_bound=reverse, inconclusive=len(changed)-forward-reverse))
        strip = changed[['added_m2','added_inside_reference_m2','removed_m2','removed_outside_reference_m2']].sum()
        strips.append(dict(site_slug=site, edited=len(changed), **strip.to_dict(),
                           added_inside_fraction=strip.added_inside_reference_m2 / strip.added_m2,
                           removed_outside_fraction=strip.removed_outside_reference_m2 / strip.removed_m2))
    for name, table in [('table_s11a_calibration', offsets), ('table_s11b_mean_scores', means),
                        ('quadrant_calibration', holdouts), ('translation_scores_by_building', scored),
                        ('area_diagnostics_by_building', area), ('translation_bounds', bounds),
                        ('changed_area_support', strips)]:
        pd.DataFrame(table).to_csv(output/(name+'.csv'), index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'recomputed/diagnostics')
    rebuild(parser.parse_args().output)
