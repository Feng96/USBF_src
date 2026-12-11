"""Rebuild GBA–SpaceNet matches using the original, unedited candidates."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import shape


def valid_polygons(geometries):
    return (shapely.is_valid(geometries) & ~shapely.is_empty(geometries)
            & (shapely.area(geometries) > 0) & np.isin(shapely.get_type_id(geometries), [3, 6]))


def check_matches(folder, triples):
    """Recompute overlap counts, eligibility and fixed pairs, verifying original WKB and IDs."""
    upstream = pd.read_parquet(folder / 'upstream.parquet')
    source = shapely.from_wkb(upstream.gba_wkb.to_numpy())
    info = json.loads((folder / 'sources.json').read_text())
    roi = shapely.from_wkb((folder / 'roi.wkb').read_bytes())

    def features(key):
        path = folder / Path(info[key]).name
        return json.loads(path.read_bytes())['features']

    labels = features('label_url')
    reference = np.array([shape(f['geometry']) for f in labels], dtype=object)
    masks = [shape(f['geometry']) for f in features('mask_url')]
    masked = shapely.intersects(reference, shapely.union_all(masks))
    source_valid = valid_polygons(source)
    reference_valid = valid_polygons(reference)
    owned = shapely.covers(roi, shapely.points(upstream.cx, upstream.cy))
    eligible = reference_valid & shapely.contains_properly(roi, reference) & ~masked

    # Invalid candidates remain competitors in overlap counts. They cannot enter a pair.
    search_source = source.copy()
    search_reference = reference.copy()
    search_source[~source_valid] = shapely.make_valid(source[~source_valid])
    search_reference[~reference_valid] = shapely.make_valid(reference[~reference_valid])
    i, j = shapely.STRtree(search_reference).query(search_source, predicate='intersects')
    positive = shapely.relate_pattern(search_source[i], search_reference[j], '2********')
    i, j = i[positive], j[positive]
    reference_count = np.bincount(i, minlength=len(source))
    source_count = np.bincount(j, minlength=len(reference))
    keep = owned[i] & source_valid[i] & eligible[j] & (reference_count[i] == 1) & (source_count[j] == 1)
    i, j = i[keep], j[keep]
    pairs = upstream.iloc[i][['source', 'upstream_id', 'gba_wkb']].copy()
    pairs['reference_row'] = j
    pairs['reference_feature_id'] = [labels[row]['properties']['Id'] for row in j]
    pairs['reference_id'] = [f"{info['scene']}:{info['month']}:{row}" for row in j]
    pairs['reference_wkb'] = shapely.to_wkb(reference[j])
    identity = ['source', 'upstream_id', 'reference_id']
    recovered = pairs.set_index(identity, verify_integrity=True).sort_index()
    stored = triples.set_index(identity, verify_integrity=True).sort_index()
    pd.testing.assert_frame_equal(recovered, stored[recovered.columns], check_dtype=False)

    gba_ledger = pd.read_csv(folder / 'gba_ledger.csv', dtype={'upstream_id': str})
    np.testing.assert_array_equal(gba_ledger.overlapping_references, reference_count)
    expected_ids = gba_ledger.loc[gba_ledger.status.eq('fixed_pair'), 'reference_id']
    if set(expected_ids) != set(pairs.reference_id):
        raise ValueError('Recovered IDs differ from the source candidate ledger')
    ref_ledger = pd.read_csv(folder / 'reference_ledger.csv')
    np.testing.assert_array_equal(ref_ledger.overlapping_gba, source_count)
    np.testing.assert_array_equal(ref_ledger.eligible, eligible)
    return len(pairs)
