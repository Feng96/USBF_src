"""Rebuild the five-site matches and score every footprint in both coordinate frames."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'code'))
from matching import check_matches
from scoring import score_triple

SITES = ('contra_costa', 'san_marcos', 'benton', 'clark', 'fulton')
ID_COLUMNS = ['site_slug', 'source', 'upstream_id', 'usbf_id', 'reference_id',
              'scene', 'reference_month', 'reference_row', 'reference_feature_id']
GEOMETRIES = ['gba_wkb', 'usbf_wkb', 'reference_wkb']


def replay(workers, output):
    if workers < 1:
        raise ValueError('Worker count must be positive')
    table = pd.read_parquet(ROOT / 'data' / 'geometry_triples.parquet')
    if (set(table.site_slug) != set(SITES) or not table.usbf_id.is_unique
            or not table.reference_id.is_unique or table.duplicated(['source', 'upstream_id']).any()):
        raise ValueError('Unexpected sites or duplicate building identifiers')
    all_scores = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for site in SITES:
            data = table[table.site_slug == site].reset_index(drop=True)
            check_matches(ROOT / 'candidates' / site, data)
            rows = data[GEOMETRIES].itertuples(index=False, name=None)
            scores = pd.DataFrame(pool.map(score_triple, rows, chunksize=20))
            np.testing.assert_array_equal(data.modified, scores.modified)
            np.testing.assert_array_equal(data.modification_type, scores.modification_type)
            np.testing.assert_allclose(data[['added_area_m2', 'removed_area_m2']],
                                       scores[['added_area_m2', 'removed_area_m2']], rtol=1e-10, atol=1e-6)
            all_scores.append(pd.concat([data[ID_COLUMNS], scores], axis=1))
            print(f'{site}: matched and scored {len(scores):,} buildings ({scores.modified.sum()} edits)', flush=True)
    results = pd.concat(all_scores, ignore_index=True)
    numeric = results.select_dtypes(include='number')
    if not np.isfinite(numeric).all().all():
        raise ValueError('A numeric result is missing or infinite')
    output.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', dir=output, delete=False, encoding='utf-8', newline='') as tmp:
        results.to_csv(tmp, index=False)
    Path(tmp.name).replace(output / 'per_building_scores.csv')
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--output', type=Path, default=ROOT / 'recomputed')
    args = parser.parse_args()
    replay(args.workers, args.output)
