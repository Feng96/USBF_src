"""Read the October and November release partitions for the fixed November matches."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapely

ROOT = Path(__file__).resolve().parents[1]
SOURCE_KEY = ['source', 'upstream_id']


def release_rows(directory, shard, columns, pairs):
    table = pq.read_table(directory / shard, columns=['source', 'id', 'gba_region', *columns],
                          filters=[('gba_region', '=', 'USA')]).to_pandas()
    table = table.rename(columns={'id': 'upstream_id'})
    table['upstream_id'] = table.upstream_id.astype(str)
    selected = table.set_index(SOURCE_KEY).index.isin(pairs.set_index(SOURCE_KEY).index)
    return pairs.merge(table.loc[selected], on=SOURCE_KEY, how='left', validate='one_to_one')


def extract(pairs, october, november, output):
    pieces = []
    for shard, group in pairs.groupby('usbf_shard', sort=False):
        old = release_rows(october, shard, ['geometry'], group)
        new = release_rows(november, shard, ['geometry', 'usbf_id', 'input_frame_ids'],
                           group.rename(columns={'usbf_id': 'expected_id'}))
        assert old.geometry.notna().all() and new.geometry.notna().all()
        assert np.array_equal(new.usbf_id, new.expected_id)
        assert np.array_equal(old.usbf_id, new.usbf_id)
        assert np.array_equal(new.geometry, new.usbf_wkb)
        evidence = old[['site_slug', 'usbf_id']].copy()
        evidence['october_equals_november_wkb'] = old.geometry.to_numpy() == old.usbf_wkb.to_numpy()
        evidence['october_equals_gba_geometry'] = shapely.equals(
            shapely.from_wkb(old.geometry.to_numpy()), shapely.from_wkb(old.gba_wkb.to_numpy()))
        evidence['november_input_frame_ids'] = new.input_frame_ids.to_numpy()
        pieces.append(evidence)
    complete = pd.concat(pieces).sort_values(['site_slug', 'usbf_id']).reset_index(drop=True)
    assert complete.usbf_id.is_unique and len(complete) == len(pairs)
    output.parent.mkdir(parents=True, exist_ok=True)
    complete.to_parquet(output, index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('october', type=Path, help='Directory with the October 27 national release shards')
    parser.add_argument('november', type=Path, help='Directory with the November 23 national release shards')
    parser.add_argument('--output', type=Path, default=ROOT/'recomputed/release_evidence.parquet')
    args = parser.parse_args()
    extract(pd.read_parquet(ROOT/'data/geometry_triples.parquet'), args.october, args.november, args.output)
