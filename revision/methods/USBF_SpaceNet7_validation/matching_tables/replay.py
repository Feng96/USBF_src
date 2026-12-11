"""Rebuild study areas, matching denominators and archive provenance in main-text Table 2 and Tables S5 and S9."""
import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SITES = ('contra_costa', 'san_marcos', 'benton', 'clark', 'fulton')


def frame_count(value):
    if pd.isna(value):
        return 0
    frames = json.loads(value)
    return len(frames) if isinstance(frames, list) else 0


def totals(rows, columns, **extra):
    return dict(site_slug='all', **extra, **{col: sum(r[col] for r in rows) for col in columns})


def rebuild(output):
    output.mkdir(parents=True, exist_ok=True)
    pairs = pd.read_parquet(ROOT/'data/geometry_triples.parquet')
    archive = pd.read_parquet(ROOT/'matching_tables/input/release_evidence.parquet')
    pairs = pairs.merge(archive, on=['site_slug', 'usbf_id'], how='outer', validate='one_to_one',
                        indicator=True)
    assert pairs._merge.eq('both').all()
    pairs['has_frame_pointer'] = pairs.november_input_frame_ids.map(frame_count).gt(0)
    areas, flows, provenance = [], [], []
    for site in SITES:
        folder = ROOT/'candidates'/site
        g = pd.read_csv(folder/'gba_ledger.csv', dtype={'upstream_id': str})
        refs = pd.read_csv(folder/'reference_ledger.csv')
        fixed = pairs.loc[pairs.site_slug.eq(site)]
        kept = g.loc[g.status.eq('fixed_pair'), ['source', 'upstream_id', 'reference_id']]
        assert set(kept.itertuples(index=False, name=None)) == set(
            fixed[kept.columns].itertuples(index=False, name=None))
        assert set(refs.loc[refs.fixed, 'reference_id']) == set(fixed.reference_id)
        assert fixed.scene.nunique() == fixed.reference_month.nunique() == 1
        areas.append(dict(site_slug=site, scene=fixed.scene.iloc[0],
                          reference_month=fixed.reference_month.iloc[0],
                          fixed_pairs=len(fixed), edited=int(fixed.modified.sum())))
        counts = g.loc[g.owned, 'status'].value_counts()
        flow = dict(site_slug=site, gba_in_area=int(g.owned.sum()), no_overlap=counts['no_overlap'],
                    ineligible_only=counts['only_ineligible_reference'],
                    ambiguous=counts['ambiguous_overlap'], fixed_pairs=len(fixed),
                    all_labels=len(refs), eligible_labels=int(refs.eligible.sum()))
        assert sum(flow[k] for k in ['no_overlap','ineligible_only','ambiguous','fixed_pairs']) == flow['gba_in_area']
        flows.append(flow)
        provenance.append(dict(site_slug=site, fixed_pairs=len(fixed),
                               october_equals_november=int(fixed.october_equals_november_wkb.sum()),
                               october_equals_gba=int(fixed.october_equals_gba_geometry.sum()),
                               november_edits=int(fixed.modified.sum()),
                               with_frame_pointer=int(fixed.has_frame_pointer.sum())))
    areas.append(totals(areas, ['fixed_pairs','edited'], scene='', reference_month=''))
    flows.append(totals(flows, list(flows[0])[1:]))
    for name, records in [('table_2_scenes', areas), ('table_s5_matching', flows),
                          ('table_s9_release_provenance', provenance)]:
        pd.DataFrame(records).to_csv(output/(name+'.csv'), index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'recomputed/matching_tables')
    rebuild(parser.parse_args().output)
