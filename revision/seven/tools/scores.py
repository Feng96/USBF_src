"""Rebuild the overlap graph, score footprints and tabulate all geographic groups."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "methods/USBF_SpaceNet7_validation/code"))
from matching import check_matches
from scoring import score_triple

FIVE = ("contra_costa", "san_marcos", "benton", "clark", "fulton")
SEVEN = FIVE + ("salt_lake", "ascension")
METRICS = ("iou", "bf1_1m", "bf1_2m")
WKB = ["gba_wkb", "usbf_wkb", "reference_wkb"]
IDS = ["site_slug", "source", "upstream_id", "usbf_id", "reference_id",
       "scene", "reference_month", "reference_row", "reference_feature_id"]


def replay(data, out, workers):
    triples = pd.read_parquet(data / "data/geometry_triples.parquet")
    scenes = pd.read_csv(data / "study_sites/scenes.csv")
    if (len(scenes) != 13 or not scenes.site_slug.is_unique
            or set(scenes.site_slug) != set(triples.site_slug)
            or set(scenes.loc[scenes.cohort == "seven", "site_slug"]) != set(SEVEN)
            or not triples.usbf_id.is_unique or not triples.reference_id.is_unique
            or triples.duplicated(["source", "upstream_id"]).any()):
        raise ValueError("Unexpected scene list or duplicate identifiers")
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for scene in scenes.itertuples(index=False):
            site = scene.site_slug
            rows = triples.loc[triples.site_slug == site].reset_index(drop=True)
            if not (rows.scene.eq(scene.scene) & rows.reference_month.eq(scene.reference_month)).all():
                raise ValueError(f"Month or scene mismatch in {site}")
            if check_matches(data / "candidates" / site, rows) != len(rows):
                raise ValueError(f"Candidate count mismatch in {site}")
            geom = rows[WKB].itertuples(index=False, name=None)
            measured = pd.DataFrame(pool.map(score_triple, geom, chunksize=32))
            results.append(pd.concat([rows[IDS], measured], axis=1))
            print(f"{site}   {len(rows):,} pairs   {measured.modified.sum():,} edits", flush=True)
    scores = pd.concat(results, ignore_index=True)
    if not np.isfinite(scores.select_dtypes("number")).all().all():
        raise ValueError("Non-finite measurement")
    if not scores[IDS].equals(triples[IDS].reset_index(drop=True)):
        triples = triples.set_index("usbf_id").loc[scores.usbf_id].reset_index()
        pd.testing.assert_frame_equal(scores[IDS], triples[IDS], check_dtype=False)
    scores.to_csv(out / "per_building_scores.csv", index=False)
    summarize(scores, out)
    return triples, scores


def statistics(frame):
    for mode, metric in product(("native", "centered"), METRICS):
        a = frame[f"{mode}_gba_{metric}"]
        b = frame[f"{mode}_usbf_{metric}"]
        d = b - a
        yield dict(coordinate_frame=mode, metric=metric, gba_mean=a.mean(), usbf_mean=b.mean(),
                   mean_change_pp=100 * d.mean(), gain_count=(d > 0.01).sum(),
                   stable_count=(d.abs() <= 0.01).sum(), loss_count=(d < -0.01).sum())


def summarize(scores, out):
    all_sites = list(scores.site_slug.unique())
    groups = {site: [site] for site in all_sites}
    groups.update(seven=SEVEN, remaining6=[s for s in all_sites if s not in SEVEN],
                  all13=all_sites, submitted5=FIVE, remaining8=[s for s in all_sites if s not in FIVE])
    totals = {"seven": (18904, 611), "remaining6": (11491, 84), "all13": (30395, 695),
              "submitted5": (16438, 539), "remaining8": (13957, 156)}
    sites, distances, means, edits, sources = [], [], [], [], []
    for name, members in groups.items():
        full = scores[scores.site_slug.isin(members)]
        changed = full[full.modified]
        if name in totals and (len(full), len(changed)) != totals[name]:
            raise ValueError(f"Population mismatch in {name}")
        sites.append(dict(site_slug=name, scene=full.scene.iloc[0] if len(members) == 1 else "",
                          reference_month=full.reference_month.iloc[0] if len(members) == 1 else "",
                          fixed_pairs=len(full), edited=len(changed)))
        for label, subset in (("matched", full), ("edited", changed)):
            keys = dict(site_slug=name, subset=label, building_count=len(subset))
            distances.append(dict(**keys, gba_mean_centroid_distance_m=subset.gba_centroid_m.mean(),
                                  usbf_mean_centroid_distance_m=subset.usbf_centroid_m.mean()))
            means.extend(dict(**keys, **line) for line in statistics(subset))
        for label, subset in changed.groupby("modification_type"):
            edits.extend(dict(site_slug=name, modification_type=label, building_count=len(subset), **line)
                         for line in statistics(subset))
        for label, subset in full.groupby("source"):
            eligible = subset[subset.modified]
            sources.extend(dict(site_slug=name, source=label, matched_count=len(subset),
                                edited_count=len(eligible), **line) for line in statistics(eligible))
    transitions = transition_table(scores, groups)
    transitions.to_csv(out / "transitions.csv", index=False)
    for table, rows in (("table_2_scenes", sites), ("site_scores", means),
                        ("centroid_distances", distances), ("scores_by_modification_type", edits),
                        ("scores_by_source", sources)):
        pd.DataFrame(rows).to_csv(out / (table + ".csv"), index=False)


def transition_table(scores, groups):
    """Count how each edit moves between gain, stable and loss after alignment."""
    def mark(values):
        return np.where(values > 0.01, "gain", np.where(values < -0.01, "loss", "stable"))

    records = []
    for name, sites in groups.items():
        edited = scores.loc[scores.site_slug.isin(sites) & scores.modified]
        for group, rows in [("all_edits", edited), *edited.groupby("modification_type"),
                            *edited.groupby("source")]:
            for metric in METRICS:
                native = mark(rows["native_usbf_" + metric] - rows["native_gba_" + metric])
                aligned = mark(rows["centered_usbf_" + metric] - rows["centered_gba_" + metric])
                rec = dict(site_slug=name, group=group, metric=metric, n=len(rows))
                for before, after in product(("gain", "stable", "loss"), repeat=2):
                    rec[before + "_to_" + after] = ((native == before) & (aligned == after)).sum()
                records.append(rec)
    return pd.DataFrame(records)
