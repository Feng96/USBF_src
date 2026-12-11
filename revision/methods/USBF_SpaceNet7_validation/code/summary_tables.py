"""Aggregate fixed-pair scores into the manuscript Tables 3–5 and S6–S8.

Run from any directory with Python 3.8+.
Each mean weights buildings equally. Changes are measured in percentage points.
"""

import argparse
import csv
from math import fsum, isfinite
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SITES = ("contra_costa", "san_marcos", "benton", "clark", "fulton")
METRICS = ("iou", "bf1_1m", "bf1_2m")
FRAMES = ("native", "centered")
EDIT_TYPES = ("addition", "removal", "addition_and_removal", "courtyard_opening")
PRODUCTS = ("gba", "usbf")


def read_scores(path):
    score_columns = [f"{frame}_{product}_{metric}" for frame in FRAMES
                     for product in PRODUCTS for metric in METRICS]
    rows = []
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            status = row["modified"].strip().lower()
            edit_type = row["modification_type"]
            if status not in ("true", "false", "1", "0"):
                raise ValueError(f"Unrecognized modified value for {row['usbf_id']}: {status!r}")
            row["modified"] = status in ("true", "1")
            if edit_type not in (*EDIT_TYPES, "unchanged") or row["modified"] != (edit_type != "unchanged"):
                raise ValueError(f"Inconsistent modification_type for {row['usbf_id']}")
            for key in score_columns + ["gba_centroid_m", "usbf_centroid_m"]:
                value = float(row[key])
                if not isfinite(value) or value < 0 or (key in score_columns and value > 1):
                    raise ValueError(f"Out-of-range {key} for {row['usbf_id']}: {value}")
                row[key] = value
            rows.append(row)
    if {r["site_slug"] for r in rows} != set(SITES):
        raise ValueError("Expected the five validation sites")
    for field in ("usbf_id", "reference_id"):
        keys = {r[field] for r in rows}
        if "" in keys or len(keys) != len(rows):
            raise ValueError(f"Missing or duplicate {field}")
    return rows


def summarize(rows, frame, metric):
    gba = [r[f"{frame}_gba_{metric}"] for r in rows]
    usbf = [r[f"{frame}_usbf_{metric}"] for r in rows]
    differences = [u - g for g, u in zip(gba, usbf)]
    n = len(rows)
    gains = sum(d > 0.01 for d in differences)
    losses = sum(d < -0.01 for d in differences)
    return dict(
        metric=metric,
        gba_mean=fsum(gba) / n if n else None,
        usbf_mean=fsum(usbf) / n if n else None,
        mean_change_pp=100 * fsum(differences) / n if n else None,
        gain_count=gains,
        stable_count=n - gains - losses,
        loss_count=losses,
    )


def collect_metrics(target, group, frame, labels):
    for metric in METRICS:
        target.append(dict(**labels, coordinate_frame=frame,
                           **summarize(group, frame, metric)))


def write_tables(rows, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    site_scores, operation_scores, source_scores, distances = [], [], [], []
    for site in (*SITES, "pooled"):
        matched = rows if site == "pooled" else [r for r in rows if r["site_slug"] == site]
        edited = [r for r in matched if r["modified"]]
        for subset, group in (("matched", matched), ("edited", edited)):
            labels = dict(site_slug=site, subset=subset, building_count=len(group))
            distances.append(dict(**labels, **{
                f"{product}_mean_centroid_distance_m":
                fsum(r[f"{product}_centroid_m"] for r in group) / len(group)
                for product in PRODUCTS
            }))
            for frame in FRAMES:
                collect_metrics(site_scores, group, frame, labels)
        for edit_type in EDIT_TYPES:
            group = [r for r in edited if r["modification_type"] == edit_type]
            if group:
                labels = dict(site_slug=site, modification_type=edit_type, building_count=len(group))
                for frame in FRAMES:
                    collect_metrics(operation_scores, group, frame, labels)
        for source in sorted({r["source"] for r in matched}):
            source_pairs = [r for r in matched if r["source"] == source]
            group = [r for r in source_pairs if r["modified"]]
            labels = dict(site_slug=site, source=source, matched_count=len(source_pairs), edited_count=len(group))
            collect_metrics(source_scores, group, "native", labels)

    for filename, records in (("site_scores.csv", site_scores),
                              ("scores_by_modification_type.csv", operation_scores),
                              ("scores_by_source.csv", source_scores),
                              ("centroid_distances.csv", distances)):
        with (output_dir / filename).open("w", newline="", encoding="utf-8") as target:
            writer = csv.DictWriter(target, fieldnames=records[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=ROOT / "results/per_building_scores.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "tables")
    args = parser.parse_args()
    write_tables(read_scores(args.scores), args.output_dir)


if __name__ == "__main__":
    main()
