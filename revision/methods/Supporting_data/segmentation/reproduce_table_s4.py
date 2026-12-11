"""Recalculate Supplement 1 Table S4 from the per-window pixel and boundary counts."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SITES = ("austin","kitsap","chicago","philadelphia","vienna")


def main():
    with (ROOT / "window_counts.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    with (ROOT / "table_s4.csv").open("w", newline="") as target:
        writer = csv.writer(target, lineterminator="\n")
        writer.writerow(["site","windows","reference_coverage_pct","model","iou_pct","bf1_1m_pct","bf1_2m_pct"])
        for site in SITES:
            for model in ("B0", "B1"):
                group = [r for r in rows if r["site"]==site and r["model"]==model]
                def total(field):
                    return sum(int(r[field]) for r in group)
                scores = []
                for tolerance in ("1m", "2m"):
                    precision = total("predicted_hits_"+tolerance) / total("predicted_boundary_pixels")
                    recall = total("reference_hits_"+tolerance) / total("reference_boundary_pixels")
                    scores.append(200 * precision * recall / (precision + recall))
                coverage = 100*total("reference_pixels")/total("scored_pixels")
                iou = 100*total("intersection_pixels")/total("union_pixels")
                writer.writerow([site,len(group),f"{coverage:.2f}",model,
                                 f"{iou:.2f}",f"{scores[0]:.2f}",f"{scores[1]:.2f}"])


if __name__ == "__main__":
    main()
