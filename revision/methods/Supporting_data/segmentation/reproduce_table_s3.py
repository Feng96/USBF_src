"""Recalculate height-condition IoUs from the published pixel counts."""
import csv
from pathlib import Path
import sys


def recalculate(source, destination):
    with source.open(newline="") as stream, destination.open("w", newline="") as target:
        reader = csv.DictReader(stream)
        writer = csv.DictWriter(target, fieldnames=reader.fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in reader:
            tp, fp, fn, tn = (int(row[f"{name}_pixels"])
                              for name in ("true_positive", "false_positive", "false_negative", "true_negative"))
            if tp + fp + fn + tn != int(row["supervised_pixels"]):
                raise ValueError(f"Pixel total differs for {row['height_condition']}")
            estimate = f"{100 * tp / (tp + fp + fn):.4f}"
            if estimate != row["iou_pct"]:
                raise ValueError(f"Archived IoU differs for {row['height_condition']}")
            writer.writerow({**row, "iou_pct": estimate})


if __name__ == "__main__":
    recalculate(Path(sys.argv[1]), Path(sys.argv[2]))
