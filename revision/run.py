"""Recreate the revised footprint validation from fixed polygons, masks and reference features."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

HERE = Path(__file__).resolve().parent
ASSET_NAME = "usbf-revision-validation-inputs.zip"
RELEASE_URL = "https://github.com/Feng96/USBF_src/releases/download/v0.2.0/" + ASSET_NAME
SN7 = "USBF_SpaceNet7_validation"
COUNTY = "USBF_Courtyard_validation"
MASKS = Path("Supporting_data/segmentation")


def fetch_inputs(work):
    cached = work / ASSET_NAME
    if not cached.exists():
        print(f"Downloading {RELEASE_URL}", flush=True)
        with tempfile.NamedTemporaryFile(dir=work, delete=False) as handle:
            lookup = Path(handle.name)
            try:
                with closing(urlopen(RELEASE_URL, timeout=180)) as response:
                    shutil.copyfileobj(response, handle)
                handle.close()
                os.replace(lookup, cached)
            finally:
                lookup.unlink(missing_ok=True)
    return cached


def extract_inputs(asset, workspace):
    with ZipFile(asset) as source:
        for name in source.namelist():
            candidate = (workspace / name).resolve()
            if not candidate.is_relative_to(workspace) or name.endswith((".py", ".pyc")):
                raise ValueError(f"Unexpected asset entry {name}")
            if not source.getinfo(name).is_dir():
                candidate.parent.mkdir(parents=True, exist_ok=True)
                with source.open(name) as stream, candidate.open("xb") as output:
                    shutil.copyfileobj(stream, output)
    shutil.copytree(HERE / "methods", workspace, dirs_exist_ok=True)


def execute(script, *args):
    subprocess.run([sys.executable, str(script), *map(str, args)], check=True)


def compare_tables(expected_dir, actual_dir):
    expected = sorted(expected_dir.glob("*.csv"))
    if not expected:
        raise ValueError(f"No expected tables in {expected_dir}")
    for path in expected:
        ref = pd.read_csv(path)
        new = pd.read_csv(actual_dir / path.name)
        pd.testing.assert_frame_equal(ref, new, check_dtype=False, check_exact=False,
                                      rtol=1e-8, atol=1e-8, obj=path.name)
    return len(expected)


def reproduce(stage, results, workers, figures):
    sn, county, masks = stage / SN7, stage / COUNTY, stage / MASKS
    scored = results / "spacenet7"
    tables = scored / "tables"
    matching = scored / "matching_tables"
    diagnostics = scored / "diagnostics"
    courtyard = results / "courtyard"

    execute(sn / "replay.py", "--workers", workers, "--output", scored)
    execute(sn / "code/summary_tables.py", "--scores", scored / "per_building_scores.csv",
            "--output-dir", tables)
    execute(sn / "matching_tables/replay.py", "--output", matching)
    execute(sn / "diagnostics/replay.py", "--output", diagnostics)
    execute(county / "recalculate.py", "--output", courtyard)
    execute(county / "check_model_windows.py", county / "la_comparison.parquet",
            sn / "study_sites/documented_model_patch_bounds.csv", courtyard)
    execute(masks / "reproduce_table_s4.py")
    segment = results / "segmentation"
    segment.mkdir()
    shutil.copy2(masks / "table_s4.csv", segment)
    execute(masks / "reproduce_table_s3.py", masks / "table_s3_height_conditions.csv",
            segment / "table_s3_height_conditions.csv")
    shutil.copy2(masks / "paired_training_epochs.csv", segment)
    expected = stage / "expected"
    checks = sum(compare_tables(expected / SN7 / folder, output)
                 for folder, output in (("tables", tables), ("matching_tables", matching),
                                        ("diagnostics", diagnostics)))
    checks += compare_tables(expected / COUNTY, courtyard)
    checks += compare_tables(expected / MASKS, segment)
    county_counts = json.loads((courtyard / "summary.json").read_text())
    if (county_counts["county_tagged"], county_counts["county_material"],
        county_counts["county_supported"], county_counts["material_unique"]) != (31, 18, 17, 17):
        raise ValueError("County courtyard sample differs from the archived cohort")
    if figures:
        plates = results / "figures"
        plates.mkdir()
        execute(sn / "figures/plot_figures.py")
        for plate in sorted((sn / "figures").glob("Figure_*")):
            shutil.copy2(plate, plates)
        execute(county / "plot_figure_6.py", "--output", plates / "Figure_6.png")
    print(f"Verified {checks} aggregate tables against versioned expectations.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True,
                        help="Directory for the input cache and results")
    parser.add_argument("--asset", type=Path, help="Use a previously downloaded release input ZIP")
    parser.add_argument("--workers", type=int, default=2, help="Parallel geometry-scoring workers")
    parser.add_argument("--figures", action="store_true", help="Also draw Figures 3 through 6")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    dest = work / "results"
    if dest.exists():
        parser.error(f"{dest} already exists; choose a new work directory to preserve earlier results")
    asset = args.asset.resolve() if args.asset else fetch_inputs(work)
    with tempfile.TemporaryDirectory(dir=work) as scratch:
        workspace = Path(scratch)
        stage = workspace / "inputs"
        stage.mkdir()
        extract_inputs(asset, stage)
        results = workspace / "results"
        reproduce(stage, results, args.workers, args.figures)
        results.rename(dest)
    print(f"Results written to {dest}", flush=True)


if __name__ == "__main__":
    main()
