"""Rebuild and verify the revised USBF evaluation from a single versioned archive."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile
import csv
import platform

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.update(PROJ_NETWORK="OFF", PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT / "seven"
REGISTRY = json.loads((PACKAGE / "metadata/manifest.json").read_text(encoding="utf-8"))
INPUT = REGISTRY["validation"]
SN = "USBF_SpaceNet7_validation"
LA = "USBF_Courtyard_validation"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate(path):
    if path.stat().st_size != INPUT["bytes"] or digest(path) != INPUT["sha256"]:
        raise ValueError("Input checksum mismatch. Supply the validation bundle for this checkout.")
    return path


def local_input(path, work):
    """Accept either the public kit or the exact nested data archive."""
    if path.stat().st_size == INPUT["bytes"]:
        return validate(path)
    member = REGISTRY["release"]["member"]
    with ZipFile(path) as outer, tempfile.TemporaryDirectory(dir=work) as tmp:
        if outer.namelist().count(member) != 1 or outer.getinfo(member).file_size != INPUT["bytes"]:
            raise ValueError("This ZIP does not contain the revised USBF validation inputs")
        candidate = Path(tmp) / "inputs"
        with outer.open(member) as src, candidate.open("xb") as dest:
            shutil.copyfileobj(src, dest)
        validate(candidate)
        cached = work / INPUT["name"]
        if not cached.exists():
            with candidate.open("rb") as src, cached.open("xb") as dest:
                shutil.copyfileobj(src, dest)
        return validate(cached)


def obtain(asset, work, offline):
    if asset:
        return local_input(asset.resolve(), work)
    for path in (PACKAGE / INPUT["name"], work / INPUT["name"]):
        if path.is_file():
            return validate(path)
    if offline:
        raise FileNotFoundError(f'Use --asset with {INPUT["name"]} or allow the automatic download.')
    with tempfile.TemporaryDirectory(dir=work) as name:
        temporary = Path(name) / "download"
        with urlopen(REGISTRY["release"]["url"], timeout=180) as response, temporary.open("xb") as dest:
            shutil.copyfileobj(response, dest)
        return local_input(temporary, work)


def unpack(asset, directory):
    manifest = REGISTRY["files"]
    with ZipFile(asset) as source:
        names = source.namelist()
        if len(set(names)) != len(names) or set(names) != set(manifest) | {"SHA256SUMS"}:
            raise ValueError("Unexpected input file list")
        receipt = "".join(f"{h}  {n}\n" for n, h in sorted(manifest.items()))
        if source.read("SHA256SUMS").decode("utf-8") != receipt:
            raise ValueError("Input manifest mismatch")
        for name, expected in manifest.items():
            target = (directory / name).resolve()
            if not target.is_relative_to(directory) or target.suffix in {".py", ".pyc", ".exe"}:
                raise ValueError(f"Unexpected member {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open(name) as src, target.open("xb") as dest:
                shutil.copyfileobj(src, dest)
            if digest(target) != expected:
                raise ValueError(f"Checksum mismatch for {name}")
    print(f"Verified {len(manifest)} data and attribution files.", flush=True)


def expected_files():
    folder = PACKAGE / "expected"
    inventory = json.loads((PACKAGE / "metadata/verified_tables.json").read_text(encoding="utf-8"))
    if not inventory or set(inventory) != {p.name for p in folder.glob("*.csv")}:
        raise ValueError("The reference table set differs from the manifest")
    paths = []
    for name, target in sorted(inventory.items()):
        path = folder / name
        data = path.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != target:
            raise ValueError(f"Altered reference table: {name}")
        paths.append(path)
    return paths


def compare(results, county_geometry=False):
    """Key fields, categorical values and integer counts must agree exactly."""
    checks = []
    for path in expected_files():
        read = lambda p: pd.read_csv(p, float_precision="round_trip", low_memory=False,
                                     dtype={"upstream_id": str, "usbf_id": str, "reference_id": str})
        old, new = read(path), read(results / path.name)
        if not old.columns.equals(new.columns) or len(old) != len(new):
            raise ValueError(f"Unexpected shape for {path.name}")
        if path.name == "figure4_assessor.csv" and county_geometry:
            # The same IoUs will be tested after checking the two original WKB fingerprints.
            old["county_check"] = "geometry"
        for col in old:
            a, b = old[col], new[col]
            if path.name == "changed_area_support.csv" and col == "removed_outside_fraction":
                # A few addition-only sites have residual slivers from reprojection.
                # Validate the ratio against its own numerator, then compare those
                # rows in square metres at the same tolerance as the area columns.
                tiny = old["tiny_removal_total"]
                for frame in (old, new):
                    flag = (frame.removed_m2 > 0) & (frame.removed_m2 < 0.01)
                    if not flag.equals(tiny):
                        raise ValueError("Subthreshold removal sites changed")
                    ratio = frame.loc[tiny, col]
                    if not ratio.between(0, 1).all():
                        raise ValueError("Invalid residual-area fraction")
                    np.testing.assert_allclose(
                        ratio * frame.loc[tiny, "removed_m2"],
                        frame.loc[tiny, "removed_outside_reference_m2"], rtol=0, atol=1e-12)
                np.testing.assert_allclose(a[tiny] * old.removed_m2[tiny],
                                           b[tiny] * new.removed_m2[tiny], rtol=0, atol=1e-6)
                a, b = a[~tiny], b[~tiny]
            if a.dtype.kind == "f":
                atol = 1e-6 if col.endswith(("_m2", "_m")) else 1e-7 if col.endswith("_pp") else 1e-8
                np.testing.assert_allclose(a, b, rtol=0, atol=atol, equal_nan=True,
                                           err_msg=f"{path.name}: {col}")
            else:
                pd.testing.assert_series_equal(a, b, check_dtype=False, check_exact=True,
                                               obj=f"{path.name}: {col}")
        checks.append({"file": path.name, "rows": len(old)})
    return checks


def draw(stage, out, imagery):
    from seven.tools import render_maps
    figures = out / "figures"
    figures.mkdir()
    for folder, script in ((SN + "/figures", "plot_figures.py"), (LA, "plot_figure_6.py")):
        target = stage / folder / script
        shutil.copyfile(ROOT / "methods" / folder / script, target)
        args = ["--output", str(figures / "Figure_6.png")] if folder == LA else ['--results', str(out)]
        subprocess.run([sys.executable, "-B", str(target), *args], check=True)
    for path in (stage / SN / "figures").glob("Figure_*"):
        shutil.copyfile(path, figures / path.name)
    render_maps.run(points=out / "seven_site_map_points.csv", out=figures, imagery=imagery)
    required = ["S1", 3, 4, 5, 6] + ([1] if imagery else [])
    if any(not (figures / f"Figure_{n}.png").is_file() for n in required):
        raise RuntimeError("Incomplete figure export")


def national_table(out, folder):
    with (out / "table_1.csv").open(encoding="utf-8", newline="") as stream:
        data = list(csv.DictReader(stream))
    values = [(int(r["count"]), r["share_of_all_archive_records_pct"]) for r in data]
    if values != [(4048731, "2.694"), (947286, "0.630"), (170419, "0.113"),
                  (3391, "0.002"), (5169827, "3.441")]:
        raise ValueError("National archive counts or shares differ from Table 1")
    name = "Table_1.csv"
    with (folder / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["Edit category", "Count (n)", "Share of all archive records (%)"])
        writer.writerows([[r["edit_category"], f"{n:,}", pct] for r, (n, pct) in zip(data, values)])
    for filename, line in [("index.csv", ["1", name, "table_1.csv", "Stored labels across 150,261,726 records."]),
                           ("checks.csv", ["1", "5", "10", "PASS"])]:
        path = folder / filename
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.reader(stream))
        with path.open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows([rows[0], line, *rows[1:]])


def separate_history(out):
    """Keep prior five/eight-site regressions out of the current analysis tables."""
    history = out / "historical"
    for path in sorted(out.glob("*.csv")):
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            header = next(reader)
            if header[0] not in {"site_slug", "group", "scope", "cohort"}:
                continue
            if path.name in {"per_building_scores.csv", "translated_scores.csv", "seven_site_map_points.csv"}:
                continue
            records = list(reader)
        earlier = {"submitted5", "original5", "remaining8"}
        old = [r for r in records if r[0] in earlier]
        if old:
            history.mkdir(exist_ok=True)
            for target, selected in [(history / path.name, old),
                                     (path, [r for r in records if r[0] not in earlier])]:
                with target.open("w", encoding="utf-8", newline="") as stream:
                    csv.writer(stream, lineterminator="\n").writerows([header, *selected])


def reproduce(stage, out, args):
    from seven.tools import scores, controls, support, county, assessor, operations, map_points, archive, paper
    sn = stage / SN
    triples, paired = scores.replay(sn, out, args.workers)
    support.run(sn, triples, paired, out)
    controls.run(triples, paired, out)
    map_points.run(sn, triples, paired, out)
    county.run(stage, out)
    operations.run(stage, out)
    assessor.run(stage, out, references=args.assessor_references)
    archive.run(out, stage)
    checks = compare(out, args.assessor_references is not None)
    paper_dir = paper.run(out)
    national_table(out, paper_dir)
    separate_history(out)
    if args.figures:
        draw(stage, out, args.imagery_dir)
    edition = ROOT.parent / "REPRODUCTION.json"
    provenance = json.loads(edition.read_text("utf-8")) if edition.is_file() else {}
    with (paper_dir / "checks.csv").open(encoding="utf-8", newline="") as f:
        panels = list(csv.DictReader(f))
    receipt = dict(version=REGISTRY["version"], edition=REGISTRY["edition"],
                   snapshot_commit=provenance.get("commit"), validation_sha256=INPUT["sha256"],
                   python=platform.python_version(),
                   libraries={n: importlib.metadata.version(n) for n in
                              ["numpy", "pandas", "pyarrow", "pyproj", "rasterio", "scipy", "shapely"]},
                   paper_panels=len(panels), display_checks=sum(int(r["Display checks"]) for r in panels),
                   national_inventory="per-tile counts", topology="local repair summaries and matched-set digest",
                   assessor="geometry" if args.assessor_references else "area arithmetic",
                   figure_1=args.imagery_dir is not None, figure_s1=args.figures,
                   verified_tables=checks, figures_3_to_6=args.figures,
                   outputs={f.relative_to(out).as_posix(): digest(f)
                            for f in sorted(out.rglob("*")) if f.is_file()})
    (out / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(checks)} reference tables and {len(panels)} paper panels. Seven sites 18,904 / 611. All 13 scenes 30,395 / 695."
          " Los Angeles 30 assessed, Table 6 n=16.", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=Path, required=True, help="Input cache and new results directory")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--asset", type=Path, help="Path to the exact validation ZIP")
    ap.add_argument("--offline", action="store_true", help="Require local inputs")
    ap.add_argument("--verify-only", action="store_true", help="Only verify the archive and its members")
    ap.add_argument("--figures", action="store_true", help="Also render Figures S1 and 3 through 6")
    ap.add_argument("--imagery-dir", type=Path, help="Add Figure 1 using the seven mosaics and Census ZIP")
    ap.add_argument("--assessor-references", type=Path, help="Original two county WKB records for Figure 4")
    args = ap.parse_args()
    if args.imagery_dir:
        args.figures = True
    if args.verify_only and (args.figures or args.assessor_references):
        ap.error("--verify-only checks the input bundle only. Omit it to compute or draw.")
    expected_files()
    if args.workers < 1:
        ap.error("Use at least one worker")
    work = args.work_dir.resolve()
    work.mkdir(exist_ok=True, parents=True)
    dest = work / "results"
    if dest.exists() and not args.verify_only:
        ap.error("Choose a new work directory to preserve existing results")
    asset = obtain(args.asset, work, args.offline)
    with tempfile.TemporaryDirectory(dir=work) as folder:
        stage = Path(folder) / "inputs"
        unpack(asset, stage)
        if args.verify_only:
            return
        result = Path(folder) / "results"
        result.mkdir()
        reproduce(stage, result, args)
        result.rename(dest)
    print(f"Results written to {dest}")


if __name__ == "__main__":
    main()
