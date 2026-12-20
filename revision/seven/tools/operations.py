"""Recompute the four Figure 3 edit classifications and Table S11 areas.

The input geometries are the published figure outlines in each panel's
projected CRS. This check does not rerun the models or sample the rasters.
"""

import csv
import json
from pathlib import Path
from runpy import run_path

import pyarrow.parquet as pq
from pyproj import Transformer
import shapely as sh
from shapely.geometry import shape
from shapely.ops import transform


METHODS = Path(__file__).resolve().parents[2] / "methods"
SN7 = "USBF_SpaceNet7_validation"
LABELS = {
    "a–c": "addition",
    "d–f": "removal",
    "g–i": "addition_and_removal",
    "j–l": "courtyard_opening",
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def run(data, out):
    """Join Figure 3 by upstream ID and NAIP tile, then measure in EPSG:5070."""
    data, out = Path(data), Path(out)
    figures = data / SN7 / "figures"
    cases = json.loads((figures / "inputs" / "operation_cases.json").read_bytes())
    with (figures / "image_and_footprint_sources.csv").open(encoding="utf-8-sig", newline="") as f:
        sources = [r for r in csv.DictReader(f) if r["figure"] == "3"]
    lookup = {(r["id"], r["naip_item_id"]): r for r in sources}
    check(len(lookup) == len(cases) == len(sources) == 4, "Expected four distinct Figure 3 sources")
    check({r["panels"] for r in sources} == set(LABELS), "Unexpected Figure 3 panels")
    county = pq.read_table(data / "USBF_Courtyard_validation" / "la_comparison.parquet",
                           columns=["case_id", "usbf_id", "upstream_source", "upstream_id"]).to_pylist()
    county_ids = {r["usbf_id"]: r for r in county}
    classify = run_path(str(METHODS / SN7 / "code" / "scoring.py"))["classify_edits"]
    results = []
    for case in cases:
        source = lookup.pop((str(case["source_id"]), case["tile"]))
        panels = source["panels"]
        crs = source["display_crs"]
        project = Transformer.from_crs(crs, 5070, always_xy=True).transform
        gba, usbf = [transform(project, shape(case["panels"][1][k])) for k in ("GBA", "USBF")]
        check(all(g.is_valid and g.area > 0 for g in (gba, usbf)), f"Invalid outlines in {panels}")
        operation, added, removed = classify(gba, usbf)
        printed = case["header"].split("·", 1)[0].strip().lower().replace(" ", "_")
        check(operation == printed == LABELS[panels], f"Unexpected Figure 3 edit in {panels}")
        for key, geom in (("added_area_m2", added), ("removed_area_m2", removed)):
            check(abs(geom.area - float(source[key])) < 1e-5, f"Area mismatch for {panels} {key}")
        link = county_ids.get(source["usbf_id"])
        check(bool(link) == (operation == "courtyard_opening"), "Unexpected county linkage")
        if link:
            check(link["case_id"] == "LA11" and link["upstream_source"] == source["source"]
                  and str(link["upstream_id"]) == source["id"], "LA11 source mismatch")
        results.append(dict(figure=3, panels=panels, operation=operation, source=source["source"],
                            upstream_id=source["id"], usbf_id=source["usbf_id"],
                            naip_item_id=source["naip_item_id"], naip_date=source["naip_date"],
                            display_crs=crs, area_crs="EPSG:5070", added_area_m2=added.area,
                            removed_area_m2=removed.area,
                            gba_rings=int(sh.get_num_interior_rings(sh.get_parts(gba)).sum()),
                            usbf_rings=int(sh.get_num_interior_rings(sh.get_parts(usbf)).sum()),
                            county_case_id=link["case_id"] if link else None,
                            county_role="illustration_only_excluded" if link else "outside_county_sample"))
    check(not lookup, "Unused Figure 3 sources")
    results.sort(key=lambda r: r["panels"])
    out.mkdir(exist_ok=True, parents=True)
    with (out / "table_s11.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
