"""Check the two Figure 4 county examples separately from SpaceNet 7.

The standard run recomputes GBA and USBF areas and checks IoU arithmetic
against supplied intersection areas. A local references.csv enables a full
geometry check against byte-identical county records. See the data README.
"""

import csv
import hashlib
import math

from pyproj import Transformer
from shapely import from_wkb
from shapely.ops import transform


EXPECTED = {
    "a-c": ("osm:580735620", "SaltLake_UT:813441",
            "997933719b08f73cf5d1aecce599b56f57ae9be8a4fc4d4428bee7cc8705f827"),
    "d-f": ("osm:584261686", "SaltLake_UT:805812",
            "3da39d10f7e55cd3b7ff677d487f328b01f3f526e0b3c2075f69d2965840f028"),
}
PROJECT = Transformer.from_crs(4326, 5070, always_xy=True).transform


def read_rows(path, key):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 2 or len({r[key] for r in rows}) != 2:
        raise ValueError(f"Expected two distinct {key} values in {path.name}")
    return {row[key]: row for row in rows}


def projected(wkb_hex):
    polygon = transform(PROJECT, from_wkb(bytes.fromhex(wkb_hex)))
    if not polygon.is_valid or polygon.is_empty or polygon.area <= 0:
        raise ValueError("Expected a valid footprint")
    return polygon


def run(data, out, references=None):
    """Write figure4_assessor.csv and optionally verify separate local county WKB.

    Keep separately obtained references outside the versioned input archive.
    A new county download must match the original WKB digests to qualify.
    """
    folder = data / "Salt_Lake_Assessor"
    cases = read_rows(folder / "cases.csv", "panels")
    if references is None and (folder / "references.csv").is_file():
        references = folder / "references.csv"
    refs = read_rows(references, "county_reference_id") if references is not None else {}
    if refs and set(refs) != {case[1] for case in EXPECTED.values()}:
        raise ValueError("Unexpected Salt Lake County reference identifiers")
    if set(cases) != set(EXPECTED):
        raise ValueError("Unexpected Figure 4 panels")
    results = []
    for panels, (source, county_id, product_id) in EXPECTED.items():
        row = cases[panels]
        if (row["upstream_id"], row["county_reference_id"], row["usbf_id"],
            row["product_date"], row["naip_item_id"], row["naip_date"]) != (
                source, county_id, product_id, "2026-11-23",
                "ut_m_4011117_ne_12_060_20211105", "2021-11-05"):
            raise ValueError(f"Case identity mismatch for {panels}")
        g, u = [projected(row[key + "_wkb_4326"]) for key in ("gba", "usbf")]
        terms = [float(row[key]) for key in ("county_area_m2", "gba_county_intersection_m2",
                                              "usbf_county_intersection_m2")]
        if refs:
            raw = refs[county_id]["reference_wkb_4326"]
            if hashlib.sha256(bytes.fromhex(raw)).hexdigest() != row["county_wkb_sha256"]:
                raise ValueError(f"County reference bytes differ for {county_id}")
            county = projected(raw)
            measured = [county.area, g.intersection(county).area, u.intersection(county).area]
            if not all(math.isclose(a, b, rel_tol=0, abs_tol=1e-5)
                       for a, b in zip(measured, terms)):
                raise ValueError(f"County areas differ for {county_id}")
            terms = measured
        area, gi, ui = terms
        if not (math.isfinite(area) and 0 < gi <= min(area, g.area)
                and 0 < ui <= min(area, u.area)):
            raise ValueError(f"Invalid area terms for {county_id}")
        before = gi / (area + g.area - gi)
        after = ui / (area + u.area - ui)
        results.append(dict(
            panels=panels, upstream_id=source, usbf_id=product_id, county_reference_id=county_id,
            product_date=row["product_date"], naip_item_id=row["naip_item_id"],
            naip_date=row["naip_date"], county_check="geometry" if refs else "area arithmetic",
            gba_area_m2=g.area, usbf_area_m2=u.area, county_area_m2=area,
            added_to_gba_m2=u.difference(g).area, removed_from_gba_m2=g.difference(u).area,
            gba_vs_county_iou=before, usbf_vs_county_iou=after, county_iou_change_pp=100*(after-before)))
    out.mkdir(parents=True, exist_ok=True)
    with (out / "figure4_assessor.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
