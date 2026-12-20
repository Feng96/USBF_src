"""Los Angeles County and segmentation checks for the combined input archive.

The county sample is separate from SpaceNet 7. Exclude intersections with
documented development windows before scoring. Radius, candidate links and
runner-up overlaps come from the archived county comparison. Recalculate
polygon scores from WKB using the original methods. Segmentation inputs
are aggregate counts and paired checkpoint scores, not prediction rasters.
"""

import csv
from math import isclose
from pathlib import Path
from runpy import run_path
from statistics import mean, median

import pyarrow.parquet as pq
import shapely as sh
from shapely.ops import unary_union


METHODS = Path(__file__).resolve().parents[2] / "methods"
LA = "USBF_Courtyard_validation"
SEG = "Supporting_data/segmentation"
PATCHES = "USBF_SpaceNet7_validation/study_sites/documented_model_patch_bounds.csv"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def close(a, b, label, tol=1e-7):
    check(isclose(a, b, rel_tol=0, abs_tol=tol), f"Mismatch for {label}")


def screen(data):
    """Union of GBA and USBF hits against WGS 84 patch boxes, as in check_model_windows."""
    cases = pq.read_table(data / LA / "la_comparison.parquet").to_pylist()
    sources = read(data / LA / "county_naip_sources.csv")
    index = {row["case_id"]: row for row in sources}
    check(len(index) == len(sources) == len(cases) == 31, "Unexpected county inventory")
    check(set(index) == {r["case_id"] for r in cases}, "Unpaired county sources")
    check(len({r["usbf_id"] for r in cases}) == len(cases), "Duplicate county USBF ID")
    patches = read(data / PATCHES)
    check(len({r["patch_id"] for r in patches}) == len(patches) == 7227, "Patch registry")
    check({r["split"] for r in patches} == {"train", "val"}, "Patch split")
    tree = sh.STRtree([sh.box(*(float(p[k]) for k in ("west", "south", "east", "north")))
                       for p in patches])
    audit, sample = [], []
    for r in cases:
        src = index[r["case_id"]]
        check(src["usbf_id"] == r["usbf_id"], "County source ID mismatch")
        check(src["crs"] == "EPSG:26911" and float(src["pixel_size_m"]) == 0.60, "NAIP grid")
        check(src["acquisition_dates"].replace("-", "") in src["naip_item_ids"], "NAIP date")
        check(int(src["source_pixels"]) == int(src["width_px"]) * int(src["height_px"])
              and float(src["valid_fraction"]) == 1, "NAIP coverage")
        g_hits, u_hits = [
            set(tree.query(sh.from_wkb(r[k]), predicate="intersects")) for k in ("gba", "usbf")
        ]
        hits = sorted(g_hits | u_hits)
        audit.append(dict(case_id=r["case_id"], usbf_id=r["usbf_id"],
                          upstream_source=r["upstream_source"], upstream_id=r["upstream_id"],
                          naip_date=src["acquisition_dates"], naip_item_ids=src["naip_item_ids"],
                          pixel_size_m=float(src["pixel_size_m"]), model_windows=len(patches),
                          gba_window_hits=len(g_hits), usbf_window_hits=len(u_hits),
                          window_count=len(hits), patch_ids="|".join(patches[j]["patch_id"] for j in hits),
                          patch_splits="|".join(sorted({patches[j]["split"] for j in hits})),
                          included=not hits))
        if not hits:
            sample.append(r)
    exclusions = {(a["case_id"], a["patch_splits"]) for a in audit if not a["included"]}
    check(exclusions == {("LA11", "val")}, "Development-window exclusion changed")
    return audit, sample


def county_case(row, methods):
    """Use the v0.2.0 cut and opening algorithm with the archived radius and county links."""
    key = row["case_id"]
    project, rings = methods["projected"], methods["rings"]
    parts, iou = methods["components"], methods["iou"]
    g, u, county, local = [project(row[k]) for k in
                           ("gba", "usbf", "county_building", "county_local_courtyard")]
    check(all(x.is_valid and x.area > 0 for x in (g, u, county)), f"Invalid geometry at {key}")
    cut = unary_union(rings(u)).intersection(g)
    largest = max(parts(cut), key=lambda p: p.area, default=None)
    area = largest.area if largest is not None else 0.0
    radius = float(row["inscribed_radius_m"])
    material = area >= 20 and radius >= 2
    close(area, row["largest_cut_component_m2"], key + " largest cut", 1e-5)
    close(cut.area, row["cut_m2"], key + " cut area", 1e-5)
    check(material == row["material_cut"], f"Substantial cut differs at {key}")
    opening = None
    if material:
        opening = max((iou(largest, h) for h in parts(local)), default=0.0)
        close(opening, row["largest_cut_vs_best_local_county_iou"], key + " local IoU")

    def filled(x):
        return unary_union([sh.Polygon(p.exterior) for p in parts(x)])

    best = iou(filled(g), filled(county))
    close(best, row["best_shell_iou"], key + " shell IoU")
    second = row["second_shell_iou"]
    unique = row["building_match_status"] == "unique"
    valid = (best >= .50 and (second is None or (best - second >= .15 and second < .20))
             and not row["county_id_also_best_for"])
    check(valid == unique, f"Archived county match status at {key}")
    base = isolated = delivered = None
    if unique:
        base = iou(g, county)
        delivered = iou(u, county)
        close(base, row["whole_gba_iou"], key + " GBA IoU")
        close(delivered, row["whole_usbf_iou"], key + " USBF IoU")
        if material:
            isolated = iou(g.difference(cut), county)
    return dict(case_id=key, usbf_id=row["usbf_id"], upstream_source=row["upstream_source"],
                upstream_id=row["upstream_id"], largest_cut_m2=area, inscribed_radius_m=radius,
                material=material, best_local_county_id=(int(row["best_local_county_id"])
                                                       if row["best_local_county_id"] is not None else None),
                local_county_courtyard_iou=opening, local_supported=opening >= .50 if material else None,
                best_county_building_id=row["best_county_id"], best_shell_iou=best,
                archived_second_shell_iou=second, whole_building_matched=unique, gba_iou=base,
                courtyard_only_iou=isolated, usbf_iou=delivered,
                courtyard_only_change_pp=100 * (isolated - base) if isolated is not None else None,
                delivered_change_pp=100 * (delivered - base) if unique else None,
                in_table_6=unique and material)


def county_tables(data, out):
    audit, keep = screen(data)
    methods = run_path(str(METHODS / LA / "recalculate.py"))
    cases = [county_case(r, methods) for r in keep]
    local = [r for r in cases if r["material"]]
    whole = [r for r in cases if r["whole_building_matched"]]
    material_whole = [r for r in whole if r["in_table_6"]]
    supported = [r["local_county_courtyard_iou"] for r in local if r["local_supported"]]
    check(len({r["best_county_building_id"] for r in whole}) == len(whole), "County building reused")
    check(len(cases) == 30 and supported and material_whole, "County sample")
    write(out / "county_candidates.csv", audit)
    write(out / "county_cases.csv", cases)
    write(out / "county_local.csv", local)
    write(out / "county_whole.csv", whole)
    table = []
    for name, field in (("gba", "gba_iou"), ("courtyard_only", "courtyard_only_iou"), ("usbf", "usbf_iou")):
        changes = [100 * (r[field] - r["gba_iou"]) for r in material_whole]
        table.append(dict(footprint=name, n=len(changes), mean_iou=mean(r[field] for r in material_whole),
                          mean_change_pp=mean(changes), increases=sum(x > 0 for x in changes),
                          decreases=sum(x < 0 for x in changes), ties=sum(x == 0 for x in changes)))
    write(out / "table_6.csv", table)
    summary = dict(assessed=len(cases), substantial_cuts=len(local), other_cuts=len(cases)-len(local),
                   supported_local_openings=len(supported), supported_pct=100*len(supported)/len(local),
                   supported_local_mean_iou=mean(supported), supported_local_median_iou=median(supported),
                   supported_local_min_iou=min(supported), supported_local_max_iou=max(supported),
                   all_substantial_local_median_iou=median(r["local_county_courtyard_iou"] for r in local),
                   unique_buildings=len(whole), unique_gba_iou=mean(r["gba_iou"] for r in whole),
                   unique_usbf_iou=mean(r["usbf_iou"] for r in whole),
                   substantial_unique_buildings=len(material_whole),
                   substantial_unique_gba_iou=table[0]["mean_iou"],
                   substantial_unique_courtyard_only_iou=table[1]["mean_iou"],
                   substantial_unique_usbf_iou=table[2]["mean_iou"],
                   courtyard_only_change_pp=table[1]["mean_change_pp"],
                   delivered_change_pp=table[2]["mean_change_pp"],
                   courtyard_only_increases=table[1]["increases"],
                   courtyard_only_decreases=table[1]["decreases"])
    write(out / "table_s12.csv", [summary])

def checkpoints(seg, out):
    rows = read(seg / "paired_training_epochs.csv")
    by_key = {}
    for r in rows:
        dataset, epoch, metric = r["model_selection_set"], int(r["epoch"]), r["metric"]
        key = (dataset, epoch, metric)
        check(key not in by_key and epoch in (5, 49), "Paired epoch identity")
        check(dataset in {"Orange County (NAIP)", "Massachusetts"}, "Model-selection site")
        check(int(r["patches"]) == (231 if dataset.startswith("Orange") else 75), "Patch count")
        check(metric in {"iou", "boundary_f1_1m", "boundary_f1_2m"}, "Checkpoint metric")
        check(int(r["updates_per_model"]) == epoch * 866, "Checkpoint updates")
        a, b = float(r["b0_score"]), float(r["b1_score"])
        check(0 <= a <= 1 and 0 <= b <= 1, "Checkpoint scores outside [0,1]")
        close(100 * (b - a), float(r["b1_minus_b0_pp"]), "paired epoch difference", 1e-10)
        r["b1_minus_b0_pp"] = 100 * (b - a)
        by_key[key] = r
    check(len(by_key) == 12, "Incomplete paired comparisons")
    write(out / "paired_training_epochs.csv", rows)
    selected = []
    for model, epoch in (("B0", 5), ("B1", 49)):
        def value(metric):
            return by_key["Orange County (NAIP)", epoch, metric]
        field = model.lower() + "_score"
        selected.append(dict(model=model, selected_epoch=epoch, training_updates=value("iou")["updates_per_model"],
                             iou_pct=100 * float(value("iou")[field]),
                             bf1_1m_pct=100 * float(value("boundary_f1_1m")[field])))
    write(out / "table_s2.csv", selected)


def mask_scores(group):
    """Pool counts within site and model, as in v0.2.0 reproduce_table_s4.py."""
    def total(key):
        return sum(int(r[key]) for r in group)

    scores = dict(reference_coverage_pct=100 * total("reference_pixels") / total("scored_pixels"),
                  iou_pct=100 * total("intersection_pixels") / total("union_pixels"))
    for tol in ("1m", "2m"):
        precision = total("predicted_hits_"+tol) / total("predicted_boundary_pixels")
        recall = total("reference_hits_"+tol) / total("reference_boundary_pixels")
        scores["bf1_"+tol+"_pct"] = 200 * precision * recall / (precision + recall)
    return scores


def mask_checks(seg, out):
    sites = run_path(str(METHODS / SEG / "reproduce_table_s4.py"))["SITES"]
    rows = read(seg / "window_counts.csv")
    pairs = {}
    for r in rows:
        check(r["site"] in sites and r["model"] in {"B0", "B1"}, "Mask record identity")
        group = pairs.setdefault((r["site"], r["source_tile"]), {})
        check(r["model"] not in group, "Duplicate mask record")
        group[r["model"]] = r
        n = {k:int(v) for k,v in r.items() if k not in ("site", "source_tile", "model")}
        check(n["scored_pixels"] == 480**2 and min(n.values()) >= 0, "Mask pixel counts")
        check(n["intersection_pixels"] <= min(n["predicted_pixels"], n["reference_pixels"])
              and n["union_pixels"] <= n["scored_pixels"]
              and n["intersection_pixels"] + n["union_pixels"] ==
              n["predicted_pixels"] + n["reference_pixels"], "Inconsistent mask overlap")
        for side in ("reference", "predicted"):
            check(n[side+"_hits_1m"] <= n[side+"_hits_2m"] <= n[side+"_boundary_pixels"]
                  <= n["scored_pixels"], "Invalid boundary counts")
    report = []
    for (site, tile), pair in pairs.items():
        check(set(pair) == {"B0", "B1"}, "Unpaired mask window")
        fields = ("scored_pixels", "reference_pixels", "reference_boundary_pixels")
        check(all(pair["B0"][k] == pair["B1"][k] for k in fields), "Reference counts differ by model")
        report.append(dict(site=site, source_tile=tile, **{k:pair["B0"][k] for k in fields},
                           paired=True, pixel_and_boundary_checks=True))
    check(len(report) == 47, "Mask window count")
    write(out / "mask_window_checks.csv", report)
    table, deltas = [], []
    for site in (*sites, "austin_kitsap"):
        selected = ("austin", "kitsap") if site == "austin_kitsap" else (site,)
        stats = {}
        for model in ("B0", "B1"):
            group = [r for r in rows if r["site"] in selected and r["model"] == model]
            scores = stats[model] = mask_scores(group)
            if site in sites:
                table.append(dict(site=site, windows=len(group),
                                  reference_coverage_pct=f'{scores["reference_coverage_pct"]:.2f}', model=model,
                                  **{k:f"{v:.2f}" for k,v in scores.items() if k != "reference_coverage_pct"}))
        deltas.append(dict(site=site, paired_windows=len(group),
                           **{k+"_b1_minus_b0_pp":stats["B1"][k+"_pct"]-stats["B0"][k+"_pct"]
                              for k in ("iou","bf1_1m","bf1_2m")}))
    write(out / "table_s4.csv", table)
    write(out / "mask_paired_differences.csv", deltas)


def run(data, out):
    """Write flat CSV results to out from an extracted validation archive."""
    data, out = Path(data), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    county_tables(data, out)
    seg = data / SEG
    checkpoints(seg, out)
    # The original S3 implementation checks confusion totals and reported IoUs.
    height = seg / "table_s3_height_conditions.csv"
    records = read(height)
    check(len(records) == len({(r["height_condition"], r["training_configuration"])
                              for r in records}) == 14, "Height condition coverage")
    run_path(str(METHODS / SEG / "reproduce_table_s3.py"))["recalculate"](height, out / "table_s3.csv")
    mask_checks(seg, out)
