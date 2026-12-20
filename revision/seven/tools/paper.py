"""Build and check formatted validation tables from one completed run.

run(out) reads machine-readable CSV files from out, then writes display
tables, an index and per-panel checks under out/paper. No geometry inputs,
Word files or network access are required at this stage.
"""

import csv
from decimal import Decimal
from pathlib import Path


METADATA = Path(__file__).resolve().parents[1] / "metadata" / "paper"
REFERENCE = METADATA / "display.csv"
SEVEN = ("contra_costa", "san_marcos", "benton", "clark", "fulton", "salt_lake", "ascension")
REST = ("chula_vista", "ada", "northampton", "lea", "st_lucie", "wake")
GROUPS = {"seven": "Seven sites", "remaining6": "Other six", "all13": "All 13"}
MAIN = SEVEN + ("seven",)
ALL = SEVEN + REST + tuple(GROUPS)
FIELDS = ("iou", "bf1_1m", "bf1_2m")
METRICS = ("IoU", "Boundary F1, 1 m", "Boundary F1, 2 m")
TYPES = {"addition": "Addition", "removal": "Removal", "addition_and_removal": "Addition and removal"}
DASH = "—"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def keyed(out, name, *fields):
    result = {}
    for row in read(out / (name + ".csv")):
        values = tuple(row[key] for key in fields)
        key = values[0] if len(values) == 1 else values
        if key in result:
            raise ValueError(f"Duplicate key in {name}: {key}")
        result[key] = row
    return result


def count(value):
    return f"{int(value):,}"


def score(value, digits=4):
    return f"{Decimal(value):.{digits}f}"


def delta(value, digits=2, *, sign_zero=False):
    if value == "":
        return DASH
    number = Decimal(value)
    if not number and not sign_zero:
        return score("0", digits)
    return f"{number:+.{digits}f}".replace("-", "−")


def pair(row):
    if not row["gba_mean"]:
        return DASH
    return score(row["gba_mean"]) + " → " + score(row["usbf_mean"])


def outcomes(row):
    return " / ".join(row[x + "_count"] for x in ("gain", "stable", "loss"))


def bounds(row, digits):
    return "[" + delta(row["lo_pp"], digits) + ", " + delta(row["hi_pp"], digits) + "]"


def spacenet(out, add):
    scenes = keyed(out, "table_2_scenes", "site_slug")
    scores = keyed(out, "site_scores", "site_slug", "subset", "coordinate_frame", "metric")
    distance = keyed(out, "centroid_distances", "site_slug", "subset")
    types = keyed(out, "scores_by_modification_type", "site_slug", "modification_type",
                  "coordinate_frame", "metric")
    sources = keyed(out, "scores_by_source", "site_slug", "source", "coordinate_frame", "metric")
    controls = keyed(out, "controls_by_site_and_group", "site_slug")
    matching = keyed(out, "table_s5_matching", "site_slug")
    intervals = keyed(out, "iou_intervals", "group", "comparison")
    label = {s: controls[s]["site"] for s in SEVEN + REST}
    label.update(GROUPS)
    short = {s: place.replace(" County,", ",").replace(" Parish,", ",") for s, place in label.items()}
    main = dict(short, seven="All seven sites")

    def scene_row(s, primary):
        r = scenes[s]
        month = r["reference_month"]
        if primary:
            month = {"2020-01": "Jan 2020", "2019-12": "Dec 2019", "": ""}[month]
        return [(main if primary else label)[s], r["scene"], month,
                count(r["fixed_pairs"]), count(r["edited"])]

    def three(s, subset, frame):
        return [scores[s, subset, frame, metric] for metric in FIELDS]

    def summary(s, subset, frame):
        r = three(s, subset, frame)
        return [main[s], count(r[0]["building_count"]), *(pair(x) for x in r)]

    def dist(s, subset):
        r = distance[s, subset]
        return " → ".join(score(r[x + "_mean_centroid_distance_m"], 2) for x in ("gba", "usbf"))

    for scope, members in (("seven", SEVEN), ("remaining6", REST), ("all13", SEVEN + REST)):
        for field in ("fixed_pairs", "edited"):
            if sum(int(scenes[s][field]) for s in members) != int(scenes[scope][field]):
                raise ValueError(f"Inconsistent {field} for {scope}")

    for s in ALL:
        for pop, key in (("matched", "fixed_pairs"), ("edited", "edited")):
            for frame in ("native", "centered"):
                for r in three(s, pop, frame):
                    n = int(scenes[s][key])
                    if int(r["building_count"]) != n or sum(int(r[x + "_count"]) for x in
                                                            ("gain", "stable", "loss")) != n:
                        raise ValueError(f"Inconsistent denominator for {s}, {pop}, {frame}")
                    if any(bool(r[k]) != bool(n) for k in ("gba_mean", "usbf_mean", "mean_change_pp")):
                        raise ValueError(f"Invalid score availability for {s}, {pop}, {frame}")

    header = ["Site", "Scene ID", "Month", "Matched", "Edited"]
    add("2", header, [scene_row(s, True) for s in MAIN], "table_2_scenes", "Fixed pairs and edited subset")
    for panel, subset in (("3A", "matched"), ("3B", "edited")):
        add(panel, ["Site", "Buildings", *METRICS], [summary(s, subset, "native") for s in MAIN],
            "site_scores", f"Mapped positions, {subset} buildings, GBA → USBF")

    a, b, results = [], [], []
    for s in MAIN:
        n = count(scenes[s]["edited"])
        before, after = [scores[s, "edited", f, "iou"] for f in ("native", "centered")]
        change = " / ".join(delta(r["mean_change_pp"]) for r in (before, after))
        a.append([main[s], n, dist(s, "edited"), pair(after), change])
        row = [main[s]]
        total = 0
        # Table 4B uses a different order from Supplementary Table S6.
        for operation in ("addition", "addition_and_removal", "removal"):
            if (s, operation, "native", "iou") not in types:
                row.append(DASH)
                continue
            r, q = [types[s, operation, f, "iou"] for f in ("native", "centered")]
            size = r["building_count"]
            if size != q["building_count"]:
                raise ValueError(f"Edit groups differ across frames at {s}")
            total += int(size)
            row.append(f"{delta(r['mean_change_pp'])} / {delta(q['mean_change_pp'])} ({size})")
        if count(total) != n:
            raise ValueError(f"Edit counts differ at {s}")
        b.append([*row, n])
        results.append([main[s], n, *(outcomes(r) for r in three(s, "edited", "native"))])
    add("4A", ["Site", "Edited", "Centroid distance (m)", "Aligned IoU", "ΔIoU before / after (pp)"],
        a, "centroid_distances site_scores", "Edited buildings, GBA → USBF")
    add("4B", ["Site", "Addition only", "Addition and removal", "Removal only", "Total edited"],
        b, "scores_by_modification_type table_2_scenes", "ΔIoU before / after alignment in pp (n)")
    add("5", ["Site", "Edited", *METRICS], results, "site_scores",
        "Gain / stable / loss at mapped positions, stable includes ±1 pp")

    keys = ("gba_in_area", "no_overlap", "ineligible_only", "ambiguous", "fixed_pairs",
            "all_labels", "eligible_labels")
    add("S5", ["Site", "GBA", "No overlap", "Ineligible only", "Ambiguous", "Pairs",
               "All labels", "Eligible labels"],
        [[label[s], *(count(matching[s][key]) for key in keys)] for s in MAIN],
        "table_s5_matching", "GBA candidates, exclusions and reference labels")

    outcome_headers = ["IoU gain / stable / loss", "ΔIoU", "ΔF1 at 1 m", "ΔF1 at 2 m"]
    for panel, frame in (("S6A", "native"), ("S6B", "centered")):
        rows = []
        for s in MAIN:
            for op, title in TYPES.items():
                if (s, op, frame, "iou") in types:
                    values = [types[s, op, frame, m] for m in FIELDS]
                    r = values[0]
                    rows.append([label[s], title, count(r["building_count"]), outcomes(r),
                                 *(delta(v["mean_change_pp"], sign_zero=True) for v in values)])
        add(panel, ["Site", "Edit", "n", *outcome_headers], rows, "scores_by_modification_type",
            f"Edited buildings, {frame}, changes in pp")
    rows = []
    for s in MAIN:
        for source, title in (("ms", "Microsoft"), ("osm", "OSM")):
            vals = [sources[s, source, "native", m] for m in FIELDS]
            r = vals[0]
            row = [label[s], title, count(r["matched_count"]), count(r["edited_count"])]
            if int(r["edited_count"]):
                row.extend([outcomes(r), *(delta(v["mean_change_pp"]) for v in vals)])
            else:
                row.extend([DASH] * 4)
            rows.append(row)
    add("S7", ["Site", "Source", "Matched", "Edited", *outcome_headers], rows, "scores_by_source",
        "Counts by source, mapped changes for edited buildings in pp")

    a, b = [], []
    for s in MAIN:
        for sub, suffix in (("matched", "all matches"), ("edited", "edited")):
            io, f1, f2 = three(s, sub, "centered")
            n = count(io["building_count"])
            a.append([label[s], sub.title(), n, dist(s, sub), pair(io)])
            b.append([f"{label[s]} ({suffix})", n, pair(f1), pair(f2),
                      " / ".join(delta(r["mean_change_pp"]) for r in (f1, f2))])
    add("S8A", ["Site", "Subset", "n", "Centroid distance (m)", "Aligned IoU"], a,
        "centroid_distances site_scores", "Mapped distances and aligned IoU, GBA → USBF")
    add("S8B", ["Site and subset", "n", "F1 at 1 m", "F1 at 2 m", "ΔF1 at 1 / 2 m (pp)"],
        b, "site_scores", "Centroid-aligned boundary F1, GBA → USBF")

    a, b = [], []
    for s in MAIN:
        r = controls[s]
        a.append([label[s], count(r["calibration_buildings"]), count(r["edited"]),
                  delta(r["dx_m"], 3), delta(r["dy_m"], 3)])
        b.append([label[s], *(" / ".join(score(r[v + "_" + metric]) for v in
                                         ("gba", "translated_gba", "usbf")) for metric in FIELDS)])
    add("S10A", ["Site", "Calibration", "Edited", "Δx (m)", "Δy (m)"], a,
        "controls_by_site_and_group", "Offsets estimated on unchanged buildings")
    add("S10B", ["Site", *METRICS], b, "controls_by_site_and_group",
        "Edited buildings, GBA / translated GBA / USBF")

    add("S13", header, [scene_row(s, False) for s in ALL], "table_2_scenes",
        "Seven sites, remaining six and all 13")
    for table, subset, digits in (("S14", "matched", 3), ("S15", "edited", 2)):
        for suffix, frame in (("A", "native"), ("B", "centered")):
            rows = []
            for s in ALL:
                vals = three(s, subset, frame)
                row = [short[s], count(vals[0]["building_count"])]
                for r in vals:
                    row.extend([pair(r), delta(r["mean_change_pp"], digits)])
                rows.append(row)
            add(table + suffix, ["Site", "n", "IoU", "ΔIoU", "F1 at 1 m", "ΔF1 at 1 m",
                                 "F1 at 2 m", "ΔF1 at 2 m"], rows, "site_scores",
                f"{subset.capitalize()} buildings, {frame}, GBA → USBF, changes in pp")

    a, b = [], []
    for s, group in GROUPS.items():
        # Preserve the zero-edit scene in matched draws. The all-Lea draw
        # has no edited denominator in the six-scene enumeration.
        for (scope, comparison), r in intervals.items():
            if scope != s:
                continue
            edited = comparison.startswith("edited_")
            expected_n = scenes[s]["edited" if edited else "fixed_pairs"]
            draws = {"seven": 7**7, "remaining6": 6**6, "all13": 100_000}[s]
            skipped = int(s == "remaining6" and edited)
            if (r["n"] != expected_n or int(r["draws"]) != draws
                    or int(r["valid_draws"]) != draws - skipped
                    or int(r["zero_denominator_draws"]) != skipped):
                raise ValueError(f"Inconsistent scene resampling counts for {s} {comparison}")
        for subset, title, digits in (("all", "Matched", 3), ("edited", "Edited", 2)):
            r, q = [intervals[s, subset + "_" + f] for f in ("native", "centered")]
            a.append([group, title, count(r["n"]), delta(r["delta_pp"], digits), bounds(r, digits),
                      delta(q["delta_pp"], digits), bounds(q, digits)])
        for method, title in (("scene", "Site"), ("quadrant_holdout", "Holdout")):
            r = intervals[s, "edited_native_" + method + "_translation"]
            b.append([group, title, count(r["n"]), score(r["baseline_mean"]), score(r["usbf_mean"]),
                      delta(r["delta_pp"]), bounds(r, 2)])
    add("S16A", ["Sites", "Subset", "n", "Mapped Δ", "Mapped interval", "Aligned Δ", "Aligned interval"],
        a, "iou_intervals", "USBF minus GBA and 95% scene-resampling intervals in pp")
    add("S16B", ["Sites", "Translation", "n", "GBA", "USBF", "Δ (pp)", "95% interval (pp)"],
        b, "iou_intervals", "Mapped USBF minus translated GBA, edited buildings only")


def courtyards(out, add):
    candidates = keyed(out, "county_candidates", "case_id")
    cases = keyed(out, "county_cases", "case_id")
    local = keyed(out, "county_local", "case_id")
    whole = keyed(out, "county_whole", "case_id")
    ids = set(cases)
    supported = {k for k, r in cases.items() if r["local_supported"] == "True"}
    table6 = {k for k, r in cases.items() if r["in_table_6"] == "True"}
    if (set(candidates) - ids != {"LA11"} or len(candidates) != 31 or len(ids) != 30
            or ids != {k for k, r in candidates.items() if r["included"] == "True"}
            or ids != {k for k, r in candidates.items() if int(r["window_count"]) == 0}
            or set(local) != {k for k, r in cases.items() if r["material"] == "True"}
            or set(whole) != {k for k, r in cases.items() if r["whole_building_matched"] == "True"}
            or len(local) != 17 or len(whole) != 25 or table6 != set(local) & set(whole)
            or len(table6 & supported) != 15 or supported - table6 != {"LA06"}
            or table6 - supported != {"LA07"}):
        raise ValueError("Los Angeles exclusion or sample membership mismatch")
    for records in (cases, local, whole):
        if any(r["usbf_id"] != candidates[k]["usbf_id"] for k, r in records.items()):
            raise ValueError("County case and building IDs disagree")
    fields = keyed(out, "table_6", "footprint")
    rows = []
    for key, title in (("gba", "GBA"), ("courtyard_only", "GBA + courtyard cut"), ("usbf", "USBF")):
        item = fields[key]
        if int(item["n"]) != len(table6):
            raise ValueError("Table 6 does not use the substantial whole-building subset")
        rows.append([title, score(item["mean_iou"]), DASH if key == "gba" else delta(item["mean_change_pp"])])
    add("6", ["Footprint", "Mean IoU", "Change from GBA (pp)"], rows, "table_6 county_cases",
        "Los Angeles County, 16 substantial cuts with unique building matches")

    r, = read(out / "table_s12.csv")
    summary = [
        ("Assessed", "assessed"), ("Substantial cuts", "substantial_cuts"),
        ("Other cuts", "other_cuts"), ("Supported openings", "supported_local_openings"),
        ("Opening IoU, mean", "supported_local_mean_iou"),
        ("Opening IoU, median", "supported_local_median_iou"),
        ("Opening IoU, minimum", "supported_local_min_iou"),
        ("Opening IoU, maximum", "supported_local_max_iou"),
        ("Unique buildings", "unique_buildings"), ("Unique, GBA IoU", "unique_gba_iou"),
        ("Unique, USBF IoU", "unique_usbf_iou"),
        ("Substantial and unique", "substantial_unique_buildings"),
        ("Substantial and unique, GBA IoU", "substantial_unique_gba_iou"),
        ("Substantial and unique, courtyard cut IoU", "substantial_unique_courtyard_only_iou"),
        ("Substantial and unique, USBF IoU", "substantial_unique_usbf_iou"),
        ("Courtyard cut change (pp)", "courtyard_only_change_pp"),
        ("USBF change (pp)", "delivered_change_pp"),
        ("Courtyard cut increases", "courtyard_only_increases"),
        ("Courtyard cut decreases", "courtyard_only_decreases"),
    ]
    rows = []
    for title, key in summary:
        if key.endswith("_pp"):
            value = delta(r[key])
        elif key.endswith("_iou"):
            value = score(r[key], 3 if key.startswith("supported_local") else 4)
        else:
            value = count(r[key])
        rows.append([title, value])
    add("S12", ["Measure", "Value"], rows,
        "table_s12 county_candidates county_cases county_local county_whole",
        "30 assessed after LA11 exclusion. The two samples of 16 share 15 buildings.")


def ancillary(out, add):
    checkpoints = keyed(out, "table_s2", "model")
    rows = [[k, r["selected_epoch"], count(r["training_updates"]), score(r["iou_pct"]),
             score(r["bf1_1m_pct"])] for k, r in sorted(checkpoints.items())]
    add("S2", ["Model", "Epoch", "Updates", "IoU (%)", "F1 at 1 m (%)"], rows,
        "table_s2", "Model selection")
    conditions = keyed(out, "table_s3", "height_condition", "training_configuration")
    heights = ("Unperturbed", "All height missing", "Block missing", "Height bias",
               "Block height increase", "Spatial averaging", "Spatial displacement")
    configs = sorted({key[1] for key in conditions})
    if len(configs) != 2 or configs[0] != "Baseline training":
        raise ValueError("Unexpected height experiment configurations")
    rows = [[h, *(score(conditions[h, c]["iou_pct"]) for c in configs)] for h in heights]
    add("S3", ["Height input", "Baseline IoU (%)", "Perturbation training IoU (%)"],
        rows, "table_s3", "Segmentation under changes to the height input")
    masks = keyed(out, "table_s4", "site", "model")
    rows = []
    for site, place in (("austin", "Austin, TX"), ("kitsap", "Kitsap County, WA"),
                        ("chicago", "Chicago area, IL"), ("philadelphia", "Philadelphia, PA"),
                        ("vienna", "Vienna, Austria")):
        for model in ("B0", "B1"):
            r = masks[site, model]
            info = [place, r["windows"], score(r["reference_coverage_pct"], 2)]
            rows.append([*(info if model == "B0" else ["", "", ""]), model,
                         *(score(r[m + "_pct"], 2) for m in FIELDS)])
    add("S4", ["Site", "Windows", "Coverage (%)", "Model", "IoU (%)", "F1 at 1 m (%)", "F1 at 2 m (%)"],
        rows, "table_s4", "External segmentation tests. Each B1 row uses the preceding B0 sample.")
    examples = keyed(out, "table_s11", "panels")
    locations = keyed(METADATA, "s11_locations", "panels")
    if examples.keys() != locations.keys():
        raise ValueError("Missing or unexpected Table S11 example")
    rows = []
    for key, r in sorted(examples.items()):
        areas = [r[side + "_area_m2"] for side in ("added", "removed")]
        display = " / ".join("<0.01" if Decimal(x) < Decimal("0.01") else score(x, 2) for x in areas)
        coordinates = [score(r.get(field, locations[key][field]), 5)
                       for field in ("latitude", "longitude")]
        if coordinates != [locations[key]["latitude"], locations[key]["longitude"]]:
            raise ValueError(f"Table S11 coordinates differ for {key}")
        rows.append([key, r["operation"].replace("_", " ").capitalize(),
                     {"ms": "Microsoft", "osm": "OpenStreetMap"}[r["source"]], r["upstream_id"],
                     r["naip_item_id"], r["naip_date"], display, *coordinates])
    add("S11", ["Panels", "Operation", "Source", "Upstream ID", "NAIP item", "Date",
                "Added / removed (m²)", "Latitude", "Longitude"],
        rows, "table_s11", "Figure 3. Signed WGS 84 degrees from metadata/paper/s11_locations.csv.")


def save(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


ORDER = ("2", "3A", "3B", "4A", "4B", "5", "6", "S2", "S3", "S4", "S5", "S6A", "S6B", "S7",
         "S8A", "S8B", "S10A", "S10B", "S11", "S12", "S13", "S14A", "S14B", "S15A", "S15B",
         "S16A", "S16B")


def run(out):
    """Check the displayed numbers before writing any tables. Return the paper directory."""
    out = Path(out)
    tables = {}

    def add(panel, header, rows, sources, note):
        if panel in tables or not rows or any(len(r) != len(header) for r in rows):
            raise ValueError(f"Invalid table shape or duplicate panel {panel}")
        tables[panel] = (header, rows, ", ".join(n + ".csv" for n in sources.split()), note)

    spacenet(out, add)
    courtyards(out, add)
    ancillary(out, add)
    if set(tables) != set(ORDER):
        raise ValueError("Incomplete paper table set")
    # The independent reference contains displayed numeric cells only. It never
    # supplies the numbers written to the result tables.
    expected = {p: {} for p in ORDER}
    for r in read(REFERENCE):
        panel = r["panel"]
        pos = (int(r["row"]), int(r["column"]))
        if pos in expected[panel] or min(pos) < 1:
            raise ValueError(f"Invalid display check at {panel} {pos}")
        expected[panel][pos] = r["display"]

    index, checks = [], []
    for panel in ORDER:
        header, rows, sources, note = tables[panel]
        refs = expected[panel]
        if {r for r, c in refs} != set(range(1, len(rows) + 1)):
            raise ValueError(f"Incomplete numeric checks for Table {panel}")
        for (i, j), target in refs.items():
            actual = rows[i - 1][j - 1]
            if actual != target:
                raise ValueError(f"Table {panel}, data row {i}, column {j}: expected {target}, got {actual}")
        index.append([panel, f"Table_{panel}.csv", sources, note])
        checks.append([panel, len(rows), len(refs), "PASS"])
    paper = out / "paper"
    paper.mkdir(exist_ok=True)
    for panel in ORDER:
        header, rows, _, _ = tables[panel]
        save(paper / f"Table_{panel}.csv", header, rows)
    save(paper / "index.csv", ["Table", "File", "Input tables", "Reading guide"], index)
    save(paper / "checks.csv", ["Table", "Data rows", "Display checks", "Result"], checks)
    return paper
