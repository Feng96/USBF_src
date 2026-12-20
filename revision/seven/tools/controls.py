"""Fit translation controls and resample complete SpaceNet 7 scenes offline.

Call run(triples, scores, out) with the fixed polygon triples, their revised
per-building scores and the output directory. The two input tables are not
modified. Every reported difference is USBF minus its paired GBA comparator.
"""

import itertools
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import shapely
from shapely.affinity import translate

CODE = Path(__file__).resolve().parents[2] / "methods" / "USBF_SpaceNet7_validation" / "code"
sys.path.insert(0, str(CODE))
from matching import valid_polygons
from scoring import project, score_frame


KEYS = ["site_slug", "usbf_id", "reference_id"]
METRICS = ("iou", "bf1_1m", "bf1_2m")
SCENES = {
    "ada": "Ada County, ID", "ascension": "Ascension Parish, LA",
    "benton": "Benton County, AR", "chula_vista": "Chula Vista, CA",
    "clark": "Clark County, NV", "contra_costa": "Contra Costa County, CA",
    "fulton": "Fulton County, GA", "lea": "Lea County, NM",
    "northampton": "Northampton County, PA", "salt_lake": "Salt Lake County, UT",
    "san_marcos": "San Marcos, CA", "st_lucie": "St. Lucie County, FL",
    "wake": "Wake County, NC",
}
FIVE = {"contra_costa", "san_marcos", "benton", "clark", "fulton"}
SEVEN = FIVE | {"salt_lake", "ascension"}
GROUPS = {
    "seven": SEVEN, "remaining6": set(SCENES) - SEVEN, "all13": set(SCENES),
    "submitted5": FIVE, "remaining8": set(SCENES) - FIVE,
}
CONTRASTS = {
    "all_native": ("native_usbf_iou", "native_gba_iou"),
    "all_centered": ("centered_usbf_iou", "centered_gba_iou"),
    "edited_native": ("native_usbf_iou", "native_gba_iou"),
    "edited_centered": ("centered_usbf_iou", "centered_gba_iou"),
    "edited_native_scene_translation": ("native_usbf_iou", "translated_gba_iou"),
    "edited_native_quadrant_holdout_translation": ("native_usbf_iou", "held_out_translated_gba_iou"),
}
SEED = 20261213
RESAMPLES = 100_000


def _pairs(triples, scores):
    if set(scores.site_slug) != set(SCENES):
        raise ValueError("Expected all 13 labeled scenes")
    if not pd.api.types.is_bool_dtype(scores.modified) or scores.modified.isna().any():
        raise ValueError("Use the Boolean edit flag from geometry scoring")
    for table in (triples, scores):
        if (table[KEYS].isna().any().any() or not table.usbf_id.is_unique
                or not table.reference_id.is_unique or table.duplicated(["source", "upstream_id"]).any()):
            raise ValueError("Missing or duplicate building identities")
    ids = KEYS + ["source", "upstream_id"]
    records = triples[ids + ["gba_wkb", "usbf_wkb", "reference_wkb"]].merge(
        scores, on=ids, how="outer", validate="one_to_one", indicator=True)
    if not records["_merge"].eq("both").all():
        raise ValueError("The geometry and score tables contain different building pairs")
    if (len(records), records.modified.sum()) != (30395, 695):
        raise ValueError("Expected 30,395 fixed pairs and 695 edits")
    return records.sort_values(KEYS).reset_index(drop=True)


def _fit(scene, rows):
    """Fit each offset on unchanged buildings in EPSG:5070, then score edits."""
    g, u, r = (project(rows[c].to_numpy()) for c in ("gba_wkb", "usbf_wkb", "reference_wkb"))
    modified = rows.modified.to_numpy(dtype=bool)
    if not all(valid_polygons(x).all() for x in (g, u, r)):
        raise ValueError(f"{scene} contains invalid projected polygons")
    if not np.array_equal(modified, ~shapely.equals(g, u)):
        raise ValueError(f"{scene} edit flags differ from geometric changes")
    centers = shapely.get_coordinates(shapely.centroid(g))
    residual = shapely.get_coordinates(shapely.centroid(r)) - centers
    split = np.median(centers, axis=0)
    quadrants = np.char.add(np.where(centers[:, 1] >= split[1], "N", "S"),
                            np.where(centers[:, 0] >= split[0], "E", "W"))
    fits, offsets = [], {}
    for region in ("all", "NE", "NW", "SE", "SW"):
        use = ~modified if region == "all" else (~modified & (quadrants != region))
        test = modified if region == "all" else (modified & (quadrants == region))
        if not use.any() and test.any():
            raise ValueError(f"No training buildings for {scene} {region}")
        dx, dy = np.median(residual[use], axis=0) if use.any() else (np.nan, np.nan)
        offsets[region] = (dx, dy)
        fits.append(dict(site_slug=scene, test_region=region, calibration_n=int(use.sum()),
                         edited_n=int(test.sum()), dx_m=dx, dy_m=dy,
                         split_x_m=split[0], split_y_m=split[1]))
    controls = []
    for i in np.flatnonzero(modified):
        pair = rows.iloc[i]
        region = quadrants[i]
        shifted = translate(g[i], *offsets["all"])
        held = translate(g[i], *offsets[region])
        # Keep both the delivered USBF and the original reference fixed.
        placed = score_frame(shifted, u[i], r[i])
        result = {key: pair[key] for key in KEYS}
        result["held_out_quadrant"] = region
        for frame in ("native", "centered"):
            for product in ("gba", "usbf"):
                name = f"{frame}_{product}_iou"
                result[name] = pair[name]
        result["translated_gba_iou"] = placed["gba_iou"]
        result["held_out_translated_gba_iou"] = (
            held.intersection(r[i]).area / held.union(r[i]).area)
        for metric in METRICS:
            if abs(placed["usbf_" + metric] - pair["native_usbf_" + metric]) > 1e-9:
                raise ValueError(f"Unexpected USBF score for {pair.usbf_id} at {scene}")
            if metric != "iou":
                for product in ("gba", "usbf"):
                    key = "native_" + product + "_" + metric
                    result[key] = pair[key]
                result["translated_gba_" + metric] = placed["gba_" + metric]
        controls.append(result)
    return fits, controls


def _control_means(pairs, controls, calibration):
    """Summarize edited scores. A scene without edits has undefined means."""
    offsets = calibration[calibration.test_region == "all"].set_index("site_slug")
    scopes = {name: {name} for name in sorted(SCENES)}
    scopes.update(GROUPS)
    summary = []
    for label, sites in scopes.items():
        edits = controls[controls.site_slug.isin(sites)]
        n = int(pairs.site_slug.isin(sites).sum())
        row = dict(site_slug=label, site=SCENES.get(label, label), sites=len(sites),
                   fixed_pairs=n, calibration_buildings=n - len(edits), edited=len(edits),
                   dx_m=np.nan, dy_m=np.nan)
        if label in SCENES:
            row.update(dx_m=offsets.at[label, "dx_m"], dy_m=offsets.at[label, "dy_m"])
        for metric in METRICS:
            for name in ("gba", "translated_gba", "usbf"):
                key = name + "_" + metric
                row[key] = edits[key if name == "translated_gba" else "native_" + key].mean()
            row["usbf_minus_translated_gba_" + metric + "_pp"] = 100 * (
                edits["native_usbf_" + metric] - edits["translated_gba_" + metric]).mean()
        row["held_out_translated_gba_iou"] = edits.held_out_translated_gba_iou.mean()
        row["usbf_minus_holdout_gba_iou_pp"] = 100 * (
            edits.native_usbf_iou - edits.held_out_translated_gba_iou).mean()
        summary.append(row)
    return pd.DataFrame(summary)


def _draws(k):
    """Return scene counts and the multiplicity of each distinct count vector."""
    if k > 7:
        rng = np.random.Generator(np.random.PCG64(SEED))
        return rng.multinomial(k, np.repeat(1 / k, k), size=RESAMPLES), None
    weights, copies = [], []
    for sample in itertools.combinations_with_replacement(range(k), k):
        freq = np.bincount(sample, minlength=k)
        weights.append(freq)
        copies.append(math.factorial(k) // math.prod(math.factorial(n) for n in freq))
    if sum(copies) != k ** k:
        raise ValueError("Incomplete enumeration of ordered scene draws")
    return np.asarray(weights), np.asarray(copies)


def _intervals(pairs, controls, label, sites):
    names = sorted(sites)
    k = len(names)
    weights, copies = _draws(k)
    exact = copies is not None
    draws = k ** k if exact else RESAMPLES
    for contrast, (left, right) in CONTRASTS.items():
        data = controls if contrast.startswith("edited") else pairs
        rows = data[data.site_slug.isin(sites)]
        differences = rows[left] - rows[right]
        if not np.isfinite(differences).all():
            raise ValueError(f"Missing paired scores for {label} {contrast}")
        grouped = differences.groupby(rows.site_slug)
        counts = grouped.count().reindex(names, fill_value=0).to_numpy()
        denominator = weights @ counts
        # Lea has no edits. An all-Lea draw has no defined edited mean.
        keep = denominator > 0
        if exact:
            totals = grouped.agg(math.fsum).reindex(names, fill_value=0).to_numpy()
            numerator = np.asarray([math.fsum(np.repeat(totals, vector)) for vector in weights])
            values = np.repeat(100 * numerator[keep] / denominator[keep], copies[keep])
            delta = 100 * math.fsum(totals) / len(rows)
        else:
            totals = grouped.sum().reindex(names, fill_value=0).to_numpy()
            numerator = weights @ totals
            values = 100 * numerator[keep] / denominator[keep]
            delta = 100 * differences.mean()
        low, high = np.quantile(values, [.025, .975], method="linear")
        yield dict(group=label, sites=k, comparison=contrast, n=len(rows),
                   baseline_mean=rows[right].mean(), usbf_mean=rows[left].mean(),
                   delta_pp=delta, lo_pp=low, hi_pp=high,
                   method="all_ordered_draws" if exact else "PCG64_multinomial",
                   seed="" if exact else str(SEED), draws=draws,
                   valid_draws=len(values), zero_denominator_draws=draws - len(values))


def run(triples, scores, out):
    """Write calibration, per-edit controls, grouped means and paired IoU intervals."""
    pairs = _pairs(triples, scores)
    fits, records = [], []
    for scene, rows in pairs.groupby("site_slug", sort=True):
        site_fits, site_edits = _fit(scene, rows)
        fits.extend(site_fits)
        records.extend(site_edits)
    calibration = pd.DataFrame(fits)
    controls = pd.DataFrame(records).sort_values(KEYS).reset_index(drop=True)
    if len(controls) != 695 or controls.isna().any().any():
        raise ValueError("Incomplete translation controls")
    means = _control_means(pairs, controls, calibration)
    intervals = pd.DataFrame([r for label, sites in GROUPS.items()
                              for r in _intervals(pairs, controls, label, sites)])
    output = Path(out)
    output.mkdir(exist_ok=True, parents=True)
    for name, table in (("calibration", calibration), ("translated_scores", controls),
                        ("controls_by_site_and_group", means), ("iou_intervals", intervals)):
        table.to_csv(output / f"{name}.csv", index=False, lineterminator="\n")
