"""Reconstruct SpaceNet matching exclusions and supporting geometry diagnostics.

Inputs are the thirteen scene folders, matched footprint triples and their
per-building scores. Areas and translation bounds use the original positions
in EPSG:5070. Every pooled area fraction is a ratio of sums.
"""

import json
from math import fsum

import numpy as np
import pandas as pd
from pyproj import Transformer
import shapely as sh
from shapely.geometry import shape


ORIGINAL = ("contra_costa", "san_marcos", "benton", "clark", "fulton")
EXTENT = ["west", "south", "east", "north"]
KEYS = ["site_slug", "source", "upstream_id", "usbf_id", "reference_id",
        "scene", "reference_month", "reference_row", "reference_feature_id"]
AREA = ["added_area_m2", "added_inside_reference_m2", "removed_area_m2",
        "removed_outside_reference_m2"]
BOUNDS = ["usbf_above_gba_bound", "gba_above_usbf_bound", "inconclusive"]
ALBERS = Transformer.from_crs("OGC:CRS84", 5070, always_xy=True)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def polygons(path):
    features = json.loads(path.read_bytes())["features"]
    return features, np.array([shape(f["geometry"]) for f in features], dtype=object)


def ring_counts(geometries):
    parts, owners = sh.get_parts(geometries, return_index=True)
    return np.bincount(owners, weights=sh.get_num_interior_rings(parts),
                       minlength=len(geometries)).astype(int)


def matching(folder, scene, rows):
    """Count positive-area overlaps before applying eligibility or ownership."""
    slug = scene.site_slug
    stem = f"global_monthly_{scene.reference_month.replace('-', '_')}_mosaic_{scene.scene}"
    labels, refs = polygons(folder / (stem + "_Buildings.geojson"))
    _, masks = polygons(folder / (stem + "_UDM.geojson"))
    roi = sh.from_wkb((folder / "roi.wkb").read_bytes())
    np.testing.assert_allclose(roi.bounds, [getattr(scene, k) for k in EXTENT],
                               atol=1e-9, rtol=0, err_msg=slug)
    upstream = pd.read_parquet(folder / "upstream.parquet")
    gba = sh.from_wkb(upstream.gba_wkb.to_numpy())
    # The supplied scenes have only valid, nonempty candidates. Fail visibly
    # if different data would require an additional exclusion or repair rule.
    for geom in (gba, refs):
        check(np.all(sh.is_valid(geom) & (sh.area(geom) > 0)), f"{slug}: invalid candidate")
    owned = sh.covers(roi, sh.points(upstream.cx, upstream.cy))
    strict = sh.contains_properly(roi, refs)
    masked = sh.intersects(refs, sh.union_all(masks))
    eligible = strict & ~masked
    i, j = sh.STRtree(refs).query(gba, predicate="intersects")
    positive = sh.relate_pattern(gba[i], refs[j], "2********")
    i, j = i[positive], j[positive]
    nref = np.bincount(i, minlength=len(gba))
    ngba = np.bincount(j, minlength=len(refs))
    neligible = np.bincount(i[eligible[j]], minlength=len(gba))
    fixed = owned[i] & eligible[j] & (nref[i] == 1) & (ngba[j] == 1)
    i, j = i[fixed], j[fixed]
    status = np.select([~owned, nref == 0, neligible == 0],
                       ["outside_area", "no_overlap", "only_ineligible_reference"],
                       default="ambiguous_overlap")
    status[i] = "fixed_pair"
    ids = np.array([f"{scene.scene}:{scene.reference_month}:{k}" for k in range(len(refs))])
    fixed_refs = np.zeros(len(refs), dtype=bool)
    fixed_refs[j] = True

    # Both ledgers serve as cross-checks. Neither supplies the exclusion totals.
    src = pd.read_csv(folder / "gba_ledger.csv", dtype={"upstream_id": str})
    ref = pd.read_csv(folder / "reference_ledger.csv")
    for actual, expected in [
        (src.source, upstream.source), (src.upstream_id, upstream.upstream_id.astype(str)),
        (src.owned, owned), (src.overlapping_references, nref),
        (src.eligible_overlapping_references, neligible), (src.status, status),
        (src.reference_id.iloc[i], ids[j]), (ref.reference_id, ids),
        (ref.overlapping_gba, ngba), (ref.strictly_in_area, strict),
        (ref.masked, masked), (ref.eligible, eligible), (ref.fixed, fixed_refs)
    ]:
        np.testing.assert_array_equal(actual, expected, err_msg=f"{slug}: {actual.name}")
    check(set(ids[j]) == set(rows.reference_id), f"{slug}: fixed reference mismatch")
    pairs = rows.set_index("reference_id").loc[ids[j]]
    for actual, expected in [
        (pairs.source, upstream.source.iloc[i]), (pairs.upstream_id, upstream.upstream_id.iloc[i]),
        (pairs.reference_row, j),
        (pairs.reference_feature_id, [labels[k]["properties"]["Id"] for k in j])
    ]:
        np.testing.assert_array_equal(actual, expected, err_msg=f"{slug}: {actual.name}")
    for wkb, expected in [(pairs.gba_wkb, gba[i]), (pairs.reference_wkb, refs[j])]:
        check(sh.equals(sh.from_wkb(wkb.to_numpy()), expected).all(),
              f"{slug}: matched geometry differs from candidate")
    counts = dict(gba_in_area=owned.sum(), no_overlap=(status == "no_overlap").sum(),
                  ineligible_only=(status == "only_ineligible_reference").sum(),
                  ambiguous=(status == "ambiguous_overlap").sum(), fixed_pairs=len(i),
                  all_labels=len(refs), eligible_labels=eligible.sum())
    return counts, ids, labels, ring_counts(refs)


def rings(rows, ids, labels, raw, geometries):
    g, u, r = (ring_counts(a) for a in geometries)
    index = {rid: i for i, rid in enumerate(rows.reference_id)}
    np.testing.assert_array_equal(r, raw[rows.reference_row.to_numpy(dtype=int)])
    details = []
    for j in np.flatnonzero(raw):
        i = index.get(ids[j])
        details.append(dict(
            site_slug=rows.site_slug.iloc[0], reference_month=rows.reference_month.iloc[0],
            reference_id=ids[j], reference_feature_id=labels[j]["properties"]["Id"],
            reference_interior_rings=raw[j], fixed_match=i is not None,
            usbf_id=rows.usbf_id.iloc[i] if i is not None else "",
            gba_interior_rings=g[i] if i is not None else "",
            usbf_interior_rings=u[i] if i is not None else ""))
    return dict(all_label_features=len(raw), all_label_features_with_holes=(raw > 0).sum(),
                all_label_interior_rings=raw.sum(), fixed_pairs=len(rows),
                fixed_reference_with_holes=(r > 0).sum(), fixed_reference_interior_rings=r.sum(),
                fixed_reference_with_holes_and_gba_holes=((r > 0) & (g > 0)).sum(),
                fixed_reference_with_holes_and_usbf_holes=((r > 0) & (u > 0)).sum(),
                more_interior_rings_in_usbf_than_gba=(u > g).sum()), details


def changes(rows, geometries):
    """Use native IoU and the largest IoU possible from area alone."""
    edited = ~sh.equals(*geometries[:2])
    np.testing.assert_array_equal(edited, rows.modified)
    subset = rows.loc[edited]
    g, u, r = (sh.transform(a[edited], lambda xy: np.column_stack(ALBERS.transform(*xy.T)))
               for a in geometries)
    added, removed = sh.difference(u, g), sh.difference(g, u)
    parts = [added, sh.intersection(added, r), removed, sh.difference(removed, r)]
    for name, part in zip(AREA, parts):
        np.testing.assert_allclose(sh.area(part), subset[name], rtol=0, atol=1e-6)
        check((rows.loc[~edited, name] == 0).all(), "Nonzero change in an unchanged pair")
    reference_area = sh.area(r)

    def comparison(a, key):
        area = sh.area(a)
        iou = sh.area(sh.intersection(a, r)) / sh.area(sh.union(a, r))
        np.testing.assert_allclose(iou, subset[key], rtol=0, atol=1e-8)
        return iou, np.minimum(area, reference_area) / np.maximum(area, reference_area)

    gba_iou, gba_limit = comparison(g, "native_gba_iou")
    usbf_iou, usbf_limit = comparison(u, "native_usbf_iou")
    above_gba = usbf_iou - gba_limit > 0.01
    above_usbf = gba_iou - usbf_limit > 0.01
    check(not (above_gba & above_usbf).any(), "Inconsistent translation bounds")
    return dict(edited=len(subset), **{k: fsum(subset[k]) for k in AREA},
                usbf_above_gba_bound=above_gba.sum(), gba_above_usbf_bound=above_usbf.sum(),
                inconclusive=(~(above_gba | above_usbf)).sum())


def model_windows(scenes, patches):
    """Test documented patch boxes only. This cannot establish training independence."""
    for (domain, split), group in patches.groupby(["domain", "split"]):
        boxes = sh.box(*group[EXTENT].to_numpy().T)
        for _, scene in scenes.iterrows():
            extent = scene[EXTENT].to_dict()
            hits = sh.intersects(sh.box(*extent.values()), boxes)
            yield dict(site_slug=scene.site_slug, scene=scene.scene, domain=domain, split=split,
                       documented_windows=len(group), overlaps=hits.sum(),
                       ids="|".join(group.loc[hits, "patch_id"].astype(str)), **extent)


def run(data, triples, scores, out):
    """Write six CSVs from the extracted SpaceNet validation directory."""
    sites = data / "study_sites"
    scenes = pd.read_csv(sites / "scenes.csv", float_precision="round_trip")
    patches = pd.read_csv(sites / "documented_model_patch_bounds.csv", float_precision="round_trip")
    seven = scenes.loc[scenes.cohort == "seven", "site_slug"].tolist()
    remaining = scenes.loc[scenes.cohort == "remaining6", "site_slug"].tolist()
    check(scenes.site_slug.is_unique and len(scenes) == 13 and len(seven) == 7
          and len(remaining) == 6 and set(ORIGINAL) <= set(seven), "Invalid scene cohorts")
    groups = dict(seven=seven, remaining6=remaining, all13=seven + remaining,
                  original5=list(ORIGINAL))
    check(set(triples.site_slug) == set(scenes.site_slug), "Scene coverage mismatch")
    for key in ("reference_id", "usbf_id"):
        check(triples[key].is_unique and scores[key].is_unique, f"Duplicate {key}")
    fields = AREA + ["modified", "native_gba_iou", "native_usbf_iou"]
    joined = triples.merge(scores[KEYS + fields], on=KEYS, validate="one_to_one")
    check(len(joined) == len(scores) == len(triples), "Score and geometry identities differ")

    matching_rows, inventories, details, diagnostics = [], [], [], []
    for scene in scenes.itertuples(index=False):
        slug = scene.site_slug
        rows = joined.loc[joined.site_slug == slug]
        check(rows.scene.eq(scene.scene).all() and rows.reference_month.eq(scene.reference_month).all(),
              f"{slug}: wrong scene or month")
        counts, ids, labels, raw = matching(data / "candidates" / slug, scene, rows)
        geom = [sh.from_wkb(rows[k + "_wkb"].to_numpy()) for k in ("gba", "usbf", "reference")]
        inventory, cases = rings(rows, ids, labels, raw, geom)
        matching_rows.append(dict(site_slug=slug, **counts))
        inventories.append(dict(site_slug=slug, **inventory))
        details.extend(cases)
        diagnostics.append(dict(site_slug=slug, **changes(rows, geom)))

    def pool(records):
        frame = pd.DataFrame(records).set_index("site_slug")
        for scope, members in groups.items():
            frame.loc[scope] = {key: (fsum if key in AREA else sum)(frame.loc[members, key])
                                for key in frame}
        return frame.reset_index()

    s5 = pool(matching_rows)
    ring_table = pool(inventories)
    diag = pool(diagnostics)
    for frame in (s5, ring_table, diag):
        for key in frame.columns.difference(["site_slug", *AREA]):
            frame[key] = frame[key].astype(int)
    s5.insert(6, "edited", diag.edited)
    areas = diag[["site_slug", "edited", *AREA]].rename(
        columns={"added_area_m2": "added_m2", "removed_area_m2": "removed_m2"})
    areas["added_inside_fraction"] = areas.added_inside_reference_m2 / areas.added_m2
    areas["removed_outside_fraction"] = areas.removed_outside_reference_m2 / areas.removed_m2
    areas["tiny_removal_total"] = (areas.removed_m2 > 0) & (areas.removed_m2 < 0.01)
    out.mkdir(parents=True, exist_ok=True)
    for filename, table in [
        ("table_s5_matching", s5), ("reference_rings_by_site", ring_table),
        ("reference_features_with_rings", pd.DataFrame(details)),
        ("changed_area_support", areas), ("translation_bounds", diag[["site_slug", "edited", *BOUNDS]]),
        ("model_window_overlap", pd.DataFrame(model_windows(scenes, patches)))
    ]:
        table.to_csv(out / f"{filename}.csv", index=False)
