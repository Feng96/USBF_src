"""Reproduce Table 1 and verify the archive-only topology audit offline.

run(out) needs just the packaged summaries. Supply data to verify the
matched ID set, tiles to recount the archive labels, or before to repeat
the geometry checks and private ID intersection. No ID list is written.
"""
import argparse
from collections import Counter
import csv
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re

META = Path(__file__).resolve().parents[1] / "metadata" / "archive"
CATEGORIES = {
    "addition": "Addition only",
    "removal": "Removal only",
    "addition_and_removal": "Addition and removal",
    "courtyard_opening": "Interior opening",
}
COUNTS = (*CATEGORIES, "coordinate_only", "null_count")
KEY = re.compile(r"USBF_x[+-]\d{5}_y[+-]\d{5}\.parquet")


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def digest(path):
    value = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
            value.update(chunk)
    return value.hexdigest()


def set_digest(ids):
    check(all(isinstance(x, str) and x and "\n" not in x and "\r" not in x for x in ids),
          "Invalid identifier format")
    return sha256("".join(x + "\n" for x in sorted(ids)).encode("utf-8")).hexdigest()


def load_rows(name, expected):
    path = META / name
    # A Windows Git checkout can change the line endings of text files.
    value = sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    check(value == expected, "Changed evidence file: " + name)
    with path.open(encoding="ascii", newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = {}
    for row in rows:
        tile = row.pop("tile")
        check(KEY.fullmatch(tile) and tile not in result, "Invalid or repeated tile")
        result[tile] = {k: v if k.endswith("_sha256") else int(v) for k, v in row.items()}
        check(all(re.fullmatch("[a-f0-9]{64}", v) if k.endswith("_sha256") else v >= 0
                  for k, v in result[tile].items()), "Invalid shard evidence")
    return result


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def recount(path):
    """Read one label column and preserve the distinction between nulls and strings."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    totals = Counter()
    with pq.ParquetFile(path) as source:
        check("modification_type" in source.schema_arrow.names, "Missing modification_type")
        for batch in source.iter_batches(columns=["modification_type"], batch_size=65536):
            for item in pc.value_counts(batch.column(0)).to_pylist():
                label = item["values"]
                check(label is None or label in CATEGORIES or label == "coordinate_only",
                      "Unrecognized archive label")
                totals["null_count" if label is None else label] += item["counts"]
        check(sum(totals.values()) == source.metadata.num_rows, "Label count mismatch")
    return {k: totals[k] for k in COUNTS}


def sample_ids(data, scope):
    import pyarrow.parquet as pq

    path = data / "data" / "geometry_triples.parquet"
    if not path.is_file():
        path = data / "USBF_SpaceNet7_validation" / "data" / "geometry_triples.parquet"
    values = pq.read_table(path, columns=["usbf_id"])["usbf_id"].to_pylist()
    ids = set(values)
    check(len(values) == len(ids) == scope["matched_ids"] and
          set_digest(ids) == scope["matched_set_sha256"], "Matched sample IDs changed")
    return ids


def equal_values(a, b):
    import pyarrow as pa
    import pyarrow.compute as pc

    if not pa.types.is_floating(a.type):
        return a.equals(b)
    # Compare raw floating values so corresponding NaNs are handled consistently.
    typ = pa.int64() if pa.types.is_float64(a.type) else pa.int32()
    return (pc.is_null(a).equals(pc.is_null(b)) and
            a.combine_chunks().view(typ).equals(b.combine_chunks().view(typ)))


def projected_checks():
    from pyproj import Transformer
    from shapely.ops import transform

    project = [Transformer.from_crs(4326, epsg, always_xy=True).transform for epsg in (5070, 3857)]
    return [lambda g: g] + [lambda g, tf=tf: transform(tf, g) for tf in project]


def repair(geom, project):
    """Apply the documented geometry-only rule without replacing or splitting IDs."""
    import shapely as sh

    def polygons(x):
        if x.geom_type == "Polygon":
            yield x
        else:
            for part in getattr(x, "geoms", ()):
                yield from polygons(part)

    def area(x):
        return project[1](x).area

    parts = sorted(polygons(sh.make_valid(geom)), key=area, reverse=True)
    parts = [sh.set_precision(p, 1e-10) for p in parts if area(p) >= 1e-5]
    check(parts, "No polygonal repair result")
    fixed = parts[0] if len(parts) == 1 else sh.MultiPolygon(parts)
    check(all(not v.is_empty and v.is_valid and v.area > 0 for v in (tf(fixed) for tf in project)),
          "A reconstructed repair failed validity checks")
    return fixed


def verify_shard(tile, row, before, after):
    """Scan a baseline shard alone, or compare both byte-verified files by row group."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    import shapely as sh
    from contextlib import ExitStack

    check(digest(before / tile) == row["observed_sha256"], f"Baseline bytes differ: {tile}")
    if after:
        check(digest(after / tile) == row["local_candidate_sha256"],
              f"Candidate bytes differ: {tile}")
    project = projected_checks()
    ids, types = set(), Counter()
    with ExitStack() as stack:
        a = stack.enter_context(pq.ParquetFile(before / tile))
        check(a.metadata.num_rows == row["rows"], "Baseline row count")
        b = stack.enter_context(pq.ParquetFile(after / tile)) if after else None
        if b:
            check(a.schema_arrow.equals(b.schema_arrow, check_metadata=False)
                  and a.num_row_groups == b.num_row_groups
                  and a.metadata.num_rows == b.metadata.num_rows, "Table structure changed")
        for i in range(a.num_row_groups):
            old = a.read_row_group(i, columns=None if b else ["geometry", "usbf_id"], use_threads=False)
            original = old["geometry"]
            if b:
                new = b.read_row_group(i, use_threads=False)
                check(all(equal_values(old[k], new[k]) for k in old.column_names if k != "geometry"),
                      "An attribute, identifier or row order changed")
                check(pc.is_null(original).equals(pc.is_null(new["geometry"])), "Geometry nulls changed")
                index = pc.indices_nonzero(pc.not_equal(original, new["geometry"])).to_pylist()
            else:
                index = []
                for start in range(0, len(original), 16384):
                    geometries = sh.from_wkb(original.slice(start, 16384).to_pylist())
                    for j in (~sh.is_valid(geometries)).nonzero()[0]:
                        reason = sh.is_valid_reason(geometries[j]) or ""
                        if reason.startswith("Self-intersection"):
                            index.append(start + int(j))
            for j in index:
                geom = sh.from_wkb(original[j].as_py())
                check(sh.is_valid_reason(geom).startswith("Self-intersection"), "Unexpected repair reason")
                fixed = repair(geom, project)
                if b:
                    stored = sh.from_wkb(new["geometry"][j].as_py())
                    # GEOS versions can differ by one binary rounding unit after
                    # snapping. Compare normalized vertices within 1% of the grid.
                    check(stored.geom_type == fixed.geom_type
                          and sh.equals_exact(sh.normalize(stored), sh.normalize(fixed), 1e-12)
                          and all(tf(stored).is_valid for tf in project), "Stored repair differs")
                key = old["usbf_id"][j].as_py()
                check(key and key not in ids, "Non-unique affected ID")
                ids.add(key)
                types[fixed.geom_type] += 1
    check(len(ids) == row["geometries_changed"] and types["Polygon"] == row["polygons"]
          and types["MultiPolygon"] == row["multipolygons"], "Recomputed repairs differ")
    return ids


def run(out, data=None, *, tiles=None, before=None, after=None):
    """Write two flat CSVs. Optional paths are read only."""
    out = Path(out)
    check(after is None or before is not None, "--after requires --before")
    check(before is None or data is not None, "--before requires --data for the exact ID intersection")
    scope = json.loads((META / "scope.json").read_bytes())
    labels = load_rows("label_counts.csv", scope["label_counts_sha256"])
    repairs = load_rows("repair_counts.csv", scope["repair_counts_sha256"])
    check(len(labels) == scope["label_tiles"] == 3522 and len(repairs) == scope["repair_tiles"] == 189,
          "Incorrect archive coverage")
    check(repairs.keys() <= labels.keys(), "Unknown repair tile")
    if tiles is not None:
        observed = {p.name for p in Path(tiles).glob("*.parquet") if KEY.fullmatch(p.name)}
        check(observed == set(labels), "Expected the exact set of archive tile names")
    counts = Counter()
    for name, item in labels.items():
        check(item["rows"] == sum(item[k] for k in COUNTS), f"Category sum differs: {name}")
        if tiles is not None:
            actual = recount(Path(tiles) / name)
            check(all(actual[k] == item[k] for k in COUNTS), f"Label counts differ: {name}")
        counts.update(item)
    n = counts["rows"]
    check(n == scope["archive_rows"] == 150261726, "Unexpected national denominator")
    subtotal = sum(counts[k] for k in CATEGORIES)
    check(subtotal + counts["null_count"] + counts["coordinate_only"] == n, "Missing label class")
    table = []
    for key, label in [*CATEGORIES.items(), ("subtotal", "Subtotal")]:
        number = counts[key] if key != "subtotal" else subtotal
        table.append(dict(edit_category=label, count=number,
                          share_of_all_archive_records_pct=f"{Decimal(100)*number/n:.3f}"))
    sample = sample_ids(Path(data), scope) if data is not None else None
    totals = Counter()
    conflicts = 0
    for name, row in repairs.items():
        changed = row["geometries_changed"]
        check(changed == row["polygons"] + row["multipolygons"] == row["valid_after"]
              == row["before_self_intersections"] and changed > 0, "Inconsistent repair counts")
        check(changed + row["other_geometries_unchanged"] == row["rows"] == labels[name]["rows"]
              and row["attributes_and_order_equal"] == 1, "Repair coverage mismatch")
        check(row["observed_sha256"] != row["local_candidate_sha256"], "No geometry change")
        conflicts += int(row["historical_index_sha256"] != row["observed_sha256"])
        totals.update({k: v for k, v in row.items() if isinstance(v, int)})
    check(totals["rows"] == scope["repair_rows"] and conflicts == len(repairs),
          "Repair baseline mismatch")
    check(totals["geometries_changed"] == scope["repair_ids"] == 233 and
          scope["matched_ids"] == 30395, "Cohort count mismatch")
    overlap = scope["repair_ids"] + scope["matched_ids"] - scope["distinct_union_ids"]
    check(overlap == scope["intersection_ids"] == totals["matched_overlap"] == 0,
          "Nonzero or inconsistent matched overlap")
    if before is not None:
        affected = set()
        for tile, row in repairs.items():
            keys = verify_shard(tile, row, Path(before), Path(after) if after else None)
            check(not affected.intersection(keys), "Repeated affected ID across tiles")
            affected.update(keys)
        check(len(affected) == scope["repair_ids"] and
              set_digest(affected) == scope["repair_set_sha256"], "Repair set differs")
        check(len(affected & sample) == overlap and
              set_digest(affected | sample) == scope["union_set_sha256"], "Sample intersection differs")
    checks = dict(archive_label="2026-10-27", observed_eastern=scope["observation_date_eastern"],
                  label_tiles=len(labels), archive_records=n, four_category_subtotal=subtotal,
                  null_modification_type=counts["null_count"], coordinate_only=counts["coordinate_only"],
                  affected_tiles=len(repairs), affected_tile_rows=totals["rows"],
                  observed_shards_different_from_historical_index=conflicts,
                  self_intersections=totals["before_self_intersections"],
                  changed_geometries=totals["geometries_changed"],
                  unchanged_other_geometries=totals["other_geometries_unchanged"],
                  valid_after_local_repair=totals["valid_after"], polygons=totals["polygons"],
                  multipolygons=totals["multipolygons"],
                  attributes_ids_and_order_unchanged_tiles=totals["attributes_and_order_equal"],
                  matched_records=scope["matched_ids"], matched_overlap=overlap,
                  local_labels_recounted=tiles is not None, matched_set_rechecked=sample is not None,
                  local_repairs_and_intersection_recomputed=before is not None,
                  local_candidate_files_compared=after is not None, remote_update_verified=False)
    out.mkdir(exist_ok=True, parents=True)
    write(out / "table_1.csv", table)
    write(out / "topology_checks.csv", [checks])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True, help="Output directory")
    cli.add_argument("--data", type=Path, help="Extracted validation input root")
    cli.add_argument("--tiles", type=Path, help="All 3,522 local archive shards for label recount")
    cli.add_argument("--before", type=Path, help="Observed baseline shards for a geometry replay")
    cli.add_argument("--after", type=Path, help="Optional matching local repair candidate shards")
    run(**vars(cli.parse_args()))
