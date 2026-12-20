# National labels and local topology checks

The source is the [USBF archive labelled 2026-10-27](https://data.source.coop/opengeos/us-buildings/archived/2026-10-27/), observed on 19 December 2026 (US Eastern time). All 189 baseline shards in the repair audit had the row counts in the historical index, but their SHA-256 values differed from that index. The archive label alone cannot identify the original bytes. These results describe the observed files and a local repair candidate. No remote update was verified. The national counts use no November replacement tiles.

## Evidence

- `label_counts.csv` records the observed `modification_type` frequencies for each of 3,522 shards. Table 1 uses all 150,261,726 records as the denominator. The four categories sum to 5,169,827. Another 31 records carry `coordinate_only` and 145,091,868 have null labels. Both groups remain in the denominator. A null label does not establish that a geometry was unchanged. Shares are independently rounded to three decimal places, including the subtotal.
- `repair_counts.csv` records the 189 affected shards, with file hashes for the observed baseline, the local candidate and the historical index. Of 24,042,632 rows, 233 had a changed geometry and 24,042,399 retained their original WKB. The local comparison checked all nongeometry values, IDs and row order. The 233 self-intersections yielded 106 polygons and 127 multipolygons, with one record per original ID. This check covers the repair cohort. It does not establish nationwide topology validity.
- `scope.json` gives provenance, counts, CSV checksums (CRLF normalized to LF) and whole-set SHA-256 digests. Each digest uses the sorted distinct IDs, each terminated by LF, encoded as UTF-8. The 30,395 matched SpaceNet 7 IDs from all 13 sites are used solely for an exclusion check. Their union with the 233 repair IDs had 30,628 distinct members, with zero in common. The evidence contains no individual repair IDs or individual ID hashes.

## Offline replay

Run from `revision/seven`. The default command uses the Python standard library. It checks the packaged summaries, reconciles the counts and computes the overlap from the set sizes. It writes `table_1.csv` and `topology_checks.csv`. Summaries alone cannot independently verify individual geometries or ID membership.

```sh
python tools/archive.py --out results
python tools/archive.py --out results --data INPUTS
python tools/archive.py --out results --tiles NATIONAL
python tools/archive.py --out results --data INPUTS --before BASELINE
python tools/archive.py --out results --data INPUTS --before BASELINE --after CANDIDATE
```

All inputs below are local directories. No command needs a live manifest or downloads data. The last five fields of `topology_checks.csv` distinguish the checks performed in this run and the status of remote verification.

- `INPUTS` is the extracted validation bundle containing `USBF_SpaceNet7_validation/data/geometry_triples.parquet`. Supplying it checks the matched ID digest using PyArrow. This alone does not recompute the intersection.
- `NATIONAL` must contain all 3,522 Parquet shards directly under the named directory. The program checks the filenames, reads only the label column with PyArrow and compares every shard's frequencies. This tests label consistency, not whole-file identity.
- `BASELINE` must contain the 189 affected files with the observed SHA-256 values. With this option, the script also requires `INPUTS`. It scans for self-intersections in these files, reconstructs the repairs, checks the affected and union digests, and computes the exact ID intersection in memory. No ID list is exported.
- With `CANDIDATE`, the script checks both sets of file hashes, identifies changes by comparing WKB, checks the remaining columns in row order, and reconstructs the changed geometries. This mode uses the file differences to select records. Omit `--after` to select records independently by baseline geometry validity.

Geometry replay also requires Shapely and pyproj. It applies `make_valid`, keeps polygonal parts of at least 0.00001 m² by EPSG:5070 area in descending area order, and snaps each part to a 10⁻¹⁰ degree grid. It checks positive area and validity in EPSG:4326, EPSG:5070 and EPSG:3857. File hashes must match exactly. Reconstructed and stored vertices are compared after normalization with a tolerance of 10⁻¹² degrees to allow floating-point rounding in the grid operation. The original shards and local candidate are separate from this evidence package. If the observed files are unavailable, only the corresponding summary checks can be repeated.
