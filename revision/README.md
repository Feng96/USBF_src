# Revised USBF validation

Use **[USBF_Revised_Validation.zip](https://github.com/Feng96/USBF_src/releases/download/v0.2.0/USBF_Revised_Validation.zip)** for the revised paper. The kit includes a frozen copy of the code, verification tables and matching data. Its `REPRODUCTION.json` identifies the source commit and the validation input SHA-256. The underlying USBF software is v0.2.0. The original Git tag and its automatic source downloads retain the earlier five-site evaluation. The older `usbf-revision-validation-inputs.zip` belongs to that tagged code.

## Run the submitted analyses

Unzip the kit and work from the extracted `USBF_Revised_Validation` directory. Use Python 3.11 and a new output directory. No training, compute cluster or cloud account is required. The first installation needs the Python packages. Later validation runs can be fully offline.

```sh
python3.11 -m venv .venv-validation
source .venv-validation/bin/activate
python -m pip install -r revision/requirements.txt
python revision/run.py --offline --work-dir outputs/revised --workers 4
```

On Windows use `py -3.11 -m venv .venv-validation` and `.\.venv-validation\Scripts\Activate.ps1` in PowerShell before the last two commands. The output is `outputs/revised/results/`. Existing results are never overwritten. To check only input integrity add `--verify-only`. From a fresh checkout of main, omit `--offline` for the first run to retrieve the public kit automatically, or supply `--asset /path/to/USBF_Revised_Validation.zip`. The downloader reads only the expected data member of the kit and verifies its pinned hash. If your copy of the code and data differ, use the copy of the code bundled with the kit.

## Read the results

Start with `results/paper/index.csv` for the mapping from the paper to the computed tables. The folder contains 28 data tables or panels and a display check report. The independent reference cells in [metadata/paper](seven/metadata/paper) validate numerical values after rounding. The workflow also checks the unrounded numerical outputs against all 29 reference CSVs and checks the archive totals separately. See `verification.json` for file hashes and the verification mode. All percentages and percentage-point differences use unrounded quantities. Counts and identifiers must agree exactly.

| Paper | Inputs and computation | Results under results/ |
|---|---|---|
| Table 1 and §3.4.1 | Archived label counts for 3,522 tiles, repair evidence for 189 affected tiles, matched-set check | `table_1.csv`, `topology_checks.csv` |
| Tables 2–5, S5–S8 | Rebuild GBA–SpaceNet 7 pairs from overlap candidates, score both products against the same polygons and classify edits by geometry | `per_building_scores.csv`, `site_scores.csv`, `centroid_distances.csv`, `scores_by_modification_type.csv`, `scores_by_source.csv`, `transitions.csv`, `table_s5_matching.csv` |
| Tables S10, S13–S16 | Refit translations, score the edited buildings and resample whole scenes within each group | `calibration.csv`, `translated_scores.csv`, `controls_by_site_and_group.csv`, `iou_intervals.csv` |
| Table 6 and S12 | Exclude LA11, then recalculate local and whole-building IoUs from the archived candidate geometries | `county_candidates.csv`, `county_cases.csv`, `county_local.csv`, `county_whole.csv`, `table_6.csv`, `table_s12.csv` |
| S1, Tables S1–S4 | [Editing rules](../configs/manuscript_refinement.json), paired checkpoints and model-selection records, confusion counts and 47 external test windows | `table_s2.csv`, `table_s3.csv`, `table_s4.csv`, `mask_window_checks.csv` |
| Tables S9, S9A and S11 | [Data sources](DATA_LICENSES.md), [source inventory](../docs/external_assets.csv) and four geometry examples | `table_s11.csv` and source records in the kit |

Tables S1, S9 and S9A describe rules or data provenance. The kit does not derive acquisition dates from imagery. The segmentation tables use archived scores and counts. For actual CPU inference and local footprint generation, run the [frozen-model example](../README.md#generate-footprints-on-a-cpu) in its own environment. The 5 external segmentation test sites are independent of the SpaceNet 7 evaluation. The four examples in Figure 3 test geometry classifications. They do not require model training.

## Populations and checks

| Group | Matched | Edited | Original IoU difference, edited (pp) | Centroid-aligned IoU difference, edited (pp) |
|---|---:|---:|---:|---:|
| Seven detailed sites | 18,904 | 611 | +2.40 | +0.57 |
| Remaining six | 11,491 | 84 | −2.29 | −5.14 |
| All 13 | 30,395 | 695 | +1.83 | −0.12 |

The seven detailed sites are Contra Costa County, San Marcos, Benton County, Clark County, Fulton County, Salt Lake County and Ascension Parish. Each building enters once. The full 13-scene comparison uses the same monthly labels, eligibility masks and one-to-one matching rule. Scores use the USBF footprints frozen on 23 November 2026. The historical five-site and eight-site regression groups are written separately under `historical/`.

Polygon IoU and boundary F1 use EPSG:5070. F1 uses a world-anchored 0.5 m grid with 1 m and 2 m tolerances. One-to-one pairs are fixed before evaluating USBF. At original positions the mean IoU difference across all 18,904 pairs is +0.08 percentage points. The 611 edits include 401 additions only, 197 removals only and 13 combined edits. A change in area must exceed 0.01 m². A newly opened interior takes precedence. Outcome counts use a strict threshold of one percentage point.

The centroid comparison separately shifts each product to the reference centroid. For the distinct translation control, 18,293 retained GBA outlines supply site offsets. The 611 edited buildings have a mean IoU of 0.5380 for translated GBA and 0.5158 for unshifted USBF. A separate holdout check fits offsets outside each test quadrant. Intervals condition on those fits. Seven sites use 823,543 ordered resamples. Six use 46,656, of which the Lea-only draw contributes to all matches but has no edits. All 13 use 100,000 PCG64 multinomial draws with seed 20261213. The seven-site aligned interval spans −1.05 to +2.46 percentage points.

At some sites with additions only, reprojection leaves residual removal areas below 0.01 m². For these rows the verifier checks that each fraction reproduces its numerator and compares the areas across platforms to within 0.000001 m². All other removal fractions retain the absolute tolerance of 0.00000001.

For Los Angeles County, 31 candidate cuts include one in a model-selection window. LA11 is retained for the Figure 3 illustration and excluded from the 30 evaluated cases. Of 17 substantial cuts, 16 reach opening-level IoU ≥ 0.50. Of the 25 unique building matches, 16 have substantial cuts. These two sets of 16 share 15 cases. Table 6 reports whole-building IoU of 0.7854 for GBA and 0.8564 for delivered USBF (+7.10 points). The isolated-cut control gives +7.11 points. Archived candidate links and radius measurements are fixed. Shared upstream sources may affect county comparisons.

## Figures

```sh
python -m pip install -r revision/requirements-figures.txt
python revision/run.py --offline --work-dir outputs/illustrated --workers 4 --figures
```

This produces Figure S1 and Figures 3–6 in `results/figures/`. Figure 2 is a workflow diagram. To include Figure 1, obtain the seven monthly Planet mosaics and 2018 Census state boundaries separately. The downloader verifies each input. You may instead provide existing matching files in the same directory.

```sh
python revision/seven/tools/imagery.py fetch --directory imagery --include-boundaries
python revision/seven/tools/imagery.py verify --directory imagery --include-boundaries
python revision/run.py --offline --work-dir outputs/maps --workers 4 --imagery-dir imagery
```

To draw the maps from an existing numerical run without scoring again, use `python revision/seven/tools/render_maps.py --points outputs/revised/results/seven_site_map_points.csv --out outputs/maps-only --imagery imagery`. Omit `--imagery` to draw S1 alone. Attribution and acquisition sources are in [DATA_LICENSES.md](DATA_LICENSES.md).

Figure 4 compares the delivered November outlines with **Salt Lake County Assessor** footprints outside the SpaceNet 7 study scene. The default check recomputes GBA and USBF areas and uses recorded intersection and county areas for the IoU arithmetic (0.888 → 0.654 and 0.852 → 0.760). To repeat the full spatial intersection, supply the two original county records with `--assessor-references /path/to/references.csv`. Columns must be `county_reference_id,reference_wkb_4326`. The original WKB fingerprints are required. The dates of the county geometries are unverified. Figure 5 uses SpaceNet 7. Figure 6 uses the two indicated comparison sources.

## National inventory and repairs

The [27 October archive](https://source.coop/opengeos/us-buildings/archived/2026-10-27) supplies 150,261,726 records. Table 1 counts the four stored edit labels (5,169,827 records). The denominator includes 31 coordinate-only and 145,091,868 null labels. Default verification uses the [per-tile evidence and documented optional replay](seven/metadata/archive/README.md). It checks the local repair summary for 233 self-intersections and the fixed matched-set fingerprint. Recomputing validity and the ID intersection from geometry requires the corresponding original shards. The results make no claim that an online archive has been replaced.

See [data terms](DATA_LICENSES.md) before redistributing inputs. The [software release](https://github.com/Feng96/USBF_src/releases/tag/v0.2.0) retains the earlier evaluation alongside the revised kit. Record the attachment filename, its SHA-256 and the source commit when citing a run.
