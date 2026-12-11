# Revised USBF validation

This workflow evaluates original GlobalBuildingAtlas (GBA) and delivered USBF outlines against the same independent monthly SpaceNet 7 label in each of five scenes. It uses the fixed USBF sample from 23 November 2026. The release asset also contains a Los Angeles County courtyard assessment, geographic model-window checks, external B0/B1 mask-test counts and the source crops for Figures 3–6.

## Run locally

From the repository root, use Python 3.11 and an empty working directory. Four workers require four CPU cores. The input archive downloads on the first run.

~~~sh
python3.11 -m venv .venv-validation
. .venv-validation/bin/activate
python -m pip install -r revision/requirements.txt
python revision/run.py --work-dir outputs/revision --workers 4
~~~

To also draw Figures 3–6, install the plotting requirements and use a separate working directory for the illustrated run. For offline use, download the data asset once and supply its path.

~~~sh
python -m pip install -r revision/requirements-figures.txt
python revision/run.py --asset usbf-revision-validation-inputs.zip \
  --work-dir outputs/illustrated --workers 4 --figures
~~~

[Download the versioned input archive](https://github.com/Feng96/USBF_src/releases/download/v0.2.0/usbf-revision-validation-inputs.zip) · [Data sources and reuse](DATA_LICENSES.md)

## Sample and measurement

| Study area | Label month | Fixed pairs | Edited |
| --- | --- | ---: | ---: |
| Contra Costa County, California | January 2020 | 908 | 42 |
| San Marcos, California | January 2020 | 3,168 | 202 |
| Benton County, Arkansas | January 2020 | 659 | 28 |
| Clark County, Nevada | January 2020 | 6,376 | 214 |
| Fulton County, Georgia | December 2019 | 5,327 | 53 |
| All five scenes | | 16,438 | 539 |

The matching code reads the original monthly SpaceNet label file, its unusable-data mask, the scene footprint and the upstream GBA candidates. An owned, valid GBA building qualifies through mutual one-to-one positive-area overlap with a valid, strictly interior, unmasked reference. The code checks the reconstructed pairs and exclusion records against the archived IDs and polygons before it scores the USBF result. The asset preserves the geographic input polygons in WGS 84. Matching rules and scoring code are in [methods/USBF_SpaceNet7_validation](methods/USBF_SpaceNet7_validation).

Both comparisons use NAD83 / Conus Albers (EPSG:5070). The first scores the two products at their delivered coordinates. The second translates each product separately until its centroid coincides with the reference centroid. This removes centroid displacement for a diagnostic comparison of the outlines. Polygon IoU measures area overlap. Boundary F1 measures agreement at 1 m and 2 m on the same world-anchored 0.5 m grid. The study computes an equal-weighted mean over buildings in each subset. Gains and losses in the tables exceed one percentage point in either direction.

The operation labels come from the actual GBA and USBF geometry differences. Each addition-only or removal-only classification uses a strict 0.01 m² threshold; new interior openings take precedence. In the five scenes, 364 edits add area, 166 remove area, and nine do both. The same classification applies to all five sites, including Clark and Fulton.

## Results

The command writes `results/` beneath the selected working directory. It recalculates the scores from the input polygons and compares 14 aggregate tables with the archived results. On the edited subset, mean IoU goes from 0.4893 for GBA to 0.5179 for USBF at delivered coordinates and from 0.6658 to 0.6734 after centroid alignment. At 2 m the centered boundary F1 goes from 0.7333 to 0.7281. Full denominators and paired changes are available for each frame and metric.

| Output | Computation |
| --- | --- |
| `spacenet7/per_building_scores.csv` | Fixed building IDs, geometry-derived edit class and changed areas, IoUs, boundary F1 at 1 m and 2 m, and centroid distances. |
| `spacenet7/tables/` | All matched and edited subsets by scene and pooled, scores by edit category and upstream source, and centroid distances. |
| `spacenet7/matching_tables/` | Recovered candidate flow, scene counts and archive comparisons from the paired release evidence. The optional `extract_release_evidence.py` can reconstruct the evidence from the original October and November national release partitions. |
| `spacenet7/diagnostics/` | Scene translations fitted on unchanged buildings and applied to edited buildings, leave-one-quadrant-out displacements, shape-area translation bounds and support for added/removed strips. |
| `courtyard/` | Five-scene reference-ring inventory and the Los Angeles County analysis. From 31 tagged buildings, 18 pass the area and archived inscribed-radius criteria. Seventeen openings reach local IoU ≥ 0.50; separately, 17 material cases have an unambiguous whole-building match. The two subsets have different membership. The workflow recalculates per-case scores and tests overlap with the documented model-development windows. Historical Los Angeles County outlines also contributed to OSM; this county comparison cannot establish national courtyard accuracy. |
| `segmentation/` | S3 height-condition IoUs recomputed from archived confusion counts; S4 external segmentation scores pooled from 47 windows and separately tabulated for B0 and B1; archived paired training-epoch scores supplied for context. Inputs here are per-window or per-condition counts. |
| `figures/` | Optional render of Figures 3–6 using NAIP and the supplied outline coordinates. The source tables identify image tile, date and building ID. |

For the five scenes, three SpaceNet reference buildings contain interior rings. GBA and USBF both preserve a ring in one and omit the ring in two. The separate Los Angeles County results describe agreement in a locally selected set. Each source retains its license and attribution. [Source and reuse details](DATA_LICENSES.md)
