# Data and output roles

`external_assets.csv` inventories names, roles, versions, byte counts, SHA-256 digests, cache locations, access requirements and missing-asset behavior. Downloads are pinned release artifacts; they do not query current OSM as a substitute for the archived reference.

| Directory | Role |
|---|---|
| `example/sensors/` | Real NAIP RGB, signed nDSM and separate RGB/height validity arrays |
| `example/targets.parquet` | Three original GBA objects, exact identifiers and original generation anchors |
| `example/neighbors.parquet` | Complete original neighbor context for those objects |
| `example/regression/` | Historical outputs used only for post-generation regression |
| `primary/` | Fixed 2,019 matches, original/pre-confirmation/final geometries, raw references, shifts and ROIs |
| `osm/` | Historical verified local OSM snapshot, 27,001 features in Los Angeles/Bay Area |
| `registration/` | Frozen real 1,024 m ground-registration image context and masks |
| `curved_reference/` | Separate 96-screening/13-target/9-match/7-registered supplementary records |
| `weights/` | Exact B0/B1 inference checkpoints |
| `full/` | Optional complete 32-frame generation inputs and their own checksum index |

RGB is stored as three floating bands in 0..1. Signed nDSM is in metres; valid measurements may be zero or negative. Height validity distinguishes missing observations from real zero. The model receives valid height clipped to 0..30 m and divided by 30, plus a separate validity channel. Physical geometry rules use signed metre values. All-missing height reproduces each model's own RGB pathway; this is checked with the real frozen weights.

The main example uses 2015 NAIP imagery `nv_m_3611554_ne_11_1_20150525_20150923`; the recorded contributing DSM/DTM project is `USGS_LPC_NV_LasVegas_QL1_2016_LAS_2018`. Original product identifiers, unsigned URLs, compound CRSs, vertical units, resampling and valid-pixel accounting are preserved in `example/upstream_sources.json`. This prepared snapshot is distinguished from downloading current source collections. The [NAIP catalog](https://catalog.data.gov/dataset/national-agriculture-imagery-program-naip-imagery) and [USGS 3DEP](https://www.usgs.gov/3d-elevation-program) document the source products. SpaceNet references and image context originate from [SpaceNet-2 Las Vegas](https://spacenet.ai/spacenet-buildings-dataset-v2/).

GBA supplies the source footprints. Its contributor fields preserve the upstream attribution for each building. The local GeoParquet stores the GBA and generated polygons for inspection. See the [output field descriptions](local_output_schema.md).

The inputs above belong to the frozen generation example or its historical evaluation. The [revised validation](../revision/README.md) uses the [27 October 2026 national inventory](https://source.coop/opengeos/us-buildings/archived/2026-10-27), a separate 23 November 2026 USBF geometry sample for the seven detailed sites and 13-scene comparison, and 30 assessed courtyard cases in Los Angeles County. Download the [revised kit](https://github.com/Feng96/USBF_src/releases/download/v0.2.0/USBF_Revised_Validation.zip) for its exact code, data manifest and table checks.
