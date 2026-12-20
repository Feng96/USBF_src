# USBF: Minimal Reproducible Workflow

Generate local US Building Footprints (USBF) from aerial imagery, elevation and original GlobalBuildingAtlas (GBA) instances. The revised evaluation covers seven detailed SpaceNet 7 sites, all 13 labeled scenes in the contiguous United States and a separate Los Angeles County courtyard sample.

**[Download the revised paper kit](https://github.com/Feng96/USBF_src/releases/download/v0.2.0/USBF_Revised_Validation.zip)** · [Run the validation](#reproduce-the-revised-evaluation) · [Paper tables and figures](revision/README.md)

The software version stays at **v0.2.0**. The revised kit contains its own code snapshot, inputs and expected results. The original tag, automatic source archives and earlier five-site data asset remain available for historical runs. Use the revised kit for the seven-site results.

| To use | Start here |
|---|---|
| National building footprints | [27 October 2026 archive](https://source.coop/opengeos/us-buildings/archived/2026-10-27) |
| Local aerial-image inference and footprint generation | [CPU example](#generate-footprints-on-a-cpu) |
| Seven-site analysis, 13-scene sensitivity and courtyards | [Validation instructions](revision/README.md) |
| Original October software and Las Vegas evaluation | [v0.1.3](https://github.com/Feng96/USBF_src/releases/tag/v0.1.3) |

## Generate footprints on a CPU

The example runs the frozen B0 and B1 models on real NAIP RGB and normalized surface height data. Starting from the GBA instances, the workflow tests exterior additions and removals and interior courtyard openings. A footprint can receive both an addition and a removal. Geometric validity and checks for overlap with neighboring buildings constrain the final edit. Version 0.2.0 removes circular and elliptical replacement and its OSM confirmation step.

On Linux x86_64 with Python 3.11:

```bash
git clone https://github.com/Feng96/USBF_src.git
cd USBF_src
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/cpu-linux-py311.lock
python -m pip install --no-deps .
usbf fetch --data-dir data
usbf example --data-dir data --output outputs/example --device cpu --threads 2
usbf regression --data-dir data --product outputs/example/USBF.parquet --output outputs/example-check.json
usbf preview --data-dir data --product outputs/example/USBF.parquet --output outputs/example.png
```

Open `outputs/example/USBF.parquet` to compare the three generated footprints with their source geometries. The [notebook](notebooks/USBF_local_example.ipynb) runs the same example and plots its output. The [v0.1.0 input release](https://github.com/Feng96/USBF_src/releases/tag/v0.1.0) supplies the example imagery and both checkpoints. See the [input descriptions](docs/data.md), [output fields](docs/local_output_schema.md) and [training details](docs/training.md).

## Reproduce the revised evaluation

Unzip `USBF_Revised_Validation.zip` and start in its top-level directory. Use a separate Python 3.11 environment for the validation. No training or model download is needed for these tables.

```bash
python3.11 -m venv .venv-validation
source .venv-validation/bin/activate
python -m pip install -r revision/requirements.txt
python revision/run.py --work-dir outputs/revision --workers 4 --offline
```

From a checkout of main, drop `--offline` on the first run to download the same inputs. See [validation instructions](revision/README.md) for Windows, figures, external data and offline checks. Start with `outputs/revision/results/paper/index.csv` and `outputs/revision/results/verification.json`.

| Analysis | Sample | Key result |
|---|---|---|
| Seven detailed sites | 18,904 fixed pairs, 611 edits | Original mean IoU difference +0.08 percentage points overall and +2.40 for edits. After centroid alignment the edited difference is +0.57 points and its interval includes zero. |
| Other six scenes | 11,491 pairs, 84 edits | Edited mean differences −2.29 points before alignment and −5.14 after alignment. |
| All 13 scenes | 30,395 pairs, 695 edits | Edited mean differences +1.83 and −0.12 points. Both intervals include zero. |
| Los Angeles County | 30 assessed after one model-selection exclusion | 16 of 17 substantial cuts reach local IoU ≥ 0.50. Among 16 unique matches with substantial cuts, mean whole-building IoU rises from 0.7854 to 0.8564. |

SpaceNet 7 scores use the 23 November 2026 USBF snapshot. The national label inventory uses the 27 October archive. The [national checks](revision/seven/metadata/archive/README.md) distinguish per-tile summaries and local repair verification from the current state of hosted files.

## Licenses and citation

Original USBF code uses the [MIT License](LICENSE). The frozen B0/B1 checkpoints use [CC BY 4.0](licenses/MODEL_WEIGHTS.txt). Data components retain their source attributions and terms. See the [example input terms](docs/asset_terms.md) and [validation documentation](revision/README.md).

Feng, Y., Wu, Q., Li, Y. and Tran, L. (2026). *USBF: Minimal Reproducible Workflow*, [version 0.2.0](https://github.com/Feng96/USBF_src/releases/tag/v0.2.0).

For revised validation results, also record the attachment name `USBF_Revised_Validation.zip`, release-page checksum and source commit in `REPRODUCTION.json`.
