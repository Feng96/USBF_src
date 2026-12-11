# USBF: Minimal Reproducible Workflow

Generate local US Building Footprints (USBF) from aerial imagery, elevation and original GlobalBuildingAtlas (GBA) instances. Reproduce the revised paper’s evaluation against SpaceNet 7 at five US sites and its separate assessment of courtyard openings in Los Angeles County.

| To use | Start here |
|---|---|
| National building footprints | [27 October 2026 archive](https://source.coop/opengeos/us-buildings/archived/2026-10-27) |
| Local aerial-image inference and footprint generation | [CPU example](#generate-footprints-on-a-cpu) |
| Five-site and courtyard evaluation | [Validation instructions](revision/README.md) |
| Original October software and Las Vegas evaluation | [v0.1.3](https://github.com/Feng96/USBF_src/releases/tag/v0.1.3) |

## Generate footprints on a CPU

The example runs the frozen B0 and B1 models on real NAIP RGB and normalized surface height data. Starting from the GBA instances, the workflow tests exterior additions and removals and interior courtyard openings. A footprint can receive both an addition and a removal. Geometric validity and checks for overlap with neighboring buildings constrain the final edit. Version 0.2.0 removes circular and elliptical replacement and its OSM confirmation step.

On Linux x86_64 with Python 3.11:

```bash
git clone https://github.com/Feng96/USBF_src.git
cd USBF_src
git checkout v0.2.0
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

Use a separate Python 3.11 environment for the validation. From the root of the versioned checkout:

```bash
python3.11 -m venv .venv-validation
source .venv-validation/bin/activate
python -m pip install -r revision/requirements.txt
python revision/run.py --work-dir outputs/revision --workers 4
```

The five-site analysis uses 16,438 fixed GBA–USBF–SpaceNet 7 matches, including 539 edited buildings. It scores the delivered USBF and original GBA geometries against the same monthly reference before and after centroid alignment, and reports IoU and boundary F1 at 1 m and 2 m. The site and edit-type tables preserve their respective denominators. The USBF geometries used for this evaluation come from 23 November 2026. The national archive above supplies the 27 October inventory. The small CPU generation example uses a separate frozen image.

The Los Angeles County analysis compares new USBF interior openings with mapped county courtyards. It reports agreement for the openings separately from whole-building agreement. The validation guide also identifies the source of the external building-mask metrics.

## Licenses and citation

Original USBF code uses the [MIT License](LICENSE). The frozen B0/B1 checkpoints use [CC BY 4.0](licenses/MODEL_WEIGHTS.txt). Data components retain their source attributions and terms. See the [example input terms](docs/asset_terms.md) and [validation documentation](revision/README.md).

Feng, Y., Wu, Q., Li, Y. and Tran, L. (2026). *USBF: Minimal Reproducible Workflow*, [version 0.2.0](https://github.com/Feng96/USBF_src/releases/tag/v0.2.0).
