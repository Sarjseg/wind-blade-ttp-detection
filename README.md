# Wind-blade TTP detection

[![CI](https://github.com/Sarjseg/wind-blade-ttp-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Sarjseg/wind-blade-ttp-detection/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sarjseg/wind-blade-ttp-detection/blob/main/notebooks/demo_pipeline.ipynb)

Detects and localises the **Thermal Transition Pattern (TTP)**, the laminar-to-turbulent flow
transition, in infrared thermographic images of wind-turbine blades.

This is the code of the Master's thesis *"Automatic detection of defects in wind turbine blades using
deep learning models"* (UOC–URV, 2026), presented at **ASEC 2026**.

![Blade inspection output](docs/figures/blade1_annotated.png)
*Pipeline output on one blade: the reconstructed panorama, with a red rectangle around each TTP region found.
Derived from KI-VISIR thermograms (BAM, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)),
stitched and annotated by this pipeline.*

## How it works

For each blade, the pipeline:

1. **classifies** every thermogram fragment as `Normal` or `TTP` (ConvNeXt-Base + channel attention);
2. **segments** the TTP fragments (UNet++ on a ConvNeXt-Small encoder);
3. **stitches** the fragments and masks into a panorama and draws a box around each defect.

Details on the models, their intended use and limitations are in the [model card](MODEL_CARD.md).

## Installation

Requires Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/Sarjseg/wind-blade-ttp-detection.git
cd wind-blade-ttp-detection
uv sync
uv run python scripts/download_weights.py   # trained models → models/
```

The trained models are published as assets of the
[v1.1.0 release](https://github.com/Sarjseg/wind-blade-ttp-detection/releases/tag/v1.1.0).
For GPU training, first install the [PyTorch build](https://pytorch.org/get-started/locally/) that
matches your CUDA version.

## Usage

### Inspect a blade

Put the fragments of one blade in a folder. File names must end in `-<n>.png`, numbered from root to
tip, for example `Turbine-2_Blade-A_Side-PS_Clock-9_No-1.png` … `_No-8.png`.

```bash
uv run python src/pipeline.py --blade-dir data/blades/blade_1
```

The results (`reconstructed.png`, `annotated_red_boxes.png`) are written to `results/pipeline/`.

To score the result against an inspector's annotations, add a folder with copies of the fragments
that have the defects boxed in red, under the same file names:

```bash
uv run python src/pipeline.py --blade-dir data/blades/blade_1 \
    --annotations-dir data/blades/blade_1/real_annotations
```

The [demo notebook](notebooks/demo_pipeline.ipynb) runs the same steps one by one, locally or on Colab.

### Use only the segmenter

`src/segmenter_model.py` holds the segmenter on its own (model, weight loading and inference). It
depends only on `torch`, `segmentation-models-pytorch`, `numpy` and `opencv`, not on fastai or the
classifier, so it can be imported alone or copied into another project:

```python
import cv2
from segmenter_model import load_segmenter, predict

model = load_segmenter("models/Segmentation_model.pth")
rgb = cv2.cvtColor(cv2.imread("fragment.png"), cv2.COLOR_BGR2RGB)
prob = predict(model, rgb)   # (H, W) per-pixel P(TTP), at the fragment's size
mask = prob >= 0.5
```

### Train the models

1. Download [KI-VISIR](https://doi.org/10.5281/zenodo.14170341) into `data/kivisir_dataset/`
   (`thermo_images/`, `thermo_annotations/`, `ki_visir_metadata.csv`).
2. Build the datasets: `uv run python src/data_preparation.py`
3. Classifier: `uv run python src/classification.py` (train) and `--evaluate` (test)
4. Segmenter: `uv run python src/segmentation.py`

A GPU is recommended (the original runs used Google Colab). To keep data and models elsewhere, set
the `TFM_ROOT` environment variable to a folder with the layout described in `src/config.py`.

### Development

```bash
uv run pytest        # CPU tests; no data or weights needed
uv run ruff check .
```

## Repository layout

```
src/
  config.py            paths (root overridable with TFM_ROOT)
  helpers_mc.py        shared training utilities (fastai)
  data_preparation.py  KI-VISIR → labelled fragments, masks and turbine-level splits
  classifier_model.py  classifier model, loading and inference (no fastai)
  classification.py    classifier: training and evaluation
  segmenter_model.py   segmenter model, loading and inference (no fastai)
  segmentation.py      segmenter: training and evaluation
  pipeline.py          blade-level cascade and filled-rectangle IoU
notebooks/demo_pipeline.ipynb
scripts/download_weights.py
tests/
```

## Data

KI-VISIR is published by the Bundesanstalt für Materialforschung und -prüfung (BAM) under
CC BY 4.0 and is **not** redistributed here. If you use it, please cite:

> S. Chaudhuri et al., "Infrared Thermography of Turbulence Patterns of Operational Wind Turbine Rotor
> Blades Supported With High-Resolution Photography: KI-VISIR Dataset", *Wind Energy* 28(1), e2958, 2025.
> Dataset: [doi:10.5281/zenodo.14170341](https://doi.org/10.5281/zenodo.14170341)

## Citation

Use GitHub's **"Cite this repository"** button ([`CITATION.cff`](CITATION.cff)), or:

```bibtex
@mastersthesis{arjo2026windblade,
  author = {Arjó Segovia, Sergi},
  title  = {Automatic detection of defects in wind turbine blades using deep learning models},
  school = {Universitat Oberta de Catalunya and Universitat Rovira i Virgili},
  year   = {2026},
  type   = {Master's thesis}
}
```

## Acknowledgements

Supervised by Dr. Kevin Ivan Barrera Llanga. Thanks to BAM for the KI-VISIR data, and to UOC and URV.

## License

Code: [MIT](LICENSE). The KI-VISIR data, and the figures derived from it, are under CC BY 4.0.
