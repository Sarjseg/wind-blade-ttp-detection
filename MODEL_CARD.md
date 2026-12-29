# Model card: wind-blade TTP detection

## Models

| | Classifier | Segmenter |
|---|---|---|
| File | `Classification_model.pth` (PyTorch `state_dict`) | `Segmentation_model.pth` (PyTorch `state_dict`) |
| Architecture | ConvNeXt-Base with a custom head that starts with a channel-attention block | UNet++ decoder on a ConvNeXt-Small encoder, with a learned stem bridge for the half-resolution stage |
| Input | One RGB thermogram fragment, largest centred square resized to 224 × 224, ImageNet normalisation | One RGB thermogram fragment, squashed to 256 × 256, ImageNet normalisation |
| Output | P(TTP) over the classes `Normal` / `TTP` | Per-pixel TTP probability, resized back to the fragment's size |
| Model / inference code | `src/classifier_model.py` (standalone, no fastai) | `src/segmenter_model.py` (standalone, no fastai) |
| Training code | `src/classification.py` | `src/segmentation.py` |

![Segmentation model](docs/figures/segmentation_model.png)

The pipeline (`src/pipeline.py`) runs the classifier on every fragment of a blade and the segmenter on
the fragments classified as TTP. It then stitches the fragments and their masks into a panorama and
draws a red rectangle around each connected defect region.

## Intended use

- Decision support for the thermographic inspection of wind-turbine blades: it flags and localises
  regions with a Thermal Transition Pattern (laminar-to-turbulent flow transition) for review by an
  inspector.
- Research and benchmarking on the KI-VISIR dataset.

The models are **not** meant to replace an inspector or to be used as the only basis for maintenance
decisions.

## Training data

[KI-VISIR](https://doi.org/10.5281/zenodo.14170341) (BAM): infrared thermograms of operational
wind-turbine rotor blades with TTP polygon annotations. The data is split into train, validation and
test sets **by turbine**, so all fragments of one turbine fall into the same partition
(`src/data_preparation.py`).

## Evaluation

- Classifier: accuracy, precision, recall and F1 on the test set (`python src/classification.py --evaluate`).
- Segmenter: per-image Dice and IoU on the test set (`evaluate_segmenter()` in `src/segmentation.py`).
- Pipeline: filled-rectangle IoU between the predicted boxes and the inspector's boxes on whole blades
  (`python src/pipeline.py --annotations-dir ...`).

The reference results are reported in the Master's thesis (see the README's Citation section).

## Limitations

- **Adjacent defects merge.** On blades with many nearby TTP regions, the connected components join
  and the pipeline draws one large rectangle where an inspector would draw several.
- **Input format.** Thermograms are expected as rendered by KI-VISIR, including the temperature legend
  strip at the bottom of each frame. The models were trained with it, so do not crop it.
- **Blade layout.** The panorama assumes ordered, partially overlapping fragments laid out root to tip
  in a horizontal row.
- **Domain shift.** The models were trained only on KI-VISIR. Other cameras, colour maps or blade
  types may need retraining or fine-tuning.
- **Fixed thresholds.** Both models use a 0.5 decision threshold and the pipeline drops regions
  smaller than 200 panorama pixels. These values were not tuned per blade.
