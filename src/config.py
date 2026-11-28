"""Project paths.

Everything is resolved relative to ``TFM_ROOT``, which defaults to the
repository root. Set the ``TFM_ROOT`` environment variable to point at another
location (e.g. ``/content/drive/MyDrive/wtb-ttp`` on Google Colab).

Expected layout under ``TFM_ROOT``::

    data/
      kivisir_dataset/        raw BAM KI-VISIR release (not redistributed)
      dataset_transformed/    output of data_preparation.py
      blades/<blade_name>/    8 ordered fragments of one blade, for the pipeline
    models/
      Classification_model.pkl
      Segmentation_model.pth
    results/                  metrics CSVs and pipeline outputs
"""

import os
from pathlib import Path

TFM_ROOT = Path(os.environ.get("TFM_ROOT", Path(__file__).resolve().parents[1]))

PATH_RAW = TFM_ROOT / "data" / "kivisir_dataset"
PATH_DATA = TFM_ROOT / "data" / "dataset_transformed"
PATH_BLADES = TFM_ROOT / "data" / "blades"
PATH_MODELS = TFM_ROOT / "models"
PATH_RESULTS = TFM_ROOT / "results"

CLASSIFIER_PATH = PATH_MODELS / "Classification_model.pkl"
SEGMENTER_PATH = PATH_MODELS / "Segmentation_model.pth"
