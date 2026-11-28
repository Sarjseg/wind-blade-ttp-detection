"""Shared utilities for the wind-turbine blade thermography project.

This module centralises the helpers reused across the data-preparation,
classification and segmentation stages so that every notebook/script imports a
single, consistent definition instead of redefining them locally:

* reproducibility (:func:`set_seed`),
* the fastai augmentation pipelines and ``DataLoaders`` builders for the
  classification (:func:`load_data`) and segmentation
  (:func:`load_seg_data`, :func:`load_seg_data_test`) tasks,
* mask binarisation (:func:`binarize_mask`),
* the weighted F1 metric (:data:`f1`),
* a lightweight per-epoch metrics logger (:class:`AdvancedMetricsCallback`).

The module name and public symbols are kept stable because the exported
classifier ``Learner`` (a pickle) references them by their fully qualified
name and must be able to resolve them at load time.
"""

import os
import random
import time

import numpy as np
import pandas as pd
import torch
from fastai.callback.core import Callback
from fastai.metrics import F1Score
from fastai.vision.all import *
from PIL import Image

SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Seed every relevant RNG to make a run reproducible.

    The cuDNN deterministic flags are intentionally left untouched: enabling
    them removes the last sources of non-determinism but roughly halves
    throughput, a trade-off that is not worthwhile for this project.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Classification data
# ---------------------------------------------------------------------------

# Input size 224x224x3, the canonical resolution for the ImageNet-pretrained
# backbones used here. The augmentation policy is deliberately aggressive to
# compensate for the limited number of annotated thermograms.
standardization = [
    *aug_transforms(
        mult=1.25,
        do_flip=True,
        flip_vert=True,
        max_rotate=45,
        min_zoom=0.95,
        max_zoom=1.05,
        max_lighting=0.3,
        max_warp=0.2,
        p_affine=0.85,
        p_lighting=0.5,
        xtra_tfms=None,
        size=224,
        mode="bilinear",
        pad_mode="reflection",
        align_corners=True,
        batch=False,
        min_scale=1,
    ),
    Normalize.from_stats(*imagenet_stats),
]


def load_data(df, standardization, batch_size, shuffle=True):
    """Build the fastai ``DataLoaders`` for binary classification.

    The DataFrame must expose ``image_path`` (file path), ``label`` (class) and
    ``is_valid`` (validation flag) columns.
    """
    return ImageDataLoaders.from_df(
        df,
        path="/",
        fn_col="image_path",
        label_col="label",
        valid_col="is_valid",
        item_tfms=Resize(224),
        batch_tfms=standardization,
        bs=batch_size,
        shuffle=shuffle,
        seed=SEED,
    )


# Weighted F1 score, used as a secondary classification metric alongside
# accuracy because the two classes are not equally easy to detect.
f1 = F1Score(average="weighted")


class AdvancedMetricsCallback(Callback):
    """Record per-epoch losses, metrics, wall-clock time and peak GPU memory.

    Runs after fastai's :class:`Recorder` (``order = 50``) so the recorded
    values are already populated when :meth:`after_epoch` reads them.
    """

    order = 50

    def before_fit(self):
        self.logs = []
        self.cuda_mem = 0.0
        self.epoch_time = 0.0

    def before_epoch(self):
        self.start_time = time.time()
        self.cuda_mem = 0.0
        self.epoch_time = 0.0
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def after_epoch(self):
        self.epoch_time = time.time() - self.start_time
        if torch.cuda.is_available():
            self.cuda_mem = torch.cuda.max_memory_allocated() / 1024**2

        # Nothing to log until the recorder has values for this epoch.
        if not self.learn.recorder.values:
            return

        values = self.learn.recorder.values[-1]
        row = {
            "epoch": self.epoch,
            "train_loss": values[0],
            "valid_loss": values[1],
            "accuracy": values[2],
            "f1_score": values[3],
            "epoch_time_sec": self.epoch_time,
        }
        if torch.cuda.is_available():
            row["gpu_mem_MB"] = self.cuda_mem
        self.logs.append(row)


# ---------------------------------------------------------------------------
# Segmentation data
# ---------------------------------------------------------------------------


def binarize_mask(mask_path: str):
    """Load a mask image and threshold it to a strict binary (0/1) ``PILMask``."""
    mask = Image.open(mask_path).convert("L")  # grayscale
    mask_array = np.array(mask, dtype=np.uint8)
    mask_array = (mask_array > 128).astype(np.uint8)  # threshold at 128
    return PILMask.create(mask_array)


def load_seg_data(df: pd.DataFrame, batch_size: int, shuffle: bool = True):
    """Build a fastai ``DataLoaders`` for binary segmentation (with augmentation).

    The DataFrame must expose ``image_path``, ``mask_path`` and ``is_valid``
    columns. Augmentations are applied to the image only; the mask is resized
    and flipped together with the image but never photometrically altered.
    """
    blade_segmentation = DataBlock(
        blocks=(ImageBlock, MaskBlock(codes=[0, 1])),  # binary segmentation
        get_x=ColReader("image_path"),
        get_y=Pipeline([ColReader("mask_path"), binarize_mask]),
        splitter=ColSplitter("is_valid"),
        item_tfms=[
            Resize(256, method="squish"),  # resize image and mask together
        ],
        batch_tfms=[
            *aug_transforms(
                max_rotate=20,  # gentle rotation
                min_zoom=1.0,
                max_zoom=1.2,  # mild zoom
                flip_vert=True,  # allow vertical flips
                max_warp=0.1,  # avoid extreme warping
                do_flip=True,
                max_lighting=0.4,  # simulate variable outdoor lighting
                p_lighting=0.75,
                p_affine=0.75,
            ),
            Brightness(max_lighting=0.3, p=0.5),  # explicit brightness jitter
            Contrast(max_lighting=0.3, p=0.5),  # explicit contrast jitter
            Normalize.from_stats(*imagenet_stats),  # normalise images only, not masks
        ],
    )
    return blade_segmentation.dataloaders(df, bs=batch_size, shuffle=shuffle)


def load_seg_data_test(df: pd.DataFrame, batch_size: int, shuffle: bool = True):
    """Build a fastai ``DataLoaders`` for binary segmentation without augmentation.

    Used at test time, where only the deterministic resize and ImageNet
    normalisation are applied.
    """
    blade_segmentation = DataBlock(
        blocks=(ImageBlock, MaskBlock(codes=[0, 1])),
        get_x=ColReader("image_path"),
        get_y=Pipeline([ColReader("mask_path"), binarize_mask]),
        splitter=ColSplitter("is_valid"),
        item_tfms=[
            Resize(256, method="squish"),
        ],
        batch_tfms=[
            Normalize.from_stats(*imagenet_stats),
        ],
    )
    return blade_segmentation.dataloaders(df, bs=batch_size, shuffle=shuffle)
