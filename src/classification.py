"""Binary TTP classifier: ConvNeXt-Base backbone with a channel-attention head.

The classifier decides, for a whole thermogram fragment, whether it contains a
Thermal Transition Pattern (``TTP``) signature or is ``Normal``. It pairs an
ImageNet-22k-pretrained ConvNeXt-Base backbone with a custom fastai head whose
first stage is a Convolutional Block Attention Module reduced to its channel
branch (:class:`CBAM`), applied while the spatial dimensions are still present.

Training follows a two-phase fine-tuning schedule (frozen backbone, then full
unfreeze with a lower learning rate) and the model is evaluated with the
per-class metric report in :func:`plot_confusion_matrix`.

Paths are configured in :mod:`config` (override with ``TFM_ROOT``).

Usage::

    python src/classification.py            # train + export
    python src/classification.py --evaluate # evaluate the exported model
"""

import argparse
import os
import pathlib
import platform
from contextlib import contextmanager
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from fastai.vision.all import (
    AdaptiveConcatPool2d,
    CrossEntropyLossFlat,
    EarlyStoppingCallback,
    Flatten,
    SaveModelCallback,
    accuracy,
    load_learner,
    vision_learner,
)
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn

import helpers_mc as hpc
from config import PATH_DATA, PATH_MODELS, PATH_RESULTS

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BACKBONE = "convnext_base.fb_in22k_ft_in1k"
NUM_FEATURES = 1024  # ConvNeXt-Base feature width
BATCH_SIZE = 32


# ---------------------------------------------------------------------------
# Attention modules (CBAM, channel branch only)
# ---------------------------------------------------------------------------
class ChannelAttention(nn.Module):
    """Channel attention: shared MLP over average- and max-pooled descriptors."""

    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    """Spatial attention over channel-wise pooled maps (kept for completeness)."""

    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv1(x))


class CBAM(nn.Module):
    """CBAM block restricted to its channel branch, with a residual connection.

    The spatial branch is omitted: on single-channel thermal textures the
    channel re-weighting alone gave the best validation behaviour.
    """

    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super().__init__()
        self.ca = ChannelAttention(in_planes, ratio)

    def forward(self, x):
        return x * self.ca(x) + x  # attention-modulated features + identity


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def build_classifier_head(num_features: int = NUM_FEATURES) -> nn.Sequential:
    """Build the custom classification head.

    Channel attention is applied first, while the 2-D feature map is still
    available, before the usual pool / flatten / bottleneck / classifier stack.
    """
    return nn.Sequential(
        CBAM(num_features),  # 1. attention (spatial map still present)
        AdaptiveConcatPool2d(),  # 2. avg+max pool -> 2 * num_features
        Flatten(),
        nn.BatchNorm1d(num_features * 2),
        nn.Dropout(0.35),
        nn.Linear(num_features * 2, 512),  # 3. bottleneck
        nn.ReLU(inplace=True),
        nn.BatchNorm1d(512),
        nn.Dropout(0.5),
        nn.Linear(512, 2),  # 4. binary classifier
    )


def build_learner(data, backbone: str = BACKBONE):
    """Assemble the fastai ``Learner`` with the custom attention head and metrics."""
    return vision_learner(
        data,
        backbone,
        metrics=[accuracy, hpc.f1],
        loss_func=CrossEntropyLossFlat(),
        custom_head=build_classifier_head(),
        cbs=[
            hpc.AdvancedMetricsCallback(),
            SaveModelCallback(monitor="accuracy", fname="best_model"),
            EarlyStoppingCallback(monitor="valid_loss", patience=7),
        ],
    )


@contextmanager
def _posix_paths_on_windows():
    """Let a Learner exported on Linux/Colab (which pickles ``PosixPath``) load on Windows."""
    if platform.system() != "Windows":
        yield
        return
    posix_path = pathlib.PosixPath
    pathlib.PosixPath = pathlib.WindowsPath
    try:
        yield
    finally:
        pathlib.PosixPath = posix_path


def load_exported_learner(path, cpu: bool = True):
    """``fastai.load_learner`` that also works across operating systems."""
    with _posix_paths_on_windows():
        return load_learner(path, cpu=cpu)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_learning_dataframe(path_data: Path = PATH_DATA):
    """Load the classification split and merge train+val with an ``is_valid`` flag."""
    df_train, df_val, df_test = pd.read_pickle(path_data / "dataset_1.pkl")
    df_learning = pd.concat([df_train, df_val], ignore_index=True, sort=False)
    df_learning["is_valid"] = df_learning["set"] == "val_set"
    return df_learning, df_test.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_classifier(name: str = "Classification_model", path_data: Path = PATH_DATA):
    """Two-phase fine-tuning: warm up the head, then unfreeze the whole network.

    Phase 1 trains only the head for a few epochs at a moderate learning rate;
    phase 2 unfreezes the backbone and continues at a much lower rate. The best
    checkpoint (by validation accuracy) is restored and exported as
    ``models/<name>.pkl``.
    """
    hpc.set_seed()
    df_learning, _ = load_learning_dataframe(path_data)
    data = hpc.load_data(df_learning, hpc.standardization, BATCH_SIZE)
    data.num_workers = 4

    learn = build_learner(data)

    # Phase 1: head only.
    learn.freeze_to(0)
    learn.fit_one_cycle(5, lr_max=1e-4)

    # Phase 2: full network, lower learning rate.
    learn.unfreeze()
    learn.fit_one_cycle(100, lr_max=1e-5)
    learn.load("best_model")

    # Persist weights and a clean inference export (callbacks removed).
    os.makedirs(PATH_MODELS, exist_ok=True)
    learn.save(str(PATH_MODELS / name))
    learn.remove_cbs(hpc.AdvancedMetricsCallback)
    learn.remove_cbs(EarlyStoppingCallback)
    learn.export(str(PATH_MODELS / f"{name}.pkl"))

    # Persist the per-epoch metrics gathered by the callback.
    adv_cb = next(cb for cb in learn.cbs if isinstance(cb, hpc.AdvancedMetricsCallback))
    os.makedirs(PATH_RESULTS, exist_ok=True)
    pd.DataFrame(adv_cb.logs).to_csv(PATH_RESULTS / f"df_metrics_{name}.csv", index=False)
    return learn


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def _safe_div(a, b):
    """Element-wise division that maps division by zero to 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.true_divide(a, b)
        res[~np.isfinite(res)] = 0.0
    return res


def plot_confusion_matrix(y_true, y_pred, classes=None, figsize=(10, 5),
                          dpi=150, norm_dec=2, cmap="ocean_r"):
    """Plot normalised/absolute confusion matrices and return per-class metrics.

    Returns a dictionary with the per-class metric table (``per_class``), the
    absolute and normalised confusion matrices, and an ``overall`` summary with
    macro- and support-weighted aggregates.
    """
    if classes is None:
        classes = sorted(set(y_true).union(set(y_pred)))

    cm_abs = confusion_matrix(y_true, y_pred, labels=classes)
    with np.errstate(divide="ignore", invalid="ignore"):
        cm_norm = 100 * cm_abs / cm_abs.sum(axis=1, keepdims=True)

    df_cm_abs = pd.DataFrame(cm_abs, index=classes, columns=classes)
    df_cm_norm = pd.DataFrame(cm_norm, index=classes, columns=classes)
    for frame in (df_cm_abs, df_cm_norm):
        frame.index.name, frame.columns.name = "True", "Predicted"

    _, axes = plt.subplots(1, 2, figsize=figsize, dpi=dpi)
    sns.heatmap(df_cm_norm, annot=True, fmt=f".{norm_dec}f", cmap=cmap, cbar=False,
                square=True, annot_kws={"fontsize": 10}, ax=axes[0])
    axes[0].set_title("Normalised confusion matrix")
    sns.heatmap(df_cm_abs, annot=True, fmt="d", cmap=cmap, cbar=False,
                square=True, annot_kws={"fontsize": 10}, ax=axes[1])
    axes[1].set_title("Absolute confusion matrix")
    plt.tight_layout()
    plt.show()

    accuracy_global = np.trace(cm_abs) / np.sum(cm_abs)
    print(f"Accuracy: {accuracy_global:.4f}\n")
    print(classification_report(y_true, y_pred, target_names=[str(c) for c in classes]))

    # One-vs-rest confusion counts per class.
    tp = np.diag(cm_abs).astype(float)
    fp = cm_abs.sum(axis=0) - tp
    fn = cm_abs.sum(axis=1) - tp
    tn = cm_abs.sum() - (tp + fp + fn)
    n = cm_abs.sum()

    tpr = _safe_div(tp, tp + fn)  # sensitivity / recall
    tnr = _safe_div(tn, tn + fp)  # specificity
    ppv = _safe_div(tp, tp + fp)  # precision
    npv = _safe_div(tn, tn + fn)
    fnr, fpr = 1 - tpr, 1 - tnr
    f1 = _safe_div(2 * ppv * tpr, ppv + tpr)
    f05 = _safe_div(1.25 * ppv * tpr, 0.25 * ppv + tpr)
    f2 = _safe_div(5 * ppv * tpr, 4 * ppv + tpr)
    youden = tpr + tnr - 1
    jaccard = _safe_div(tp, tp + fp + fn)
    mcc = _safe_div(tp * tn - fp * fn, np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    support = tp + fn
    bal_acc = (tpr + tnr) / 2

    per_class = pd.DataFrame({
        "TP": tp, "FP": fp, "FN": fn, "TN": tn, "Support": support,
        "Prevalence": _safe_div(tp + fn, n), "Accuracy_class": _safe_div(tp + tn, n),
        "Sensitivity(Recall)": tpr, "Specificity": tnr, "Precision(PPV)": ppv, "NPV": npv,
        "F1": f1, "F0.5": f05, "F2": f2, "Jaccard": jaccard, "FPR": fpr, "FNR": fnr,
        "LR+": _safe_div(tpr, fpr), "LR-": _safe_div(fnr, tnr),
        "Youden's J": youden, "MCC": mcc, "Balanced_Accuracy": bal_acc,
    }, index=classes)

    overall = pd.DataFrame([{
        "accuracy": accuracy_global,
        "macro/Precision": np.mean(ppv), "macro/Recall": np.mean(tpr),
        "macro/Specificity": np.mean(tnr), "macro/F1": np.mean(f1),
        "macro/Jaccard": np.mean(jaccard), "macro/Balanced_Accuracy": np.mean(bal_acc),
        "weighted/Precision": np.average(ppv, weights=support),
        "weighted/Recall": np.average(tpr, weights=support),
        "weighted/F1": np.average(f1, weights=support),
        "weighted/Balanced_Accuracy": np.average(bal_acc, weights=support),
    }])

    return {"per_class": per_class, "confusion_abs": df_cm_abs,
            "confusion_norm": df_cm_norm, "overall": overall}


def evaluate_classifier(export_name: str = "Classification_model.pkl", path_data: Path = PATH_DATA):
    """Load an exported classifier, predict on the test set and report metrics."""
    _, df_test = load_learning_dataframe(path_data)
    learn = load_exported_learner(PATH_MODELS / export_name, cpu=not torch.cuda.is_available())
    learn.model.eval()

    predictions = []
    for image_path in df_test["image_path"]:
        img = Image.open(image_path).resize((224, 224))
        predictions.append(learn.predict(img)[0])
    df_test["prediction"] = predictions

    return plot_confusion_matrix(df_test["label"], df_test["prediction"])


if __name__ == "__main__":
    # Import ourselves as a module so the exported Learner pickles the custom
    # head classes as ``classification.CBAM`` (importable later) rather than
    # ``__main__.CBAM``.
    import classification

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--evaluate", action="store_true", help="evaluate the exported model instead of training")
    args = parser.parse_args()
    if args.evaluate:
        classification.evaluate_classifier()
    else:
        classification.train_classifier()
