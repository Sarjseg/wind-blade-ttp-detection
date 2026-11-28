"""TTP segmenter: UNet++ decoder over a ConvNeXt-Small encoder.

This module trains and evaluates the pixel-level segmenter that delineates the
Thermal Transition Pattern inside a fragment. It uses the
``segmentation_models_pytorch`` (SMP) UNet++ decoder on a timm ConvNeXt-Small
encoder.

ConvNeXt as exposed by timm reports ``out_channels = [3, 0, 96, 192, 384, 768]``;
the 0-channel entry at the 1/2-resolution stage breaks the UNet++ decoder, which
expects a feature map there. :class:`ConvNextEncoderFix` repairs this by adding a
small learned *stem bridge* that synthesises the missing 96-channel,
half-resolution feature map directly from the input image.

Training uses a pure-PyTorch loop (AdamW + OneCycleLR, separate learning rates
for encoder and decoder) under a composite ``0.3*BCE + 0.7*Tversky`` loss, with
the rare positive class up-weighted in the BCE term. Early stopping tracks the
validation Dice score.

Paths are configured in :mod:`config` (override with ``TFM_ROOT``).

Usage::

    python src/segmentation.py                       # train + evaluate
    python src/segmentation.py --evaluate WEIGHTS    # evaluate a checkpoint
"""

import argparse
import os
import time
from pathlib import Path

import pandas as pd
import polars as pl
import segmentation_models_pytorch as smp
import torch
import torchvision.transforms as T
from segmentation_models_pytorch.base import SegmentationHead
from segmentation_models_pytorch.decoders.unetplusplus.decoder import UnetPlusPlusDecoder
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR

import helpers_mc as hpc
from config import PATH_DATA, PATH_MODELS, PATH_RESULTS

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
ENCODER_NAME = "tu-convnext_small"
DECODER_CHANNELS = (256, 128, 64, 32, 16)
BATCH_SIZE = 16

# Composite-loss / training hyper-parameters.
POSITIVE_PIXEL_RATIO = 0.018251895904541016  # fraction of positive pixels (precomputed)
N_EPOCHS = 50
LR_ENCODER = 1e-5
LR_DECODER = 1e-4
WEIGHT_DECAY = 1e-2
PATIENCE = 7
MIN_DELTA = 0.001

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class ConvNextEncoderFix(nn.Module):
    """Wrap a timm ConvNeXt encoder to fill its missing half-resolution stage.

    A learned stem bridge produces the 96-channel, 1/2-resolution feature map
    (stage 1) that timm reports as 0 channels, allowing the UNet++ decoder to
    consume the full feature pyramid.
    """

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.stage1_channels = encoder.out_channels[2]  # 96 for ConvNeXt-Small
        self.stem_bridge = nn.Sequential(
            nn.Conv2d(3, self.stage1_channels, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(self.stage1_channels),
            nn.GELU(),
        )
        out_channels = list(encoder.out_channels)
        out_channels[1] = self.stage1_channels
        self._out_channels = tuple(out_channels)

    @property
    def out_channels(self):
        return self._out_channels

    @property
    def output_stride(self):
        return self.encoder.output_stride

    @property
    def _depth(self):
        return self.encoder._depth

    def forward(self, x):
        features = self.encoder(x)
        features[1] = self.stem_bridge(x)  # inject the synthesised stage-1 map
        return features


class UnetPlusPlusConvNeXt(nn.Module):
    """Explicitly assembled UNet++ to bypass SMP's automatic construction.

    SMP's auto-construction trips over the patched encoder's channel list, so
    the encoder, decoder and segmentation head are wired together by hand.
    """

    def __init__(self, encoder, decoder, segmentation_head):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.segmentation_head = segmentation_head

    def forward(self, x):
        return self.segmentation_head(self.decoder(self.encoder(x)))


def create_model(encoder_name: str = ENCODER_NAME, pretrained: bool = True):
    """Build the patched UNet++ / ConvNeXt-Small segmenter."""
    encoder_weights = "imagenet" if pretrained else None
    base_encoder = smp.encoders.get_encoder(encoder_name, in_channels=3, depth=5, weights=encoder_weights)
    fixed_encoder = ConvNextEncoderFix(base_encoder)
    decoder = UnetPlusPlusDecoder(
        encoder_channels=fixed_encoder.out_channels,
        decoder_channels=DECODER_CHANNELS,
        n_blocks=5,
    )
    seg_head = SegmentationHead(
        in_channels=DECODER_CHANNELS[-1], out_channels=1, activation=None, kernel_size=3
    )
    return UnetPlusPlusConvNeXt(fixed_encoder, decoder, seg_head)


# ---------------------------------------------------------------------------
# Loss and metrics
# ---------------------------------------------------------------------------
_POS_WEIGHT = 1.0 / POSITIVE_PIXEL_RATIO  # up-weight the rare positive class
_tversky_loss = smp.losses.TverskyLoss(mode="binary", alpha=0.3, beta=0.7, from_logits=True)
_bce_loss = smp.losses.SoftBCEWithLogitsLoss(pos_weight=torch.tensor([_POS_WEIGHT]))


def criterion(pred, target):
    """Composite ``0.3*BCE + 0.7*Tversky`` loss on raw logits.

    The fastai ``TensorImage`` / ``TensorMask`` subclasses are unwrapped to plain
    tensors first to avoid ``__torch_function__`` dispatch conflicts.
    """
    pred = pred.as_subclass(torch.Tensor).float()
    target = target.as_subclass(torch.Tensor).unsqueeze(1).float().to(pred.device)
    if _bce_loss.pos_weight is not None and _bce_loss.pos_weight.device != pred.device:
        _bce_loss.pos_weight = _bce_loss.pos_weight.to(pred.device)
    return 0.3 * _bce_loss(pred, target) + 0.7 * _tversky_loss(pred, target)


def dice_score_batch(preds, targs):
    """Mean Dice over a batch. ``preds``: logits (B,1,H,W); ``targs``: (B,H,W)."""
    preds = (torch.sigmoid(preds) > 0.5).float()
    targs = targs.to(preds.device).float().unsqueeze(1)
    intersection = (preds * targs).sum(dim=[1, 2, 3])
    union = preds.sum(dim=[1, 2, 3]) + targs.sum(dim=[1, 2, 3])
    return ((2.0 * intersection) / (union + 1e-8)).mean()


def iou_score_batch(preds, targs):
    """Mean IoU over a batch. ``preds``: logits (B,1,H,W); ``targs``: (B,H,W)."""
    preds = (torch.sigmoid(preds) > 0.5).float()
    targs = targs.to(preds.device).float().unsqueeze(1)
    intersection = (preds * targs).sum(dim=[1, 2, 3])
    union = preds.sum(dim=[1, 2, 3]) + targs.sum(dim=[1, 2, 3]) - intersection
    return (intersection / (union + 1e-8)).mean()


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_segmenter(model_name: str = "Segmentation_model", path_data: Path = PATH_DATA):
    """Train the segmenter with a pure-PyTorch loop and Dice-based early stopping.

    A pure-PyTorch loop is used (rather than fastai's ``fit``) because the
    per-parameter-group learning rates required by ConvNeXt do not map cleanly
    onto fastai's parameter splitter. The best checkpoint by validation Dice is
    restored and saved, and the per-epoch metrics are written to CSV.
    """
    hpc.set_seed()
    df_seg = pd.read_excel(path_data / "df_segmentation_training.xlsx")
    dls = hpc.load_seg_data(df_seg, BATCH_SIZE)

    model = create_model(ENCODER_NAME).to(DEVICE)
    optimizer = AdamW([
        {"params": model.encoder.parameters(), "lr": LR_ENCODER},
        {"params": model.decoder.parameters(), "lr": LR_DECODER},
        {"params": model.segmentation_head.parameters(), "lr": LR_DECODER},
    ], weight_decay=WEIGHT_DECAY)

    train_dl, valid_dl = dls.train, dls.valid
    scheduler = OneCycleLR(
        optimizer, max_lr=[LR_ENCODER, LR_DECODER, LR_DECODER],
        epochs=N_EPOCHS, steps_per_epoch=len(train_dl),
    )

    logs, best_dice, best_state, no_improve = [], -1.0, None, 0
    for epoch in range(N_EPOCHS):
        epoch_start = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        model.train()
        train_loss_sum = train_batches = 0
        for xb, yb in train_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            loss = criterion(model(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            train_loss_sum += loss.item()
            train_batches += 1

        model.eval()
        val_loss_sum = val_dice_sum = val_iou_sum = val_batches = 0
        with torch.no_grad():
            for xb, yb in valid_dl:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                preds = model(xb)
                val_loss_sum += criterion(preds, yb).item()
                val_dice_sum += dice_score_batch(preds, yb).item()
                val_iou_sum += iou_score_batch(preds, yb).item()
                val_batches += 1

        avg_dice = val_dice_sum / val_batches
        row = {
            "epoch": epoch,
            "train_loss": train_loss_sum / train_batches,
            "valid_loss": val_loss_sum / val_batches,
            "dice": avg_dice,
            "iou": val_iou_sum / val_batches,
            "epoch_time_sec": time.time() - epoch_start,
            "gpu_mem_MB": (torch.cuda.max_memory_allocated() / 1024**2 if torch.cuda.is_available() else 0.0),
        }
        logs.append(row)
        print(f"Epoch {epoch:3d} | train_loss: {row['train_loss']:.4f} "
              f"| val_loss: {row['valid_loss']:.4f} | dice: {row['dice']:.4f} "
              f"| iou: {row['iou']:.4f} | time: {row['epoch_time_sec']:.1f}s")

        # Track and early-stop on validation Dice.
        if avg_dice > best_dice + MIN_DELTA:
            best_dice = avg_dice
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= PATIENCE:
            print(f"Early stopping at epoch {epoch} (no improvement for {PATIENCE} epochs).")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(DEVICE)

    os.makedirs(PATH_MODELS, exist_ok=True)
    os.makedirs(PATH_RESULTS, exist_ok=True)
    weights_path = PATH_MODELS / f"{model_name}.pth"
    torch.save(model.state_dict(), weights_path)
    print(f"Best model saved to {weights_path} (best dice: {best_dice:.4f})")

    pl.DataFrame(logs).with_columns(model=pl.lit(model_name)).write_csv(
        PATH_RESULTS / f"df_metrics_{model_name}.csv"
    )
    return model, weights_path


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def _dice_score(pred, target):
    pred, target = pred.float(), target.float()
    intersection = (pred * target).sum(dim=(1, 2))
    union = pred.sum(dim=(1, 2)) + target.sum(dim=(1, 2))
    return ((2.0 * intersection) / (union + 1e-8)).mean()


def _iou_score(pred, target):
    pred, target = pred.float(), target.float()
    intersection = (pred * target).sum(dim=(1, 2))
    union = pred.sum(dim=(1, 2)) + target.sum(dim=(1, 2)) - intersection
    return (intersection / (union + 1e-8)).mean()


def evaluate_segmenter(weights_path, path_data: Path = PATH_DATA):
    """Evaluate the trained segmenter on the test set (Dice and IoU)."""
    df_test = pd.read_excel(path_data / "df_segmentation_test.xlsx")
    # ColSplitter needs at least one training row: prepend a duplicated dummy row as
    # "train" so that every real test image stays in the evaluated (valid) split.
    df_test["is_valid"] = True
    dummy = df_test.iloc[[0]].copy()
    dummy["is_valid"] = False
    df_test = pd.concat([dummy, df_test], ignore_index=True)
    dls_test = hpc.load_seg_data_test(df_test, BATCH_SIZE, shuffle=False)

    model = create_model(ENCODER_NAME, pretrained=False).to(DEVICE)
    model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
    model.eval()

    all_preds, all_masks = [], []
    with torch.no_grad():
        for xb, yb in dls_test.valid:
            preds = model(xb.to(DEVICE))
            all_preds.append((torch.sigmoid(preds) > 0.5).int().cpu())
            all_masks.append(yb.cpu())

    preds_bin = torch.cat(all_preds, dim=0)  # (N, 1, H, W)
    masks = torch.cat(all_masks, dim=0).unsqueeze(1)  # (N, 1, H, W)
    masks = T.Resize((256, 256), interpolation=T.InterpolationMode.NEAREST)(masks)
    masks = masks.squeeze(1).int()

    dice = _dice_score(preds_bin[:, 0], masks).item()
    iou = _iou_score(preds_bin[:, 0], masks).item()
    print(f"Test Dice: {dice:.4f} | Test IoU: {iou:.4f}")
    return dice, iou


def plot_training_curves(metrics_csv, metric: str = "dice"):
    """Plot a metric against the epoch for one or more logged training runs."""
    import plotly.express as px

    df = pl.read_csv(metrics_csv)
    fig = px.line(df, x="epoch", y=metric, color="model", title=f"{metric} by epoch")
    fig.show()
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--evaluate", metavar="WEIGHTS", type=Path, help="only evaluate this checkpoint")
    args = parser.parse_args()
    if args.evaluate:
        evaluate_segmenter(args.evaluate)
    else:
        _, weights = train_segmenter()
        evaluate_segmenter(weights)
