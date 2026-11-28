"""Integrated per-fragment cascade for blade-level TTP localisation.

This is the final pipeline (configuration A2 in the thesis): each of the eight
fragments of a blade is processed individually, then the fragments and their
masks are stitched into the reconstructed blade panorama and the defects are
boxed in red. In order:

1. load the fragments of one blade;
2. classify each whole fragment (Normal / TTP) with the exported classifier;
3. run the segmenter on each TTP fragment, producing a per-fragment mask;
4. reconstruct the panorama (trim to the bright blade pixels, Reinhard LAB
   colour matching, resize to a common height, feather the seams) while
   propagating each fragment's mask through the same geometric steps;
5. threshold the joined mask, extract connected components and draw a red
   rectangle around each defect candidate.

A filled-rectangle IoU against hand-made annotations is computed as the
pipeline-quality metric (:func:`compute_filled_iou`).

Usage::

    python src/pipeline.py --blade-dir data/blades/blade_1
    python src/pipeline.py --blade-dir data/blades/blade_1 \
        --annotations-dir data/blades/blade_1/real_annotations
"""

import argparse
import importlib
import os
import pathlib
import sys
import types
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

# ---------------------------------------------------------------------------
# Unpickling compatibility for the published classifier
# ---------------------------------------------------------------------------
# The classifier .pkl was exported when plum-dispatch exposed its submodules as
# ``plum.<X>``; plum-dispatch >= 2.5 moved them to ``plum._<X>``. Alias them so
# any pickled ``plum.<X>.<Class>`` reference still resolves.
for _name in ("function", "resolver", "method", "signature", "dispatcher", "parametric",
              "type", "alias", "autoreload", "bear", "overload", "promotion", "util"):
    if f"plum.{_name}" not in sys.modules:
        try:
            sys.modules[f"plum.{_name}"] = importlib.import_module(f"plum._{_name}")
        except ImportError:
            pass

import segmentation_models_pytorch as smp

# load_learner unpickles the exported classifier; any class it references at
# training time (custom head, helpers) must be importable in this namespace.
from fastai.vision.all import PILImage
from segmentation_models_pytorch.decoders.unetplusplus.decoder import UnetPlusPlusDecoder
from segmentation_models_pytorch.encoders import get_encoder

import classification
import helpers_mc as hpc  # noqa: F401  (required for unpickling the classifier)
from config import CLASSIFIER_PATH, PATH_BLADES, PATH_RESULTS, SEGMENTER_PATH

# The thesis classifier was trained in a notebook, so its head classes may be
# pickled as ``__main__.<Class>``. Expose them there as well.
_main = sys.modules["__main__"]
for _cls in (classification.CBAM, classification.ChannelAttention, classification.SpatialAttention):
    if not hasattr(_main, _cls.__name__):
        setattr(_main, _cls.__name__, _cls)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEG_INPUT = 256  # segmenter native input size (square)
TTP_THRESHOLD = 0.5  # classifier P(TTP) threshold
SEG_THRESHOLD = 0.5  # segmenter sigmoid threshold
MIN_DEFECT_AREA = 200  # minimum connected-component area (panorama pixels)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

_MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)


# ---------------------------------------------------------------------------
# 1. Load fragments
# ---------------------------------------------------------------------------
def load_fragments(img_dir):
    """Load the blade fragments as BGR arrays, ordered by their trailing index.

    File names must end in ``-<n>`` (e.g. ``..._No-1.png`` ... ``..._No-8.png``),
    ordered from blade root to tip.
    """
    paths = sorted(
        pathlib.Path(img_dir).glob("*.png"),
        key=lambda p: int(p.stem.rsplit("-", 1)[-1]),
    )
    fragments = []
    for p in paths:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Could not read {p}")
        fragments.append(bgr)
    return fragments


# ---------------------------------------------------------------------------
# 2. Classify each fragment
# ---------------------------------------------------------------------------
def classify_fragments(fragments, classifier_path=CLASSIFIER_PATH):
    """Return per-fragment P(TTP) and the boolean TTP decision.

    Each whole fragment is wrapped as a ``PILImage`` and passed through the
    classifier's ``test_dl``, which re-applies the exact item/batch transforms
    used at training (the ``Resize(224)`` and ImageNet normalisation).
    """
    learn = classification.load_exported_learner(classifier_path, cpu=(DEVICE == "cpu"))
    vocab = list(learn.dls.vocab)
    ttp_idx = vocab.index("TTP")

    items = [PILImage.create(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in fragments]
    preds, _ = learn.get_preds(dl=learn.dls.test_dl(items, bs=8))
    probs = preds[:, ttp_idx].numpy()
    is_ttp = probs >= TTP_THRESHOLD
    return probs, is_ttp


# ---------------------------------------------------------------------------
# 3. Segment each TTP fragment
# ---------------------------------------------------------------------------
def _patch_convnext_encoder(encoder):
    """Register the trained stem bridge so the published checkpoint loads cleanly."""
    encoder.stem_bridge = nn.Sequential(
        nn.Conv2d(3, 96, kernel_size=3, stride=2, padding=1, bias=True),
        nn.BatchNorm2d(96),
        nn.GELU(),
    )
    orig_forward = encoder.__class__.forward

    def patched_forward(self, x):
        feats = list(orig_forward(self, x))
        feats[1] = self.stem_bridge(x)
        return feats

    encoder.forward = types.MethodType(patched_forward, encoder)
    out_channels = list(encoder._out_channels)
    out_channels[1] = 96
    encoder._out_channels = out_channels
    return encoder


def load_segmenter(weights_path=SEGMENTER_PATH):
    """Rebuild the UNet++/ConvNeXt-Small segmenter and load the published weights."""
    encoder = get_encoder("tu-convnext_small", in_channels=3, depth=5, weights=None)
    _patch_convnext_encoder(encoder)

    model = smp.UnetPlusPlus(
        encoder_name="tu-convnext_small", encoder_weights=None,
        in_channels=3, classes=1, encoder_depth=5,
        decoder_channels=(256, 128, 64, 32, 16),
    )
    model.encoder = encoder
    model.decoder = UnetPlusPlusDecoder(
        encoder_channels=encoder.out_channels,
        decoder_channels=(256, 128, 64, 32, 16),
        n_blocks=5, center=False, attention_type=None,
    )

    state = torch.load(weights_path, map_location="cpu", weights_only=False)
    # Normalise checkpoint keys saved with a doubled ``encoder.encoder.`` prefix.
    if any(k.startswith("encoder.encoder.") for k in state):
        state = {k.replace("encoder.encoder.", "encoder.", 1): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    return model.eval().to(DEVICE)


def segment_fragment(model, bgr):
    """Return the TTP probability mask for a fragment at its native resolution."""
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (SEG_INPUT, SEG_INPUT), interpolation=cv2.INTER_LINEAR)
    x = torch.from_numpy(resized).to(DEVICE).float() / 255.0
    x = (x.permute(2, 0, 1).unsqueeze(0) - _MEAN) / _STD
    with torch.no_grad():
        prob = torch.sigmoid(model(x))[0, 0].cpu().numpy()
    return cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)


def segment_fragments(model, fragments, is_ttp):
    """Segment every TTP fragment; Normal fragments receive an all-zero mask."""
    masks = []
    for frag, ttp in zip(fragments, is_ttp):
        if ttp:
            masks.append(segment_fragment(model, frag))
        else:
            masks.append(np.zeros(frag.shape[:2], dtype=np.float32))
    return masks


# ---------------------------------------------------------------------------
# 4. Reconstruct the blade and join the masks
# ---------------------------------------------------------------------------
def _trim_blade_with_coords(bgr, pad=4):
    """Crop the fragment tightly around its bright (blade) pixels; return crop box."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mask = gray > 30
    if not mask.any():
        return bgr, (0, bgr.shape[0], 0, bgr.shape[1])
    ys, xs = np.where(mask)
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, bgr.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, bgr.shape[1])
    return bgr[y0:y1, x0:x1], (y0, y1, x0, x1)


def _match_color_stats(src, ref):
    """Reinhard mean/std colour transfer from ``src`` towards ``ref`` in LAB space."""
    src_lab = cv2.cvtColor(src, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref, cv2.COLOR_BGR2LAB).astype(np.float32)
    for c in range(3):
        sm, ss = src_lab[..., c].mean(), src_lab[..., c].std()
        rm, rs = ref_lab[..., c].mean(), ref_lab[..., c].std()
        if ss > 1e-3:
            src_lab[..., c] = (src_lab[..., c] - sm) * (rs / ss) + rm
    return cv2.cvtColor(np.clip(src_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def _feather_concat(images, overlap=32):
    """Concatenate images horizontally with linear alpha feathering at the seams."""
    H = images[0].shape[0]
    overlap = max(1, min(overlap, *(im.shape[1] - 1 for im in images)))
    total_w = sum(im.shape[1] for im in images) - overlap * (len(images) - 1)
    canvas = np.zeros((H, total_w, 3), dtype=np.float32)
    weight = np.zeros((H, total_w, 1), dtype=np.float32)
    x = 0
    for i, im in enumerate(images):
        w = im.shape[1]
        ramp = np.ones(w, dtype=np.float32)
        if i > 0:
            ramp[:overlap] = np.linspace(0.0, 1.0, overlap)
        if i < len(images) - 1:
            ramp[-overlap:] = np.linspace(1.0, 0.0, overlap)
        alpha = ramp[None, :, None]
        canvas[:, x:x + w] += im.astype(np.float32) * alpha
        weight[:, x:x + w] += alpha
        x += w - overlap
    canvas /= np.maximum(weight, 1e-6)
    return canvas.astype(np.uint8)


def _max_concat_masks(masks, overlap=32):
    """Lay masks out as in :func:`_feather_concat`, merging overlaps by pixel-wise max.

    A defect predicted in either of two overlapping fragments therefore wins.
    """
    H = masks[0].shape[0]
    overlap = max(1, min(overlap, *(m.shape[1] - 1 for m in masks)))
    total_w = sum(m.shape[1] for m in masks) - overlap * (len(masks) - 1)
    canvas = np.zeros((H, total_w), dtype=np.float32)
    x = 0
    for m in masks:
        w = m.shape[1]
        sub = canvas[:, x:x + w]
        np.maximum(sub, m, out=sub)
        x += w - overlap
    return canvas


def reconstruct_with_masks(fragments, frag_masks):
    """Stitch fragments into a panorama and join their masks in the same layout.

    Every geometric operation applied to a fragment (trim crop, resize to the
    common height) is mirrored on its mask; colour matching does not move pixels
    and so leaves the mask invariant.
    """
    trimmed, trimmed_masks = [], []
    for frag, mask in zip(fragments, frag_masks):
        bgr_t, (y0, y1, x0, x1) = _trim_blade_with_coords(frag)
        trimmed.append(bgr_t)
        trimmed_masks.append(mask[y0:y1, x0:x1])

    ref = trimmed[0]
    matched = [trimmed[0]] + [_match_color_stats(f, ref) for f in trimmed[1:]]

    H = max(t.shape[0] for t in matched)
    resized, resized_masks = [], []
    for t, mk in zip(matched, trimmed_masks):
        h, w = t.shape[:2]
        new_w = round(w * H / h)
        interp = cv2.INTER_AREA if h > H else cv2.INTER_LANCZOS4
        resized.append(cv2.resize(t, (new_w, H), interpolation=interp))
        resized_masks.append(cv2.resize(mk, (new_w, H), interpolation=cv2.INTER_LINEAR))

    return _feather_concat(resized, overlap=32), _max_concat_masks(resized_masks, overlap=32)


# ---------------------------------------------------------------------------
# 5. Annotate defects and score
# ---------------------------------------------------------------------------
def annotate(bgr, mask_prob):
    """Draw a red rectangle around each connected component above the area floor."""
    annotated = bgr.copy()
    binary = (mask_prob >= SEG_THRESHOLD).astype(np.uint8)
    if binary.sum() == 0:
        return annotated
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        if cv2.contourArea(cnt) < MIN_DEFECT_AREA:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 0, 255), 3)
    return annotated


def extract_filled_red_mask(img_bgr):
    """Return a binary mask of the filled interiors of the red annotation boxes."""
    red = cv2.inRange(img_bgr, np.array([0, 0, 200]), np.array([50, 50, 255]))
    filled = np.zeros(red.shape, dtype=np.uint8)
    contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(filled, (x, y), (x + w, y + h), 255, -1)
    return (filled > 0).astype(np.uint8)


def build_reference_panorama(blade_dir, annotations_dir):
    """Stitch the hand-annotated fragments into a panorama comparable to the prediction.

    ``annotations_dir`` holds copies of the TTP fragments with the inspector's red
    rectangles drawn on them, under the same file names as in ``blade_dir``;
    fragments without an annotated copy fall back to the clean image. Colour
    matching is skipped so the red annotations are preserved.
    """
    paths = sorted(pathlib.Path(blade_dir).glob("*.png"), key=lambda p: int(p.stem.rsplit("-", 1)[-1]))
    trimmed = []
    for p in paths:
        annotated_path = pathlib.Path(annotations_dir) / p.name
        src = annotated_path if annotated_path.exists() else p
        bgr = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Could not read {src}")
        trimmed.append(_trim_blade_with_coords(bgr)[0])

    H = max(t.shape[0] for t in trimmed)
    resized = []
    for t in trimmed:
        h, w = t.shape[:2]
        interp = cv2.INTER_AREA if h > H else cv2.INTER_LANCZOS4
        resized.append(cv2.resize(t, (round(w * H / h), H), interpolation=interp))
    return _feather_concat(resized, overlap=32)


def compute_filled_iou(pred_annotated, real_annotated):
    """Filled-rectangle IoU between the predicted and hand-made annotation boxes."""
    pred_mask = extract_filled_red_mask(pred_annotated)
    real_mask = extract_filled_red_mask(real_annotated)
    if pred_mask.shape != real_mask.shape:
        real_mask = cv2.resize(
            real_mask, (pred_mask.shape[1], pred_mask.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ).astype(np.uint8)
    intersection = np.logical_and(pred_mask, real_mask).sum()
    union = np.logical_or(pred_mask, real_mask).sum()
    return intersection / union if union > 0 else 0.0


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def run(blade_dir: Path, out_dir: Path = PATH_RESULTS / "pipeline",
        classifier_path: Path = CLASSIFIER_PATH, segmenter_path: Path = SEGMENTER_PATH,
        annotations_dir: Path | None = None, show: bool = True):
    """Run the full cascade on one blade and write the annotated outputs.

    If ``annotations_dir`` is given, the filled-rectangle IoU against the
    hand-made annotations (see :func:`build_reference_panorama`) is reported.
    """
    os.makedirs(out_dir, exist_ok=True)
    print(f"Device: {DEVICE}")

    fragments = load_fragments(blade_dir)
    print(f"Loaded {len(fragments)} fragments")

    probs, is_ttp = classify_fragments(fragments, classifier_path)
    for i, p in enumerate(probs, start=1):
        print(f"  Fragment No-{i}: P(TTP)={p:.3f} -> {'TTP' if p >= TTP_THRESHOLD else 'Normal'}")
    print(f"TTP fragments: {int(is_ttp.sum())}/{len(fragments)}")

    segmenter = load_segmenter(segmenter_path)
    frag_masks = segment_fragments(segmenter, fragments, is_ttp)

    pano, mask_prob = reconstruct_with_masks(fragments, frag_masks)
    print(f"Reconstruction: {pano.shape}")
    print(f"Mask coverage: {(mask_prob >= SEG_THRESHOLD).mean() * 100:.2f}%")

    annotated = annotate(pano, mask_prob)
    cv2.imwrite(str(Path(out_dir) / "reconstructed.png"), pano)
    cv2.imwrite(str(Path(out_dir) / "annotated_red_boxes.png"), annotated)
    print(f"Outputs written to {out_dir}")

    if annotations_dir is not None:
        real = build_reference_panorama(blade_dir, annotations_dir)
        cv2.imwrite(str(Path(out_dir) / "reference_annotations.png"), real)
        print(f"Filled-rectangle IoU vs annotations: {compute_filled_iou(annotated, real):.4f}")

    if show:
        plt.figure(figsize=(20, 3))
        plt.imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
        plt.title("Reconstructed blade with defect bounding boxes")
        plt.axis("off")
        plt.show()
    return annotated, mask_prob


def main():
    parser = argparse.ArgumentParser(description="Run the classifier + segmenter cascade on one blade.")
    parser.add_argument("--blade-dir", type=Path, default=PATH_BLADES / "blade_1",
                        help="folder with the ordered fragments of one blade")
    parser.add_argument("--out-dir", type=Path, default=PATH_RESULTS / "pipeline")
    parser.add_argument("--classifier", type=Path, default=CLASSIFIER_PATH)
    parser.add_argument("--segmenter", type=Path, default=SEGMENTER_PATH)
    parser.add_argument("--annotations-dir", type=Path, default=None,
                        help="folder with hand-annotated fragments (red boxes) to compute the filled-rectangle IoU")
    parser.add_argument("--no-show", action="store_true", help="do not open a matplotlib window")
    args = parser.parse_args()
    run(args.blade_dir, args.out_dir, args.classifier, args.segmenter, args.annotations_dir, show=not args.no_show)


if __name__ == "__main__":
    main()
