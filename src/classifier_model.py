"""Standalone TTP classifier: model definition, weight loading and inference.

ConvNeXt-Base backbone with a channel-attention head, as trained in the thesis.
This module only depends on ``torch``, ``timm``, ``numpy`` and ``pillow``. It does
not import fastai, so the trained weights load on any supported Python version.

The layer layout (and so the ``state_dict`` keys) matches the network that
:func:`classification.build_learner` trains, and :func:`preprocess` reproduces the
transforms fastai applies at validation time.

Example::

    import cv2
    from classifier_model import load_classifier, predict

    model = load_classifier("models/Classification_model.pth")
    rgb = cv2.cvtColor(cv2.imread("fragment.png"), cv2.COLOR_BGR2RGB)
    is_ttp = predict(model, rgb) >= 0.5
"""

from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from torch import nn

BACKBONE = "convnext_base.fb_in22k_ft_in1k"
NUM_FEATURES = 1024  # ConvNeXt-Base feature width
CLASSES = ("Normal", "TTP")  # order of the output logits
INPUT_SIZE = 224
THRESHOLD = 0.5  # P(TTP) threshold
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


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


class CBAM(nn.Module):
    """CBAM block restricted to its channel branch, with a residual connection.

    The spatial branch is omitted: on single-channel thermal textures the
    channel re-weighting alone gave the best validation behaviour.
    """

    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.ca = ChannelAttention(in_planes, ratio)

    def forward(self, x):
        return x * self.ca(x) + x  # attention-modulated features + identity


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class ConcatPool2d(nn.Module):
    """Concatenate global max- and average-pooled features, in that order."""

    def forward(self, x):
        return torch.cat([x.amax((2, 3), keepdim=True), x.mean((2, 3), keepdim=True)], dim=1)


class ConvNeXtBody(nn.Module):
    """timm ConvNeXt returning its last 2-D feature map (no pooling, no classifier)."""

    def __init__(self, backbone: str = BACKBONE, pretrained: bool = False):
        super().__init__()
        self.model = timm.create_model(backbone, pretrained=pretrained, num_classes=0)

    def forward(self, x):
        return self.model.forward_features(x)


def build_classifier_head(num_features: int = NUM_FEATURES) -> nn.Sequential:
    """Build the custom classification head.

    Channel attention is applied first, while the 2-D feature map is still
    available, before the usual pool / flatten / bottleneck / classifier stack.
    """
    return nn.Sequential(
        CBAM(num_features),  # 1. attention (spatial map still present)
        ConcatPool2d(),  # 2. max+avg pool -> 2 * num_features
        nn.Flatten(),
        nn.BatchNorm1d(num_features * 2),
        nn.Dropout(0.35),
        nn.Linear(num_features * 2, 512),  # 3. bottleneck
        nn.ReLU(inplace=True),
        nn.BatchNorm1d(512),
        nn.Dropout(0.5),
        nn.Linear(512, len(CLASSES)),  # 4. binary classifier
    )


def create_model(pretrained: bool = False) -> nn.Sequential:
    """Build the classifier; ``pretrained`` downloads the ImageNet backbone weights."""
    return nn.Sequential(ConvNeXtBody(pretrained=pretrained), build_classifier_head())


def load_classifier(weights_path: str | Path, device: str | None = None) -> nn.Sequential:
    """Build the classifier, load a trained ``state_dict`` strictly and set eval mode."""
    model = create_model(pretrained=False)
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval().to(device or default_device())


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
def preprocess(rgb: np.ndarray, device: str | torch.device = "cpu") -> torch.Tensor:
    """RGB uint8 ``(H, W, 3)`` image -> normalised ``(1, 3, 224, 224)`` tensor.

    Same as fastai's ``Resize(224)`` at validation time: the largest centred
    square is cropped and resized with Pillow's bilinear filter.
    """
    h, w = rgb.shape[:2]
    side = min(h, w)
    x0, y0 = (w - side) // 2, (h - side) // 2
    image = Image.fromarray(rgb).crop((x0, y0, x0 + side, y0 + side))
    image = image.resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR)
    x = torch.from_numpy(np.array(image)).to(device).float() / 255.0
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    return (x.permute(2, 0, 1).unsqueeze(0) - mean) / std


@torch.no_grad()
def predict(model: nn.Module, rgb: np.ndarray) -> float:
    """Return P(TTP) for one fragment.

    ``rgb`` is an RGB uint8 array ``(H, W, 3)``, rendered as in KI-VISIR (keep the
    temperature legend strip). Threshold the result at :data:`THRESHOLD`.
    """
    device = next(model.parameters()).device
    probs = torch.softmax(model(preprocess(rgb, device)), dim=1)
    return float(probs[0, CLASSES.index("TTP")])
