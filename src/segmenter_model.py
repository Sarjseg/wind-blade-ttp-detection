"""Standalone TTP segmenter: model definition, weight loading and inference.

UNet++ decoder over a timm ConvNeXt-Small encoder, as trained in the thesis.
This module only depends on ``torch``, ``segmentation_models_pytorch``,
``numpy`` and ``opencv``. It imports neither fastai nor the classifier, so it can
be copied into another project, or imported on its own, to reuse the segmenter.

ConvNeXt as exposed by timm reports ``out_channels = [3, 0, 96, 192, 384, 768]``;
the 0-channel entry at the 1/2-resolution stage breaks the UNet++ decoder, which
expects a feature map there. :class:`ConvNextEncoderFix` repairs this by adding a
small learned *stem bridge* that synthesises the missing 96-channel,
half-resolution feature map directly from the input image.

Example::

    import cv2
    from segmenter_model import load_segmenter, predict

    model = load_segmenter("models/Segmentation_model.pth")
    rgb = cv2.cvtColor(cv2.imread("fragment.png"), cv2.COLOR_BGR2RGB)
    prob = predict(model, rgb)      # (H, W) float32 P(TTP) per pixel
    mask = prob >= 0.5
"""

from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
from segmentation_models_pytorch.base import SegmentationHead
from segmentation_models_pytorch.decoders.unetplusplus.decoder import UnetPlusPlusDecoder
from torch import nn

ENCODER_NAME = "tu-convnext_small"
DECODER_CHANNELS = (256, 128, 64, 32, 16)
INPUT_SIZE = 256  # the model is trained on fragments squashed to 256 x 256
THRESHOLD = 0.5  # sigmoid threshold for a TTP pixel
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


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
        features = list(self.encoder(x))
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


def create_model(encoder_name: str = ENCODER_NAME, pretrained: bool = True) -> UnetPlusPlusConvNeXt:
    """Build the UNet++ / ConvNeXt-Small segmenter.

    ``pretrained=True`` downloads the ImageNet encoder weights (for training);
    use ``pretrained=False`` when the trained checkpoint is loaded afterwards.
    """
    encoder_weights = "imagenet" if pretrained else None
    base_encoder = smp.encoders.get_encoder(encoder_name, in_channels=3, depth=5, weights=encoder_weights)
    fixed_encoder = ConvNextEncoderFix(base_encoder)
    decoder = UnetPlusPlusDecoder(
        encoder_channels=fixed_encoder.out_channels,
        decoder_channels=DECODER_CHANNELS,
        n_blocks=5,
    )
    seg_head = SegmentationHead(in_channels=DECODER_CHANNELS[-1], out_channels=1, activation=None, kernel_size=3)
    return UnetPlusPlusConvNeXt(fixed_encoder, decoder, seg_head)


def load_segmenter(weights_path: str | Path, device: str | None = None) -> UnetPlusPlusConvNeXt:
    """Build the segmenter, load a trained ``state_dict`` strictly and set eval mode."""
    model = create_model(pretrained=False)
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval().to(device or default_device())


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
def preprocess(rgb: np.ndarray, device: str | torch.device = "cpu") -> torch.Tensor:
    """RGB uint8 ``(H, W, 3)`` image -> normalised ``(1, 3, 256, 256)`` tensor."""
    resized = cv2.resize(rgb, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
    x = torch.from_numpy(resized).to(device).float() / 255.0
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    return (x.permute(2, 0, 1).unsqueeze(0) - mean) / std


@torch.no_grad()
def predict(model: nn.Module, rgb: np.ndarray) -> np.ndarray:
    """Return the per-pixel TTP probability of one fragment at its native size.

    ``rgb`` is an RGB uint8 array ``(H, W, 3)``, rendered as in KI-VISIR (keep the
    temperature legend strip). The result is a float32 ``(H, W)`` array in [0, 1];
    threshold it at :data:`THRESHOLD` for a binary mask.
    """
    h, w = rgb.shape[:2]
    device = next(model.parameters()).device
    prob = torch.sigmoid(model(preprocess(rgb, device)))[0, 0].cpu().numpy()
    return cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
