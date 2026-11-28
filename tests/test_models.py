"""Model construction and checkpoint compatibility, on CPU and without pretrained weights."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import classification
import pipeline
import segmenter_model

SRC = Path(__file__).resolve().parents[1] / "src"


def test_classifier_head_output_shape():
    head = classification.build_classifier_head().eval()
    with torch.no_grad():
        out = head(torch.randn(2, classification.NUM_FEATURES, 7, 7))
    assert out.shape == (2, 2)


def test_segmenter_output_shape():
    model = segmenter_model.create_model(pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.randn(1, 3, 64, 64))
    assert out.shape == (1, 1, 64, 64)


def test_segmenter_is_standalone():
    """segmenter_model must not pull in fastai or the classifier, so it can be reused on its own."""
    code = (
        f"import sys; sys.path.insert(0, {str(SRC)!r}); import segmenter_model; "
        "bad = [m for m in ('fastai', 'classification', 'helpers_mc', 'pipeline') if m in sys.modules]; "
        "assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_checkpoint_roundtrip_and_predict(tmp_path):
    """A checkpoint saved by segmentation.py loads strictly, and predict() returns a native-size mask."""
    torch.manual_seed(0)
    model = segmenter_model.create_model(pretrained=False).eval()
    path = tmp_path / "seg.pth"
    torch.save(model.state_dict(), path)

    loaded = pipeline.load_segmenter(path).cpu()
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(model(x), loaded(x), atol=1e-5)

    rgb = np.random.default_rng(0).integers(0, 256, (90, 140, 3), dtype=np.uint8)
    prob = segmenter_model.predict(loaded, rgb)
    assert prob.shape == (90, 140) and prob.dtype == np.float32
    assert 0.0 <= prob.min() and prob.max() <= 1.0
