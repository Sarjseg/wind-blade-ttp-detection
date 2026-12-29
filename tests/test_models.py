"""Model construction and checkpoint compatibility, on CPU and without pretrained weights."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from fastai.vision.learner import create_timm_model

import classification
import classifier_model
import pipeline
import segmenter_model

SRC = Path(__file__).resolve().parents[1] / "src"


def test_classifier_head_output_shape():
    head = classifier_model.build_classifier_head().eval()
    with torch.no_grad():
        out = head(torch.randn(2, classifier_model.NUM_FEATURES, 7, 7))
    assert out.shape == (2, 2)


def test_classifier_checkpoint_from_training_loads_and_predicts(tmp_path):
    """Weights of the network fastai trains load strictly into classifier_model and give the same output."""
    torch.manual_seed(0)
    trained, _ = create_timm_model(
        classification.BACKBONE, 2, pretrained=False, custom_head=classifier_model.build_classifier_head()
    )
    path = tmp_path / "clf.pth"
    torch.save(trained.state_dict(), path)

    loaded = classifier_model.load_classifier(path, device="cpu")
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(trained.eval()(x), loaded(x), atol=1e-5)

    rgb = np.random.default_rng(0).integers(0, 256, (90, 140, 3), dtype=np.uint8)
    assert 0.0 <= classifier_model.predict(loaded, rgb) <= 1.0


def test_classifier_preprocess_crops_the_centre():
    rgb = np.zeros((100, 300, 3), dtype=np.uint8)
    rgb[:, 100:200] = 255  # only the centred square is white
    x = classifier_model.preprocess(rgb)
    white = (1 - torch.tensor(classifier_model.IMAGENET_MEAN)) / torch.tensor(classifier_model.IMAGENET_STD)
    assert x.shape == (1, 3, 224, 224)
    assert torch.allclose(x, white.view(1, 3, 1, 1).expand_as(x), atol=1e-5)


def test_segmenter_output_shape():
    model = segmenter_model.create_model(pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.randn(1, 3, 64, 64))
    assert out.shape == (1, 1, 64, 64)


@pytest.mark.parametrize("module", ["classifier_model", "segmenter_model", "pipeline"])
def test_inference_does_not_need_fastai(module):
    """Inference must not pull in fastai or the training code."""
    code = (
        f"import sys; sys.path.insert(0, {str(SRC)!r}); import {module}; "
        "bad = [m for m in ('fastai', 'classification', 'segmentation', 'helpers_mc') if m in sys.modules]; "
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
