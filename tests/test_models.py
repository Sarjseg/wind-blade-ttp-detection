"""Model construction and checkpoint compatibility, on CPU and without pretrained weights."""

import torch

import classification
import pipeline
import segmentation


def test_classifier_head_output_shape():
    head = classification.build_classifier_head().eval()
    with torch.no_grad():
        out = head(torch.randn(2, classification.NUM_FEATURES, 7, 7))
    assert out.shape == (2, 2)


def test_segmenter_output_shape():
    model = segmentation.create_model(pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.randn(1, 3, 64, 64))
    assert out.shape == (1, 1, 64, 64)


def test_trained_checkpoint_loads_into_pipeline(tmp_path):
    """A checkpoint saved by segmentation.py must load strictly into pipeline.load_segmenter()."""
    torch.manual_seed(0)
    model = segmentation.create_model(pretrained=False).eval()
    path = tmp_path / "seg.pth"
    torch.save(model.state_dict(), path)

    loaded = pipeline.load_segmenter(path).cpu()
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(model(x), loaded(x), atol=1e-5)
