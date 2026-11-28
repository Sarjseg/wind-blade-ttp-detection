"""Panorama reconstruction, annotation and filled-rectangle IoU on synthetic fragments."""

import cv2
import numpy as np

import pipeline


def _fragment(h=120, w=200, value=150):
    """A grey 'blade' on a black background, like a trimmed thermogram."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[10:-10, 10:-10] = value
    return img


def test_reconstruct_keeps_masks_aligned():
    fragments = [_fragment(value=v) for v in (120, 150, 180)]
    masks = [np.zeros(f.shape[:2], dtype=np.float32) for f in fragments]
    masks[1][40:80, 60:140] = 1.0  # one defect in the middle fragment

    panorama, mask = pipeline.reconstruct_with_masks(fragments, masks)

    assert panorama.shape[:2] == mask.shape
    assert panorama.shape[1] > fragments[0].shape[1] * 2  # three fragments laid side by side
    assert 0 < (mask >= 0.5).sum() < mask.size


def test_annotate_and_filled_iou():
    panorama = np.full((200, 400, 3), 100, dtype=np.uint8)
    mask = np.zeros(panorama.shape[:2], dtype=np.float32)
    mask[50:120, 100:250] = 1.0
    mask[0:5, 0:5] = 1.0  # below MIN_DEFECT_AREA, must be ignored

    annotated = pipeline.annotate(panorama, mask)
    boxes = pipeline.extract_filled_red_mask(annotated)
    n_boxes, _ = cv2.connectedComponents(boxes)
    assert n_boxes - 1 == 1

    assert pipeline.compute_filled_iou(annotated, annotated) == 1.0
    assert pipeline.compute_filled_iou(annotated, panorama) == 0.0


def test_empty_mask_draws_nothing():
    panorama = np.full((100, 100, 3), 100, dtype=np.uint8)
    annotated = pipeline.annotate(panorama, np.zeros((100, 100), dtype=np.float32))
    assert np.array_equal(annotated, panorama)
