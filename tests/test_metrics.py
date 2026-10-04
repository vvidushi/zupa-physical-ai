import numpy as np

from zupa.eval.metrics import mask_iou


def test_iou_identical():
    m = np.zeros((10, 10), dtype=np.uint8)
    m[2:8, 2:8] = 1
    assert mask_iou(m, m) == 1.0


def test_iou_disjoint():
    a = np.zeros((10, 10), dtype=np.uint8); a[0:3, 0:3] = 1
    b = np.zeros((10, 10), dtype=np.uint8); b[7:10, 7:10] = 1
    assert mask_iou(a, b) == 0.0


def test_iou_empty_is_zero_not_nan():
    z = np.zeros((10, 10), dtype=np.uint8)
    assert mask_iou(z, z) == 0.0
