import numpy as np
import pytest

from zupa.interfaces.constants import LANDMARK_NAMES
from zupa.perception import detect_landmarks, perceive, segment_garment


def _rectangle_mask() -> np.ndarray:
    mask = np.zeros((20, 30), dtype=np.uint8)
    mask[4:16, 6:24] = 255
    return mask


def test_segment_garment_finds_contrasting_cloth_and_returns_binary_uint8():
    rgb = np.full((40, 50, 3), 220, dtype=np.uint8)
    rgb[10:30, 15:35] = (70, 35, 20)

    mask = segment_garment(rgb)

    assert mask.dtype == np.uint8
    assert set(np.unique(mask)) <= {0, 255}
    assert mask[20, 25] == 255
    assert mask[2, 2] == 0


def test_segment_garment_rejects_empty_images():
    with pytest.raises(ValueError, match="non-empty"):
        segment_garment(np.empty((0, 10, 3), dtype=np.uint8))


def test_detect_landmarks_returns_frozen_vocabulary_with_visibility_confidence():
    landmarks = detect_landmarks(_rectangle_mask())

    assert set(landmarks) == set(LANDMARK_NAMES)
    assert len(landmarks) == 12
    assert all(landmark.visible for landmark in landmarks.values())
    assert all(landmark.confidence == 1.0 for landmark in landmarks.values())
    assert all(landmark.uv.shape == (2,) for landmark in landmarks.values())
    assert all(landmark.xyz.shape == (3,) for landmark in landmarks.values())


def test_empty_mask_marks_all_landmarks_invisible_with_zero_confidence():
    landmarks = detect_landmarks(np.zeros((20, 30), dtype=np.uint8))

    assert set(landmarks) == set(LANDMARK_NAMES)
    assert all(not landmark.visible for landmark in landmarks.values())
    assert all(landmark.confidence == 0.0 for landmark in landmarks.values())


def test_depth_backprojection_applies_intrinsics_and_camera_transform():
    mask = _rectangle_mask()
    depth = np.full(mask.shape, 2.0, dtype=np.float32)
    cam_K = np.array(
        [[2.0, 0.0, 10.0], [0.0, 4.0, 8.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    cam_T = np.eye(4, dtype=np.float32)
    cam_T[:3, 3] = (1.0, 2.0, 3.0)

    landmark = detect_landmarks(mask, depth, cam_K, cam_T)["collar"]

    np.testing.assert_allclose(landmark.uv, [14.5, 5.76], atol=1e-5)
    np.testing.assert_allclose(landmark.xyz, [5.5, 0.88, 5.0], atol=1e-5)
    assert landmark.visible
    assert landmark.confidence == 1.0


def test_detect_landmarks_rejects_depth_shape_mismatch():
    with pytest.raises(ValueError, match="matching mask"):
        detect_landmarks(_rectangle_mask(), np.ones((10, 10), dtype=np.float32))


def test_detect_landmarks_rejects_invalid_camera_calibration():
    with pytest.raises(ValueError, match="non-zero focal lengths"):
        detect_landmarks(_rectangle_mask(), cam_K=np.zeros((3, 3)))

    with pytest.raises(ValueError, match=r"finite \(4, 4\) matrix"):
        detect_landmarks(_rectangle_mask(), cam_T=np.eye(3))


def test_perceive_clips_float_rgb_before_uint8_conversion():
    rgb = np.empty((40, 50, 3), dtype=np.float32)
    rgb[:] = (260.0, -4.0, 128.0)
    rgb[10:30, 15:35] = (70.0, 35.0, 20.0)
    clipped_rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    obs = perceive(rgb)
    expected = perceive(clipped_rgb)

    np.testing.assert_array_equal(obs.rgb["cam_front"], clipped_rgb)
    np.testing.assert_array_equal(obs.garment_mask, expected.garment_mask)
