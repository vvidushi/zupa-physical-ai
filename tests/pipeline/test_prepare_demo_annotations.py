import json

import numpy as np
import pandas as pd
import pytest
from test_load_demo import _make_fake_release
from warehouse_design.prepare_demo_annotations import hand_jump_flags, hand_tracks, prepare


def test_jump_flags_report_destination_indices_and_ignore_exact_threshold():
    left = np.array([[0., 0, 0], [.25, 0, 0], [.5, .25, 0]])
    right = np.zeros_like(left)
    flags = hand_jump_flags({"left_pos": left, "right_pos": right})
    np.testing.assert_array_equal(flags["left_jump_indices"], [2])
    assert flags["right_jump_indices"].size == 0
    assert not flags["hand_qc_passed"].item()


def test_tracker_conversion_preserves_samples_and_gripper_events(tmp_path):
    rows = []
    for t, grip in [(1000000000, 0), (1010000000, 1), (1020000000, 0)]:
        rows.append({"time": t, "left_pos": "{'x': 1, 'y': 2, 'z': 3}",
                     "right_pos": "{'x': 0, 'y': 0, 'z': 0}",
                     "left_ori": "{'x': 0, 'y': 0, 'z': 0, 'w': 1}",
                     "right_ori": "{'x': 0, 'y': 0, 'z': 0, 'w': 1}",
                     "left_gripper": grip, "right_gripper": 0})
    path = tmp_path / "track.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    out = hand_tracks(path, {"left": np.array([0.1, 0, 0]), "right": np.zeros(3)})
    np.testing.assert_allclose(out["t"], [0, 0.01, 0.02])
    np.testing.assert_allclose(out["left_pos"][0], [1.1, 2, 3])
    np.testing.assert_array_equal(out["left_gripper"], [0, 1, 0])


def test_landmarks_only_match_development_take_and_keep_visibility(tmp_path):
    release = _make_fake_release(tmp_path)
    data = {"sstshirt_01": {"usable": True, "landmarks_world": {"collar": [1, 2, 3]},
                            "visible": {"collar": False}},
            "other": {"usable": True}, "bad": {"usable": False}}
    source = tmp_path / "landmarks.json"
    source.write_text(json.dumps(data))
    output = tmp_path / "overlay"
    result = prepare(release, output, landmarks=source)
    assert result["unmatched"] == ["other"]
    assert result["unusable"] == ["bad"]
    item = json.loads((output / "landmarks/ep_fnf_0000.json").read_text())
    assert item["collar"] == {"xyz": [1, 2, 3], "visible": False}
    with pytest.raises(ValueError):
        prepare(release, release / "annotations", landmarks=source)
