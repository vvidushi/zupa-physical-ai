import json

from zupa.data.flatnfold import (
    canonical_landmark,
    load_flatnfold,
    normalize_record,
)
from zupa.interfaces.constants import LANDMARK_NAMES


def test_canonical_landmark_aliases_and_passthrough():
    assert canonical_landmark("top_left") == "corner_TL"
    assert canonical_landmark("Left Shoulder") == "shoulder_L"
    assert canonical_landmark("collar") == "collar"  # already canonical
    assert canonical_landmark("corner_TR") == "corner_TR"
    assert canonical_landmark("mystery_tag") is None


def test_every_alias_targets_a_real_landmark():
    from zupa.data.flatnfold import LANDMARK_ALIASES
    for target in LANDMARK_ALIASES.values():
        assert target in LANDMARK_NAMES


def test_normalize_handles_list_and_dict_grasps():
    list_rec = normalize_record({"category": "tshirt", "grasps": [
        {"name": "top_left", "xyz": [-0.3, 0.4, 0.0]},
        {"name": "collar", "position": [0.0, 0.4, 0.0]},
    ]})
    assert list_rec["landmarks"]["corner_TL"] == [-0.3, 0.4, 0.0]
    assert list_rec["landmarks"]["collar"] == [0.0, 0.4, 0.0]

    dict_rec = normalize_record({"grasps": {"bottom_right": [0.3, -0.4, 0.0]}})
    assert dict_rec["landmarks"]["corner_BR"] == [0.3, -0.4, 0.0]


def test_unmapped_points_are_reported_not_dropped():
    rec = normalize_record({"grasps": [{"name": "mystery", "xyz": [0, 0, 0]}]})
    assert rec["landmarks"] == {}
    assert rec["unmapped"] == ["mystery"]


def test_load_flatnfold_stats(tmp_path):
    recs = [
        {"category": "tshirt", "grasps": [{"name": "top_left", "xyz": [-0.3, 0.4, 0]}]},
        {"category": "towel", "grasps": [{"name": "nope", "xyz": [0, 0, 0]}]},
    ]
    p = tmp_path / "ann.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in recs))
    _records, stats = load_flatnfold(p)
    assert stats["total"] == 2
    assert stats["mapped"] == 1
    assert stats["unmapped"] == 1
    assert stats["map_rate"] == 0.5


def test_2d_points_default_z_zero():
    rec = normalize_record({"grasps": [{"name": "center", "xyz": [0.1, 0.2]}]})
    assert rec["landmarks"]["centerline"] == [0.1, 0.2, 0.0]
