"""The BiFold adapter must absorb the real-release shapes without hard-coding one."""
import json

from zupa.models.m3_hier.bifold import load_bifold, normalize_record


def test_autodetect_common_fields():
    rec = {"id": "clip7", "instruction": "Grasp the collar."}
    out = normalize_record(rec, 0)
    assert out["segment"] == "clip7"
    assert out["sentence"] == "Grasp the collar."


def test_list_of_steps_is_joined_with_then():
    rec = {"video_id": "v1", "instructions": ["Grasp the collar", "fold it over"]}
    out = normalize_record(rec, 0)
    assert out["sentence"] == "Grasp the collar then fold it over"


def test_dotted_field_override():
    rec = {"clip_id": "c3", "language": {"instruction": "Smooth the garment."}}
    out = normalize_record(rec, 0, text_field="language.instruction", segment_field="clip_id")
    assert out["segment"] == "c3" and out["sentence"] == "Smooth the garment."


def test_frame_bounds_qualify_segment():
    rec = {"video": "v9", "start_frame": 10, "end_frame": 40, "text": "Fold the collar."}
    assert normalize_record(rec, 0)["segment"] == "v9:10-40"


def test_no_text_returns_none():
    assert normalize_record({"id": "x", "foo": 1}, 0) is None


def test_load_jsonl(tmp_path):
    p = tmp_path / "ann.jsonl"
    p.write_text(
        json.dumps({"id": "a", "sentence": "Grasp the collar."}) + "\n" +
        json.dumps({"id": "b", "foo": 1}) + "\n"  # no text -> skipped
    )
    recs, skipped = load_bifold(p)
    assert len(recs) == 1 and skipped == 1


def test_load_json_wrapped_list(tmp_path):
    p = tmp_path / "ann.json"
    p.write_text(json.dumps({"annotations": [
        {"id": "a", "text": "Smooth the garment."},
        {"id": "b", "text": "Release."},
    ]}))
    recs, skipped = load_bifold(p)
    assert len(recs) == 2 and skipped == 0


def test_load_directory(tmp_path):
    (tmp_path / "1.json").write_text(json.dumps([{"id": "a", "caption": "Grasp the hem."}]))
    (tmp_path / "2.jsonl").write_text(json.dumps({"id": "b", "command": "Release."}))
    recs, _ = load_bifold(tmp_path)
    assert {r["segment"] for r in recs} == {"a", "b"}
