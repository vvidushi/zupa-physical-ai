"""The SFT dataset builder must emit clean, validated supervision."""
import json

from zupa.models.m3_hier import vlm_dataset
from zupa.models.m3_hier.dsl import parse_program


def _write_pairs(tmp_path, monkeypatch):
    """Point load_dsl_pairs at a temp dsl dir with two known pairs."""
    dsl_dir = tmp_path / "processed" / "dsl"
    dsl_dir.mkdir(parents=True)
    rows = [
        {"segment": "s1", "subgoals": [
            {"op": "grasp", "landmark": "corner_TL", "hand": "L"},
            {"op": "fold", "src": "corner_TL", "dst": "corner_BR"},
        ]},
        {"segment": "s2", "subgoals": [{"op": "smooth", "region": "garment"}]},
    ]
    (dsl_dir / "bifold.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    monkeypatch.setattr(vlm_dataset, "load_dsl_pairs",
                        lambda split: ((r["segment"], r["subgoals"]) for r in rows))


def test_build_examples_targets_are_valid_dsl(tmp_path, monkeypatch):
    _write_pairs(tmp_path, monkeypatch)
    examples = vlm_dataset.build_examples("train")
    assert len(examples) == 2
    for ex in examples:
        assert ex["prompt"] == vlm_dataset.PROMPT
        parse_program(ex["target"])  # every target must parse + validate
    assert examples[0]["target"].startswith("grasp(corner_TL, L); fold(")


def test_frames_hook_attaches_frames(tmp_path, monkeypatch):
    _write_pairs(tmp_path, monkeypatch)
    examples = vlm_dataset.build_examples("train", frames_for=lambda seg: [f"frame_of_{seg}"])
    assert examples[0]["frames"] == ["frame_of_s1"]


def test_write_sft_jsonl_drops_frames(tmp_path, monkeypatch):
    _write_pairs(tmp_path, monkeypatch)
    examples = vlm_dataset.build_examples("train", frames_for=lambda seg: ["x"])
    out = vlm_dataset.write_sft_jsonl(examples, tmp_path / "sft.jsonl")
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert all("frames" not in r for r in rows)
    assert {r["segment"] for r in rows} == {"s1", "s2"}
