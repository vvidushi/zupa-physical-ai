"""Build Qwen2.5-VL + LoRA supervision from the BiFold DSL pairs. §4.3.3.

Each training example teaches the VLM one mapping: *demo segment -> canonical
DSL text*. The target is ``DSLProgram.to_text()`` (deterministic), and every
target is round-tripped through ``parse_program`` + ``validate`` before it is
allowed into the dataset — clean supervision only, no silently-broken labels.

Frames: the vision half needs the actual video frames for each ``segment``.
That depends on the BiFold video export + ``load_demo`` (Phase 2), so
``frames_for`` is a seam left to wire when the frames land. Text-only SFT (the
prompt below with no image) is the fallback used to validate the plumbing.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from zupa.interfaces.constants import LANDMARK_NAMES
from zupa.interfaces.loaders import load_dsl_pairs
from zupa.models.m3_hier.dsl import DSLProgram, parse_program

# The instruction the VLM is conditioned on. It names the output space (the four
# operators + the frozen landmark vocabulary) so emission stays in-grammar.
PROMPT = (
    "You are a garment-folding planner. Watch the demonstration and output the "
    "folding procedure as a DSL program, nothing else.\n"
    "Operators: grasp(landmark, hand); fold(src -> dst); smooth(region); "
    "release(hand). hand is L or R. region is a landmark or 'garment'.\n"
    f"Valid landmarks: {', '.join(LANDMARK_NAMES)}. "
    "dst may also be a fold line like fold_line_0.\n"
    "Separate steps with '; '."
)

FramesFn = Callable[[Any], list]  # segment -> list of frames (images)


def build_examples(
    split: str = "train",
    frames_for: FramesFn | None = None,
) -> list[dict]:
    """Build SFT examples from the DSL pairs. Validates every target.

    Returns dicts: {segment, prompt, target, frames?}. ``frames`` is attached
    only when ``frames_for`` is supplied (the vision channel); otherwise the
    example is text-only.
    """
    examples: list[dict] = []
    for segment, subgoals in load_dsl_pairs(split):
        program = DSLProgram.from_dicts(subgoals)
        target = program.to_text()
        # Supervision must be clean: the target has to parse back and validate.
        parse_program(target)
        ex: dict = {"segment": segment, "prompt": PROMPT, "target": target}
        if frames_for is not None:
            ex["frames"] = frames_for(segment)
        examples.append(ex)
    return examples


def write_sft_jsonl(examples: list[dict], out_path: Path) -> Path:
    """Write examples as JSONL (frames dropped; they are loaded at train time)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for ex in examples:
            row = {k: v for k, v in ex.items() if k != "frames"}
            f.write(json.dumps(row) + "\n")
    return out_path


__all__ = ["PROMPT", "build_examples", "write_sft_jsonl"]
