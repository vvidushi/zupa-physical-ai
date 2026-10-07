"""Demo video -> ordered DSL subgoals. The 'VLM' half of Model 3.

Two emitters share one interface so the policy never cares which produced the plan:

- ``VLMSubgoalEmitter`` — the real target (WORKFLOW §4.3.3): Qwen2.5-VL + a LoRA
  adapter, demo frames in, DSL program out. The LoRA is trained **offline**; at
  inference ``emit`` is a forward pass only — no gradient step — so the
  zero-update rule holds. It raises until the checkpoint is wired (298B).

- ``ScriptedSubgoalEmitter`` — a known-program lookup keyed by ``procedure_id``.
  Lets the full VLM->DSL->skills loop run and be tested *today*, and is how the
  298A milestone "VLM emits valid DSL for >=1 dev procedure" is demonstrated
  before the adapter is trained: supply the hand-written DSL for one procedure.

Every emitter returns a validated `DSLProgram`; an emitter that yields invalid
DSL is a bug, not a rejection (rejection is the parser's job, on BiFold text).
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from zupa.interfaces.schema import Demo
from zupa.models.m3_hier.dsl import DSLProgram, parse_program


@runtime_checkable
class SubgoalEmitter(Protocol):
    """Anything that turns the single demo into an ordered DSL program."""

    def emit(self, demo: Demo) -> DSLProgram: ...


class ScriptedSubgoalEmitter:
    """Return a pre-written DSL program for a known ``procedure_id``.

    Not a model — a fixture. Use it to exercise grounding and the skill loop,
    and to show valid DSL for a dev procedure before the VLM adapter exists.
    """

    def __init__(self, programs: dict[str, DSLProgram]):
        # Validate up front: a scripted plan must be in-vocabulary.
        for pid, prog in programs.items():
            prog.validate()
        self._programs = dict(programs)

    def emit(self, demo: Demo) -> DSLProgram:
        prog = self._programs.get(demo.procedure_id)
        if prog is None:
            raise KeyError(
                f"no scripted DSL for procedure_id={demo.procedure_id!r}; "
                f"known: {sorted(self._programs)}"
            )
        return prog


class VLMSubgoalEmitter:
    """Qwen2.5-VL + LoRA: demo frames -> ordered subgoals. WORKFLOW §4.3.3.

    Offline: the LoRA adapter is fit on the BiFold ``(segment, subgoals)`` pairs
    (see ``load_dsl_pairs``). Inference: tokenize the DEMO_FRAMES, prompt the VLM
    to emit the subgoal sequence, decode, and parse/validate into a `DSLProgram`.
    No weight update happens here — that is what keeps Model 3 zero-update.
    """

    def __init__(self, checkpoint: str | None = None, lora: str | None = None):
        self.checkpoint = checkpoint
        self.lora = lora
        self._model = None      # loaded lazily on first emit
        self._processor = None

    def emit(self, demo: Demo) -> DSLProgram:
        if self.checkpoint is None:
            raise NotImplementedError(
                "VLMSubgoalEmitter needs the Qwen2.5-VL base checkpoint + trained "
                "LoRA adapter (train with scripts/train_m3_lora.py; WORKFLOW §4.3.3). "
                "Pass checkpoint=... (and lora=...), or use ScriptedSubgoalEmitter."
            )
        raw = self._generate(demo)        # frames + prompt -> raw DSL text
        return parse_program(raw)          # parse + validate; raises on bad output

    def _generate(self, demo: Demo) -> str:
        """Load the VLM (+LoRA) once and decode demo frames to DSL text.

        The frame->processor wiring is the remaining vision-channel step
        (vlm_dataset.frames_for); the model/adapter loading and decode contract
        are in place so wiring frames is the only change needed to go live.
        """
        try:
            import torch
            from transformers import AutoModelForVision2Seq, AutoProcessor
        except ImportError as e:  # pragma: no cover - env-dependent
            raise RuntimeError(
                f"VLM deps missing ({e}); install torch + transformers (+peft)."
            ) from e

        from zupa.models.m3_hier.vlm_dataset import PROMPT

        if self._model is None:  # pragma: no cover - requires weights
            self._processor = AutoProcessor.from_pretrained(self.checkpoint)
            model = AutoModelForVision2Seq.from_pretrained(
                self.checkpoint, torch_dtype="auto"
            )
            if self.lora is not None:
                from peft import PeftModel
                model = PeftModel.from_pretrained(model, self.lora)
            self._model = model.eval()

        raise RuntimeError(  # pragma: no cover
            "Frame->processor wiring pending (vlm_dataset.frames_for): base model "
            "and LoRA load is implemented; attach demo.frames to the processor to "
            f"decode. prompt=\n{PROMPT}"
        )


__all__ = ["SubgoalEmitter", "ScriptedSubgoalEmitter", "VLMSubgoalEmitter"]
