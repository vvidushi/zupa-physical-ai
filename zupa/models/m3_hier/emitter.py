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
from zupa.models.m3_hier.dsl import DSLProgram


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
        self._model = None  # loaded lazily when the checkpoint is wired

    def emit(self, demo: Demo) -> DSLProgram:
        raise NotImplementedError(
            "VLMSubgoalEmitter needs the Qwen2.5-VL checkpoint + trained LoRA "
            "adapter (WORKFLOW §4.3.3, 298B). Until then use ScriptedSubgoalEmitter. "
            "Intended path: frames -> prompt -> decode -> parser.parse_sentence -> "
            "DSLProgram.validate()."
        )


__all__ = ["SubgoalEmitter", "ScriptedSubgoalEmitter", "VLMSubgoalEmitter"]
