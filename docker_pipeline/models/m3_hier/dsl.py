"""The ZUPA subgoal DSL — Model 3's most defensible original contribution.

A DSL *program* is the ordered sequence of semantic subgoals that turns a
folding procedure into something a policy can execute: the VLM reads the demo
video and emits one of these; the BiFold parser produces them as supervision.

Design rules (Phase 4.3 / Stream E):

1. **The verb set is the skill library, nothing more.** The four primitives in
   `zupa/skills/` — ``grasp``, ``fold``, ``smooth``, ``release`` — are the only
   operators. `pull`/`align`/`regrasp` are compositions, not new verbs (WORKFLOW §2.5).
2. **Every argument resolves to the frozen vocabulary.** Landmark args must be a
   name in ``constants.LANDMARK_NAMES``; fold-line args must match
   ``constants.FOLD_LINE_PREFIX``. A program that references anything else is
   invalid — caught here, in code, not in review.
3. **Parsing is total.** A sentence either produces a valid program or is
   *explicitly rejected* with a reason. The 298A gate is ">=90% of BiFold
   sentences parse to valid DSL **or are explicitly rejected**" — silent garbage
   is the only failure mode that counts against us.

EBNF (grammar v0 — NOT yet frozen; freeze target is Week 8)::

    program    = operation , { ";" , operation } ;
    operation  = grasp | fold | smooth | release ;
    grasp      = "grasp" , "(" , landmark , "," , hand , ")" ;
    fold       = "fold"  , "(" , landmark , "->" , target , ")" ;
    smooth     = "smooth", "(" , region , ")" ;
    release    = "release","(" , hand , ")" ;
    target     = landmark | fold_line ;
    region     = landmark | "garment" ;
    hand       = "L" | "R" ;
    landmark   = ? one of constants.LANDMARK_NAMES ? ;
    fold_line  = ? constants.FOLD_LINE_PREFIX + integer ? ;

This module owns the *types* and *validation*. The surface-syntax parser
(sentence -> program) and the VLM emitter live in `parser.py` / `policy.py`;
both build on the AST defined here so the grammar cannot drift between them.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from zupa.interfaces.constants import FOLD_LINE_PREFIX, LANDMARK_NAMES

# --- Vocabulary -------------------------------------------------------------

Hand = Literal["L", "R"]
Operator = Literal["grasp", "fold", "smooth", "release"]

OPERATORS: tuple[Operator, ...] = ("grasp", "fold", "smooth", "release")
REGION_WHOLE = "garment"  # the one region token that is not a landmark

_FOLD_LINE_RE = re.compile(rf"^{re.escape(FOLD_LINE_PREFIX)}\d+$")


class DSLValidationError(ValueError):
    """A program referenced something outside the frozen vocabulary.

    Carries a human-readable reason so the BiFold ingest can log an *explicit
    rejection* rather than dropping the sentence silently (see module docstring).
    """


def _check_landmark(name: str, where: str) -> None:
    if name not in LANDMARK_NAMES:
        raise DSLValidationError(
            f"{where}: {name!r} is not in LANDMARK_NAMES {LANDMARK_NAMES}"
        )


def _check_target(name: str, where: str) -> None:
    if _FOLD_LINE_RE.match(name):
        return
    _check_landmark(name, where)


# --- Operations (the AST) ---------------------------------------------------
# Frozen: an operation, once parsed, is an immutable fact about the subgoal.


@dataclass(frozen=True)
class Grasp:
    """Pick up the garment at ``landmark`` with the ``hand`` gripper."""
    landmark: str
    hand: Hand

    op: Operator = "grasp"

    def validate(self) -> None:
        _check_landmark(self.landmark, "grasp.landmark")


@dataclass(frozen=True)
class Fold:
    """Bring ``src`` landmark onto ``dst`` (a landmark or a fold line)."""
    src: str
    dst: str

    op: Operator = "fold"

    def validate(self) -> None:
        _check_landmark(self.src, "fold.src")
        _check_target(self.dst, "fold.dst")


@dataclass(frozen=True)
class Smooth:
    """Flatten wrinkles over ``region`` (a landmark or the whole garment)."""
    region: str

    op: Operator = "smooth"

    def validate(self) -> None:
        if self.region != REGION_WHOLE:
            _check_landmark(self.region, "smooth.region")


@dataclass(frozen=True)
class Release:
    """Open the ``hand`` gripper."""
    hand: Hand

    op: Operator = "release"

    def validate(self) -> None:  # hand is constrained by the type; nothing to check
        return


Operation = Grasp | Fold | Smooth | Release


# --- Program ----------------------------------------------------------------


@dataclass(frozen=True)
class DSLProgram:
    """An ordered subgoal sequence — the unit stored in ``data/processed/dsl/*.jsonl``."""
    operations: tuple[Operation, ...]

    def validate(self) -> None:
        """Raise ``DSLValidationError`` if any op references the wrong vocabulary."""
        if not self.operations:
            raise DSLValidationError("empty program")
        for i, op in enumerate(self.operations):
            try:
                op.validate()
            except DSLValidationError as e:
                raise DSLValidationError(f"op[{i}] {op.op}: {e}") from e

    def is_valid(self) -> bool:
        try:
            self.validate()
            return True
        except DSLValidationError:
            return False

    # -- serialization: the jsonl contract --------------------------------
    def to_dicts(self) -> list[dict]:
        """Serialize to the ``subgoal_sequence`` form stored in the jsonl pairs."""
        out: list[dict] = []
        for op in self.operations:
            d = {k: v for k, v in vars(op).items()}
            out.append(d)
        return out

    @classmethod
    def from_dicts(cls, items: list[dict]) -> DSLProgram:
        """Rebuild a program from stored dicts. Unknown operators are rejected."""
        ctor: dict[str, type[Operation]] = {
            "grasp": Grasp, "fold": Fold, "smooth": Smooth, "release": Release,
        }
        ops: list[Operation] = []
        for d in items:
            op_name = d.get("op")
            if op_name not in ctor:
                raise DSLValidationError(f"unknown operator {op_name!r}")
            fields = {k: v for k, v in d.items() if k != "op"}
            ops.append(ctor[op_name](**fields))  # type: ignore[arg-type]
        return cls(tuple(ops))

    # -- canonical DSL text: the VLM's target language --------------------
    def to_text(self) -> str:
        """Deterministic surface form a VLM emits / is trained to produce.

        e.g. ``grasp(corner_TL, L); fold(corner_TL -> corner_BR); release(L)``
        """
        return "; ".join(_op_to_text(op) for op in self.operations)


def _op_to_text(op: Operation) -> str:
    if isinstance(op, Grasp):
        return f"grasp({op.landmark}, {op.hand})"
    if isinstance(op, Fold):
        return f"fold({op.src} -> {op.dst})"
    if isinstance(op, Smooth):
        return f"smooth({op.region})"
    if isinstance(op, Release):
        return f"release({op.hand})"
    raise DSLValidationError(f"cannot serialize {op!r}")  # pragma: no cover


_OP_CALL_RE = re.compile(r"^(\w+)\((.*)\)$")


def parse_program(text: str) -> DSLProgram:
    """Parse canonical DSL *text* (not BiFold NL) back into a validated program.

    This is the inverse of ``to_text`` and the layer that checks a VLM's raw
    output: emit -> parse_program -> validate. Raises ``DSLValidationError`` on
    malformed syntax or unknown operators.
    """
    ops: list[Operation] = []
    for chunk in text.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        m = _OP_CALL_RE.match(chunk)
        if not m:
            raise DSLValidationError(f"malformed DSL op {chunk!r}")
        name, arg = m.group(1).strip(), m.group(2).strip()
        if name == "grasp":
            parts = [a.strip() for a in arg.split(",")]
            if len(parts) != 2:
                raise DSLValidationError(f"grasp expects (landmark, hand): {chunk!r}")
            ops.append(Grasp(landmark=parts[0], hand=parts[1]))  # type: ignore[arg-type]
        elif name == "fold":
            parts = [a.strip() for a in arg.split("->")]
            if len(parts) != 2:
                raise DSLValidationError(f"fold expects (src -> dst): {chunk!r}")
            ops.append(Fold(src=parts[0], dst=parts[1]))
        elif name == "smooth":
            ops.append(Smooth(region=arg))
        elif name == "release":
            ops.append(Release(hand=arg))  # type: ignore[arg-type]
        else:
            raise DSLValidationError(f"unknown operator {name!r}")
    program = DSLProgram(tuple(ops))
    program.validate()
    return program


__all__ = [
    "OPERATORS",
    "REGION_WHOLE",
    "DSLProgram",
    "DSLValidationError",
    "Fold",
    "Grasp",
    "Hand",
    "Operation",
    "Operator",
    "Release",
    "Smooth",
    "parse_program",
]
