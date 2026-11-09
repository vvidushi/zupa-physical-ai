"""BiFold sentence -> DSL program. The layer BiFold does not ship.

BiFold provides *templated natural-language* annotations ("fold the top-left
corner to the bottom-right corner"), **not** DSL. Turning those sentences into
`DSLProgram`s is Stream E's work (WORKFLOW §4.3.2).

The contract that matters for the 298A gate (>=90% parse-*or*-reject): this
parser is **total**. `parse_sentence` never raises on bad input — it returns a
`ParseResult` that is either a valid program or an *explicit rejection with a
reason*. A sentence we cannot map is a logged reject, not a silent drop.

The lexicon is deliberately small and auditable: it maps surface phrases onto
the frozen `constants.LANDMARK_NAMES`. When a BiFold phrase has no mapping, that
is a rejection reason, and widening the lexicon is the fix — tracked against the
parse-rate metric, not patched ad hoc.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from interfaces.constants import FOLD_LINE_PREFIX
from Model_3.dsl import (
    DSLProgram,
    DSLValidationError,
    Fold,
    Grasp,
    Operation,
    Release,
    Smooth,
)

# --- Lexicon ----------------------------------------------------------------
# Surface phrase -> landmark name. Ordered longest-first at match time so
# "top-left corner" wins over a bare "left". Hyphen/space are normalized away.

_LANDMARK_LEXICON: dict[str, str] = {
    "collar": "collar",
    "neckline": "collar",
    "left shoulder": "shoulder_L",
    "right shoulder": "shoulder_R",
    "left sleeve cuff": "sleeve_L_cuff",
    "right sleeve cuff": "sleeve_R_cuff",
    "left cuff": "sleeve_L_cuff",
    "right cuff": "sleeve_R_cuff",
    "left sleeve": "sleeve_L_cuff",
    "right sleeve": "sleeve_R_cuff",
    "left hem": "hem_L",
    "right hem": "hem_R",
    "top left corner": "corner_TL",
    "top right corner": "corner_TR",
    "bottom left corner": "corner_BL",
    "bottom right corner": "corner_BR",
    "upper left corner": "corner_TL",
    "upper right corner": "corner_TR",
    "lower left corner": "corner_BL",
    "lower right corner": "corner_BR",
    "centerline": "centerline",
    "center line": "centerline",
    "middle": "centerline",
    "center": "centerline",
}

# Verb synonyms -> operator. First hit (scanning the clause) picks the operator.
_VERB_LEXICON: dict[str, str] = {
    "grasp": "grasp", "grab": "grasp", "pick": "grasp", "hold": "grasp",
    "take": "grasp", "pinch": "grasp",
    "fold": "fold", "bring": "fold", "lay": "fold", "place": "fold",
    "bend": "fold", "flip": "fold", "tuck": "fold",
    "smooth": "smooth", "flatten": "smooth", "press": "smooth", "spread": "smooth",
    "release": "release", "drop": "release", "let go": "release", "ungrasp": "release",
}

# Words that introduce a fold's destination.
_TARGET_PREPS = ("onto", "to", "over", "along", "towards", "toward")

DEFAULT_HAND = "L"  # BiFold templates rarely name a hand; document the default.

_WORD_RE = re.compile(r"[a-z]+")


@dataclass(frozen=True)
class ParseResult:
    """Total result of parsing one sentence: a program, or a reason it was rejected."""
    source_text: str
    program: DSLProgram | None
    reason: str | None  # set iff program is None

    @property
    def ok(self) -> bool:
        return self.program is not None

    @property
    def handled(self) -> bool:
        """A result is 'handled' for the >=90% gate iff it is a valid program
        OR an explicit rejection. Since this type is only ever constructed by
        the parser, every result is handled — silent failure is impossible."""
        return True


def _normalize(text: str) -> str:
    return re.sub(r"[-_]", " ", text.lower()).strip()


def _find_landmark(clause: str) -> str | None:
    """Longest-phrase-first lexicon match within a clause."""
    for phrase in sorted(_LANDMARK_LEXICON, key=len, reverse=True):
        if phrase in clause:
            return _LANDMARK_LEXICON[phrase]
    return None


def _find_fold_line(clause: str) -> str | None:
    m = re.search(r"fold line (\d+)", clause)
    if m:
        return f"{FOLD_LINE_PREFIX}{m.group(1)}"
    return None


def _find_hand(clause: str) -> str:
    if re.search(r"\bright (hand|gripper|arm)\b", clause):
        return "R"
    if re.search(r"\bleft (hand|gripper|arm)\b", clause):
        return "L"
    return DEFAULT_HAND


def _operator_of(clause: str) -> str | None:
    for verb, op in _VERB_LEXICON.items():
        if verb in clause:
            return op
    return None


_PRONOUN_RE = re.compile(r"\b(it|them|that|this)\b")


def _parse_clause(clause: str, prev_landmark: str | None) -> Operation | str:
    """Parse one clause into an Operation, or return a rejection reason (str).

    ``prev_landmark`` is the most recently manipulated landmark, used to resolve
    pronouns ("grasp the corner, then fold **it** ...") — a coreference that
    templated BiFold sentences rely on heavily.
    """
    op = _operator_of(clause)
    if op is None:
        return f"no known verb in clause {clause!r}"

    if op == "grasp":
        lm = _find_landmark(clause)
        if lm is None:
            return f"grasp with no recognizable landmark in {clause!r}"
        return Grasp(landmark=lm, hand=_find_hand(clause))

    if op == "release":
        return Release(hand=_find_hand(clause))

    if op == "smooth":
        lm = _find_landmark(clause)
        return Smooth(region=lm if lm is not None else "garment")

    if op == "fold":
        # Split on the first destination preposition, if any.
        src_part, dst_part = clause, ""
        for prep in _TARGET_PREPS:
            m = re.search(rf"\b{prep}\b", clause)
            if m:
                src_part, dst_part = clause[: m.start()], clause[m.end():]
                break
        fold_line_dst = _find_fold_line(dst_part)
        src = _find_landmark(src_part)
        if src is None:
            # Implicit source: a pronoun ("fold it to ..."), or an explicit
            # destination with the source left implied ("grasp the corner, fold
            # to the center") — both refer to the held/last-manipulated landmark.
            has_pronoun = bool(_PRONOUN_RE.search(src_part))
            has_dst = bool(dst_part.strip())
            if prev_landmark is not None and (has_pronoun or has_dst):
                src = prev_landmark
            elif fold_line_dst is not None:
                # "fold along fold line N" with no named source: the fold pivots
                # on the centerline, so that is the implicit source landmark.
                src = "centerline"
            else:
                return f"fold with no recognizable source landmark in {clause!r}"
        dst = fold_line_dst or _find_landmark(dst_part)
        if dst is None:
            # "fold in half" / "fold over" with no named target -> centerline.
            dst = "centerline"
        return Fold(src=src, dst=dst)

    return f"unhandled operator {op!r}"  # pragma: no cover


def _landmark_of(op: Operation) -> str | None:
    """The landmark an op most recently manipulates, for pronoun coreference."""
    if isinstance(op, Grasp):
        return op.landmark
    if isinstance(op, Fold):
        return op.src
    if isinstance(op, Smooth) and op.region != "garment":
        return op.region
    return None


def _split_clauses(text: str) -> list[str]:
    """Templated BiFold sentences chain steps with 'then'/'and'/';'/','."""
    parts = re.split(r"\bthen\b|\band\b|[;,.]", text)
    return [p.strip() for p in parts if p.strip()]


def parse_sentence(text: str) -> ParseResult:
    """Parse one BiFold sentence into a `DSLProgram`, or explicitly reject it.

    Never raises. On any unmappable clause the whole sentence is rejected with
    a reason naming the offending clause, so ingest can log it against the
    parse-rate metric.
    """
    norm = _normalize(text)
    if not norm:
        return ParseResult(text, None, "empty sentence")

    ops: list[Operation] = []
    prev_landmark: str | None = None
    for clause in _split_clauses(norm):
        result = _parse_clause(clause, prev_landmark)
        if isinstance(result, str):
            return ParseResult(text, None, result)
        ops.append(result)
        prev_landmark = _landmark_of(result) or prev_landmark

    if not ops:
        return ParseResult(text, None, "no operations parsed")

    program = DSLProgram(tuple(ops))
    try:
        program.validate()
    except DSLValidationError as e:  # should be unreachable: lexicon is in-vocab
        return ParseResult(text, None, f"produced invalid DSL: {e}")
    return ParseResult(text, program, None)


def parse_rate(sentences: list[str]) -> tuple[float, list[ParseResult]]:
    """Fraction of sentences that parse to valid DSL. The 298A gate wants >=0.90.

    Returns (rate, results). Rejections are still 'handled' (the gate counts
    parse-or-explicit-reject), but this rate tracks the stricter 'parsed' number
    the report should quote.
    """
    results = [parse_sentence(s) for s in sentences]
    if not results:
        return 0.0, results
    parsed = sum(1 for r in results if r.ok)
    return parsed / len(results), results


__all__ = ["DEFAULT_HAND", "ParseResult", "parse_rate", "parse_sentence"]
