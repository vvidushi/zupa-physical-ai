"""Canonical DSL text is the VLM's target language; it must round-trip exactly."""
import pytest

from zupa.models.m3_hier.dsl import (
    DSLProgram,
    DSLValidationError,
    Fold,
    Grasp,
    Release,
    Smooth,
    parse_program,
)


def _prog():
    return DSLProgram((
        Grasp("corner_TL", "L"),
        Fold("corner_TL", "corner_BR"),
        Smooth("garment"),
        Release("L"),
    ))


def test_to_text_format():
    assert _prog().to_text() == (
        "grasp(corner_TL, L); fold(corner_TL -> corner_BR); smooth(garment); release(L)"
    )


def test_text_roundtrip():
    prog = _prog()
    assert parse_program(prog.to_text()) == prog


def test_fold_line_target_roundtrip():
    prog = DSLProgram((Fold("corner_TL", "fold_line_0"),))
    assert parse_program(prog.to_text()) == prog


def test_parse_program_rejects_bad_landmark():
    with pytest.raises(DSLValidationError):
        parse_program("grasp(elbow, L)")


def test_parse_program_rejects_malformed():
    with pytest.raises(DSLValidationError):
        parse_program("grasp corner_TL L")


def test_parse_program_rejects_unknown_operator():
    with pytest.raises(DSLValidationError):
        parse_program("teleport(collar)")
