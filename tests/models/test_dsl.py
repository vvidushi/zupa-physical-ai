"""The DSL must reject anything outside the frozen vocabulary — in code, not review."""
import pytest

from zupa.interfaces.constants import FOLD_LINE_PREFIX
from zupa.models.m3_hier.dsl import (
    DSLProgram,
    DSLValidationError,
    Fold,
    Grasp,
    Release,
    Smooth,
)


def _valid_program() -> DSLProgram:
    return DSLProgram((
        Grasp(landmark="corner_TL", hand="L"),
        Fold(src="corner_TL", dst=f"{FOLD_LINE_PREFIX}0"),
        Smooth(region="garment"),
        Release(hand="L"),
    ))


def test_valid_program_validates():
    _valid_program().validate()  # must not raise
    assert _valid_program().is_valid()


def test_bad_landmark_is_rejected():
    prog = DSLProgram((Grasp(landmark="elbow", hand="L"),))
    assert not prog.is_valid()
    with pytest.raises(DSLValidationError):
        prog.validate()


def test_fold_to_landmark_or_fold_line_both_ok():
    DSLProgram((Fold(src="hem_L", dst="hem_R"),)).validate()
    DSLProgram((Fold(src="hem_L", dst=f"{FOLD_LINE_PREFIX}3"),)).validate()


def test_empty_program_is_rejected():
    with pytest.raises(DSLValidationError):
        DSLProgram(()).validate()


def test_roundtrip_through_dicts():
    prog = _valid_program()
    rebuilt = DSLProgram.from_dicts(prog.to_dicts())
    assert rebuilt == prog
    rebuilt.validate()


def test_unknown_operator_in_dicts_is_rejected():
    with pytest.raises(DSLValidationError):
        DSLProgram.from_dicts([{"op": "teleport", "landmark": "collar"}])
