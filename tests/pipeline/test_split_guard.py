"""The zero-update constraint must be enforced in code, not in discipline."""
import pytest

from zupa.interfaces.loaders import (
    HeldOutLeakError,
    assert_not_heldout,
    dev_procedures,
    heldout_procedures,
)


def test_splits_are_disjoint():
    assert not set(dev_procedures()) & set(heldout_procedures())


def test_dev_procedures_pass_the_guard():
    assert_not_heldout(dev_procedures(), split="train")


def test_heldout_in_training_raises():
    with pytest.raises(HeldOutLeakError):
        assert_not_heldout(heldout_procedures()[:1], split="train")


def test_heldout_at_test_time_is_allowed():
    # Supplying the held-out demo at inference is the entire point.
    assert_not_heldout(heldout_procedures(), split="test")
