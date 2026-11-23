"""The BiFold parser must be total: every sentence -> valid DSL or explicit reject."""
from zupa.interfaces.constants import FOLD_LINE_PREFIX
from zupa.models.m3_hier.dsl import Fold, Grasp, Release, Smooth
from zupa.models.m3_hier.parser import parse_rate, parse_sentence


def test_grasp_then_fold():
    r = parse_sentence("Grasp the top-left corner and fold it to the bottom-right corner.")
    assert r.ok
    ops = r.program.operations
    assert ops[0] == Grasp(landmark="corner_TL", hand="L")
    assert ops[1] == Fold(src="corner_TL", dst="corner_BR")


def test_hand_detection():
    r = parse_sentence("Pick up the left sleeve with the right hand.")
    assert r.ok and r.program.operations[0] == Grasp(landmark="sleeve_L_cuff", hand="R")


def test_smooth_defaults_to_garment():
    r = parse_sentence("Smooth everything out.")
    assert r.ok and r.program.operations[0] == Smooth(region="garment")


def test_fold_in_half_defaults_to_centerline():
    r = parse_sentence("Fold the collar over.")
    assert r.ok and r.program.operations[0] == Fold(src="collar", dst="centerline")


def test_fold_line_target():
    r = parse_sentence("Fold the top-left corner along fold line 2.")
    assert r.ok and r.program.operations[0] == Fold(src="corner_TL", dst=f"{FOLD_LINE_PREFIX}2")


def test_implicit_source_fold_uses_held_landmark():
    # "fold to X" with no stated source -> the previously grasped landmark.
    r = parse_sentence("Grasp the bottom-left corner, fold to the top-right corner, and release.")
    assert r.ok
    ops = r.program.operations
    assert ops[0] == Grasp(landmark="corner_BL", hand="L")
    assert ops[1] == Fold(src="corner_BL", dst="corner_TR")
    assert ops[2] == Release(hand="L")


def test_fold_with_no_source_and_no_context_is_rejected():
    assert not parse_sentence("Fold to the center.").ok


def test_release():
    r = parse_sentence("Release the gripper.")
    assert r.ok and r.program.operations[0] == Release(hand="L")


def test_unmappable_is_explicitly_rejected_not_raised():
    r = parse_sentence("Contemplate the fabric's existential dread.")
    assert not r.ok
    assert r.reason and "no recognizable" in r.reason or "no known verb" in r.reason


def test_empty_sentence_rejected():
    assert not parse_sentence("   ").ok


def test_parse_rate_on_sample():
    corpus = [
        "Grasp the top-left corner and fold it to the bottom-right corner.",
        "Smooth the garment.",
        "Release the left gripper.",
        "jibberish with no verb",
    ]
    rate, results = parse_rate(corpus)
    assert rate == 0.75
    assert len(results) == 4
