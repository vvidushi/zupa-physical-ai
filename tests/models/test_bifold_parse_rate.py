"""298A gate: BiFold sentences parse to valid DSL at >=90% (or explicit reject).

Tracks the parse-rate metric on a committed proxy corpus of BiFold-style
templated instructions until the real BiFold NL annotations land, at which point
the same gate runs in the BiFold ingest on the real data.
"""
from pathlib import Path

from Model_3.dsl import DSLProgram
from Model_3.parser import parse_rate, parse_sentence

CORPUS = Path(__file__).parent / "fixtures" / "bifold_parse_corpus.txt"


def _load_corpus() -> list[str]:
    lines = CORPUS.read_text().splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")]


def test_parse_rate_meets_90pct_gate():
    corpus = _load_corpus()
    assert len(corpus) >= 30, "corpus too small to be meaningful"
    rate, _ = parse_rate(corpus)
    assert rate >= 0.90, f"parse rate {rate:.1%} is below the 298A 90% gate"


def test_every_result_is_handled_parse_or_explicit_reject():
    # The parser is total: every sentence is a valid program OR an explicit
    # rejection with a reason. Silent drops are impossible.
    for s in _load_corpus():
        r = parse_sentence(s)
        assert r.handled
        assert r.ok or (r.reason is not None)


def test_parsed_programs_are_valid_and_roundtrip():
    for s in _load_corpus():
        r = parse_sentence(s)
        if r.ok:
            r.program.validate()  # raises if invalid
            assert DSLProgram.from_dicts(r.program.to_dicts()).to_text() == r.program.to_text()


def test_fold_line_fold_uses_centerline_source():
    # Regression for the implicit-source fix: "fold along fold line N" with no
    # named source pivots on the centerline.
    r = parse_sentence("Fold along fold line 0.")
    assert r.ok
    assert r.program.to_text() == "fold(centerline -> fold_line_0)"


def test_tuck_is_a_fold_synonym():
    r = parse_sentence("Tuck the left cuff to the centerline.")
    assert r.ok
    assert r.program.to_text() == "fold(sleeve_L_cuff -> centerline)"
