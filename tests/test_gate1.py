"""Gate 1 (298-60) on a small slice, so CI keeps the full gate honest."""
import csv
import json

import pytest

from zupa.eval.gate1 import _check_record, run_gate1, write_report
from zupa.interfaces.loaders import HeldOutLeakError
from zupa.interfaces.schema import TrialRecord

PID = "fold_napkin_triangle"      # the quickest scripted fold


@pytest.fixture(scope="module")
def gate():
    return run_gate1(procedures=[PID], levels=["L0", "L2"], seeds=[0],
                     perturbations=["grasp_slip", "landmark_occlusion"], log=lambda *_: None)


def test_gate_passes_on_a_slice(gate):
    assert gate.passed, gate.failures
    assert gate.rate("scripted") == 1.0
    assert gate.rate("random") == 0.0


def test_every_key_is_a_matched_trial(gate):
    by_key = {}
    for r in gate.rows:
        by_key.setdefault((r["level"], r["seed"]), set()).add(r["scene"])
    assert len(by_key) == 2
    assert all(len(scenes) == 1 for scenes in by_key.values())
    # different levels are different scenes
    assert len(set().union(*by_key.values())) == 2


def test_each_policy_meets_each_perturbation(gate):
    runs = {(r["model"], r["perturbation"]) for r in gate.rows}
    for model in ("scripted", "random"):
        assert {(model, k) for k in ("none", "grasp_slip", "landmark_occlusion")} <= runs


def test_report_files(gate, tmp_path):
    write_report(gate, tmp_path)
    with open(tmp_path / "results.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(gate.rows) == 2 * 2 * 3      # levels x policies x (none + 2 kinds)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["passed"] and summary["trials"] == len(rows)
    assert (tmp_path / "summary.md").read_text().startswith("# Gate 1: PASS")


def test_all_landmarks_hidden_is_a_result_not_an_error():
    rec = TrialRecord(model_name="scripted", procedure_id=PID, level="L0", seed=0, perturbation=None,
                      steps=[None], success=False, final_iou=0.97, landmark_error=float("inf"),
                      action_count=1)
    assert _check_record(rec) == []
    rec.success = True                  # the target hid every landmark too: judged by shape
    assert _check_record(rec) == []
    rec.success, rec.landmark_error = False, float("nan")
    assert _check_record(rec)


def test_held_out_procedures_are_refused():
    with pytest.raises(HeldOutLeakError):
        run_gate1(procedures=["fold_tshirt_military"], levels=["L0"], seeds=[0],
                  perturbations=[], log=lambda *_: None)
