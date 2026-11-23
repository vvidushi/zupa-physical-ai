"""Evaluation runner (298-79) on a small slice: per-model files, the combined table, the guards."""
import csv
import json

import pytest

from zupa.envs.scripted import RandomPolicy
from zupa.eval.run import combine, main, resolve, run_eval, write_results
from zupa.interfaces.loaders import HeldOutLeakError

PID = "fold_napkin_triangle"      # the quickest scripted fold


@pytest.fixture(scope="module")
def res():
    return run_eval([resolve("scripted"), resolve("random")], procedures=[PID], levels=["L0", "L2"],
                    seeds=[0], perturbations=["grasp_slip"], log=lambda *_: None)


def test_trials_are_complete_and_matched(res):
    assert not res.failures, res.failures
    assert len(res.rows) == 2 * 2 * 2          # levels x policies x (none + 1 kind)
    for level in ("L0", "L2"):
        assert len({r["scene"] for r in res.rows if r["level"] == level}) == 1


def test_one_results_file_per_model(res, tmp_path):
    paths = write_results(res, tmp_path)
    assert [p.parent.name for p in paths] == ["random", "scripted"]
    with open(tmp_path / "scripted" / "results.csv") as f:
        assert {r["model"] for r in csv.DictReader(f)} == {"scripted"}


def test_combined_table(res, tmp_path):
    write_results(res, tmp_path)
    summary = combine(tmp_path)
    assert summary["scripted"]["success"] == 1.0
    assert summary["random"]["success"] == 0.0
    assert summary["scripted"]["trials"] == 4
    table = (tmp_path / "summary.md").read_text()
    assert "| scripted |" in table and "| random |" in table
    saved = json.loads((tmp_path / "summary.json").read_text())
    assert saved["matched"] and saved["models"].keys() == {"random", "scripted"}
    assert "Warning" not in table
    assert "| grasp_slip |" in table
    assert summary["random"]["success_by_perturbation"] == {"grasp_slip": 0.0}


def test_models_run_separately_still_combine(tmp_path):
    for name in ("scripted", "random"):
        write_results(run_eval([resolve(name)], procedures=[PID], levels=["L0"], seeds=[0],
                               perturbations=[], log=lambda *_: None), tmp_path)
    assert set(combine(tmp_path)) == {"random", "scripted"}
    assert "Warning" not in (tmp_path / "summary.md").read_text()


def test_unequal_runs_are_flagged(tmp_path):
    write_results(run_eval([resolve("scripted")], procedures=[PID], levels=["L0", "L2"], seeds=[0],
                           perturbations=[], log=lambda *_: None), tmp_path)
    write_results(run_eval([resolve("random")], procedures=[PID], levels=["L0"], seeds=[0],
                           perturbations=[], log=lambda *_: None), tmp_path)
    combine(tmp_path)
    assert "Warning: the models were not run on the same trials" in (tmp_path / "summary.md").read_text()
    assert not json.loads((tmp_path / "summary.json").read_text())["matched"]


def test_import_path_factory():
    policy = resolve("zupa.envs.scripted:RandomPolicy")(3)
    assert isinstance(policy, RandomPolicy) and policy.name == "random"


@pytest.mark.parametrize("spec", ["nope", "zupa.envs.scripted"])
def test_bad_policy_spec(spec):
    with pytest.raises(ValueError):
        resolve(spec)


def test_policy_spec_must_be_callable():
    with pytest.raises(TypeError):
        resolve("zupa.envs.scripted:FOLD_SCRIPTS")


def test_held_out_procedures_are_refused():
    with pytest.raises(HeldOutLeakError):
        run_eval([resolve("random")], procedures=["fold_tshirt_military"], levels=["L0"], seeds=[0],
                 perturbations=[], log=lambda *_: None)


def test_cli(tmp_path, capsys):
    assert main(["--policy", "scripted", "--quick", "--procedures", PID,
                 "--out", str(tmp_path), "--combine"]) == 0
    assert (tmp_path / "scripted" / "results.csv").exists()
    assert "scripted" in (tmp_path / "summary.md").read_text()
