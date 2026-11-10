"""Data pipeline: source -> warehouse, safe reruns, quarantine, monitoring report."""
import duckdb
import numpy as np
import pytest

from zupa.pipeline import run_pipeline

PID = "fold_napkin_triangle"


@pytest.fixture
def run(tmp_path):
    def _run(**kw):
        return run_pipeline(data_root=tmp_path / "data", report_dir=tmp_path / "report", procedures=[PID],
                            levels=("L0",), seeds=(0, 1), log=lambda *_: None, **kw)
    return _run


def _count(res, sql):
    with duckdb.connect(str(res.warehouse), read_only=True) as con:
        return con.execute(sql).fetchone()[0]


def test_every_source_reaches_the_warehouse(run):
    res = run()
    assert res.ok
    assert _count(res, "SELECT count(DISTINCT source) FROM records") == 3
    assert _count(res, "SELECT count(*) FROM records WHERE source = 'sim'") == 2
    path = _count(res, "SELECT processed_path FROM records WHERE source = 'sim' LIMIT 1")
    z = np.load(res.warehouse.parent.parent / path)
    assert z["demo_rgb"].shape[1:] == (224, 224, 3) and z["action_chunks"].shape[1:] == (16, 7)
    assert res.report.exists() and "Pipeline Monitor" in res.report.read_text()


def test_rerun_skips_unchanged_records(run):
    run()
    again = run()
    assert _count(again, f"SELECT n_loaded FROM runs WHERE run_id = '{again.run_id}'") == 0
    assert _count(again, f"SELECT n_unchanged FROM runs WHERE run_id = '{again.run_id}'") == 8
    assert _count(again, "SELECT count(*) FROM runs") == 2


def test_bad_records_are_quarantined_with_a_reason(run):
    run()
    res = run(inject=1)
    assert len(res.quarantined) == 1 and "non-finite" in res.quarantined[0][1]
    assert not res.gates["sim"]["pass"]                        # 1 of 2 is below the 90% gate
    assert _count(res, f"SELECT count(*) FROM records WHERE record_id = '{res.quarantined[0][0]}'") == 0
    assert _count(res, "SELECT count(*) FROM quarantine") == 1


def test_splits_are_grouped(run):
    res = run()
    assert _count(res, "SELECT count(*) FROM records WHERE split NOT IN ('train', 'val', 'test')") == 0


def test_split_shares():
    from zupa.pipeline.run import _split

    splits = [_split(f"garment{i}") for i in range(4000)]
    for name, share in (("train", 0.70), ("val", 0.15), ("test", 0.15)):
        assert abs(splits.count(name) / len(splits) - share) < 0.03
    assert _split("same") == _split("same")
