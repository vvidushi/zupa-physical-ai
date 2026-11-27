"""End-to-end smoke test of Model_1/run_m1.py on a tiny fake release (no Azure, no GPU)."""
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")

from Model_1.run_m1 import main  # noqa: E402
from Model_1.train import ACTION_DIM  # noqa: E402


def _fake_release(root: Path) -> None:
    import hashlib

    rel = root / "releases" / "prod-v1"
    (rel / "catalog").mkdir(parents=True)
    (rel / "bundles").mkdir()
    rng = np.random.default_rng(0)
    eps, members = [], []
    for i in range(12):
        key = f"releases/prod-v1/bundles/ep_{i}.npz"
        acts = rng.normal(0, 0.01, (30, ACTION_DIM)).astype(np.float32)
        np.savez(root / key, states=np.zeros((31, 15), np.float32), actions=acts,
                 rgb=rng.integers(0, 255, (16, 32, 32, 3), dtype=np.uint8))
        eps.append({"episode_id": f"ep_{i}", "source_name": "softgym", "fps": 10.0})
        members.append({"release_id": "prod-v1", "episode_id": f"ep_{i}", "procedure_id": "fold_towel_half",
                        "study_role": "dev", "split": "val" if i >= 10 else "train",
                        "garment_group": f"g{i}", "bundle_key": key, "bundle_sha256": ""})
    pq.write_table(pa.Table.from_pylist(eps), rel / "catalog/episode.parquet")
    pq.write_table(pa.Table.from_pylist(members), rel / "catalog/release_member.parquet")
    (rel / "manifest.json").write_text("{}")
    (rel / "READY.json").write_text(json.dumps(
        {"ready": True, "manifest_sha256": hashlib.sha256(b"{}").hexdigest()}))


def test_run_m1_trains_saves_best_and_logs(tmp_path):
    _fake_release(tmp_path / "data")
    best = main(["--data-dir", str(tmp_path / "data"), "--skip-download", "--no-upload", "--no-pretrained",
                 "--epochs", "2", "--batch-size", "8", "--d-model", "32", "--heads", "4", "--layers", "1",
                 "--out-dir", str(tmp_path / "runs"), "--run-name", "t"])
    run = tmp_path / "runs" / "t"
    assert np.isfinite(best)
    for f in ("best.pt", "last.pt", "metrics.jsonl", "train.log", "config.json"):
        assert (run / f).is_file(), f
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and "val_l1" in rows[0]

    from Model_1.policy import load_policy
    policy = load_policy(str(run / "best.pt"))
    assert policy.head.horizon == 16
