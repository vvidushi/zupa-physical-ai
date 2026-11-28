"""End-to-end smoke test of Model_1/run_m1.py on a tiny fake release (no Azure, no GPU)."""
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")
import torch  # noqa: E402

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


def test_run_m1_trains_saves_best_and_logs(tmp_path, monkeypatch):
    from Model_1.run_m1 import ResultsSink

    calls = []
    original_upload = ResultsSink.upload

    def record_upload(self, *paths):
        calls.append({p.name for p in paths})
        return original_upload(self, *paths)

    monkeypatch.setattr(ResultsSink, "upload", record_upload)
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
    assert sum({"last.pt", "metrics.jsonl", "train.log"} <= call for call in calls) == 3

    from Model_1.policy import load_policy
    policy = load_policy(str(run / "best.pt"))
    assert policy.head.horizon == 16
    ckpt = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    for name, value in policy.encoder.state_dict().items():
        assert torch.equal(value.cpu(), ckpt["encoder_state"][name])
    main(["--data-dir", str(tmp_path / "data"), "--skip-download", "--no-upload", "--no-pretrained",
          "--epochs", "3", "--batch-size", "8", "--d-model", "32", "--heads", "4", "--layers", "1",
          "--out-dir", str(tmp_path / "runs"), "--run-name", "resumed", "--resume", str(run / "last.pt")])
    resumed = torch.load(tmp_path / "runs/resumed/last.pt", map_location="cpu", weights_only=False)
    assert resumed["epoch"] == 2
    for name, value in ckpt["encoder_state"].items():
        assert torch.equal(value, resumed["encoder_state"][name])


def test_results_sink_reports_failed_upload(tmp_path):
    from Model_1.run_m1 import ResultsSink

    class BrokenContainer:
        def upload_blob(self, *args, **kwargs):
            raise OSError("unavailable")

    sink = ResultsSink(False, "model_1", "example")
    sink.enabled = True
    sink._cc = BrokenContainer()
    path = tmp_path / "checkpoint.pt"
    path.write_bytes(b"checkpoint")
    assert not sink.upload(path)


def test_corrupt_bundle_is_rejected_before_training(tmp_path):
    from Model_1.run_m1 import Ep, load_features

    rel = tmp_path / "release"
    rel.mkdir()
    (rel / "bundle.npz").write_bytes(b"corrupt data")
    ep = Ep("ep", "fold_towel_half", "softgym", "train", 10, "bundle.npz", "0" * 64)
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        load_features(rel, [ep], None, tmp_path / "cache.pt")
