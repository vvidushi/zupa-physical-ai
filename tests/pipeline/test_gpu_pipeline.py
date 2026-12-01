"""Staged warehouse pipeline (warehouse_design.pipeline): reruns, quarantine, garment split."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from warehouse_design.pipeline import garments, run_pipeline
from warehouse_design.pipeline.common import Episode, Unit, sha256_bytes
from warehouse_design.pipeline.gold import ReleaseExists
from warehouse_design.pipeline.ledger import Ledger
from warehouse_design.pipeline.sources.flatnfold import parse_tracker, to_contract

K = 4  # keyframes


def _episode(kind: str = "good", n: int = 20, seed: int = 0) -> Episode:
    rng = np.random.default_rng(seed)
    actions = np.zeros((n, 14), np.float32)
    actions[:, 0:3] = rng.uniform(-0.02, 0.02, (n, 3))
    actions[:, 7:10] = rng.uniform(-0.02, 0.02, (n, 3))
    actions[n // 2:, 6] = 1.0
    if kind == "too_fast":
        actions[3, 1] = 0.09
    if kind == "glitch":
        actions[3, 1] = 0.40
    if kind == "nan":
        actions[2, 2] = np.nan
    if kind == "short":
        actions = actions[:5]
    states = np.zeros((len(actions) + 1, 15), np.float32)
    rgb = None if kind == "no_rgb" else np.zeros((K, 224, 224, 3), np.uint8)
    return Episode(states=states, actions=actions, fps=10.0, action_space="bimanual_ee_14d",
                   backend="test", raw_sha256=sha256_bytes(actions.tobytes() + kind.encode()),
                   raw_bytes=actions.nbytes, rgb=rgb)


class FakeSource:
    name = "fake"
    has_rgb = True
    max_workers = 2

    def __init__(self, specs: list[tuple[str, str, str]], flaky: set[str] | None = None):
        self.specs = specs                     # (record suffix, garment instance, kind)
        self.flaky = set(flaky or ())          # record ids that fail with a network error once

    def units(self, cache: Path) -> list[Unit]:
        return [Unit(record_id=f"fake/{rid}", source=self.name, sub_source="robot", procedure_id="fold_x",
                     garment_group=f"fake|shirt|{g}", raw_uri=f"test://{rid}", ref={"kind": kind, "seed": i})
                for i, (rid, g, kind) in enumerate(self.specs)]

    def fetch(self, unit: Unit) -> Episode:
        if unit.record_id in self.flaky:
            self.flaky.discard(unit.record_id)
            raise ConnectionError("simulated dropped connection")
        return _episode(unit.ref["kind"], seed=unit.ref["seed"])


def _specs(n_garments: int = 10, takes: int = 3) -> list[tuple[str, str, str]]:
    return [(f"g{g:02d}_t{t}", f"g{g:02d}", "good") for g in range(n_garments) for t in range(takes)]


def _run(root: Path, src, **kw):
    return run_pipeline(root, [src], "test-v1", batch_size=7, keyframes=K, log=lambda *_: None, **kw)


def _members(root: Path) -> list[dict]:
    return pq.read_table(root / "releases/test-v1/catalog/release_member.parquet").to_pylist()


def test_rerun_adds_nothing_and_keeps_the_release(tmp_path):
    src = FakeSource(_specs())
    first = _run(tmp_path, src)
    assert first.counts["fake"]["accepted"] == 30 and first.release_status == "created"
    manifest = (tmp_path / "releases/test-v1/manifest.json").read_bytes()

    second = _run(tmp_path, src)
    assert {k: v for k, v in second.counts["fake"].items() if v} == {"unchanged": 30}
    assert second.release_status == "unchanged"
    assert (tmp_path / "releases/test-v1/manifest.json").read_bytes() == manifest

    staging = Ledger(tmp_path).read("staging")
    assert len(staging) == len({r["record_id"] for r in staging}) == 30
    members = _members(tmp_path)
    assert len(members) == len({m["episode_id"] for m in members})


def test_invalid_episodes_are_quarantined_with_a_reason(tmp_path):
    specs = _specs(4, 1) + [("glitch", "q1", "glitch"), ("nan", "q2", "nan"),
                            ("short", "q3", "short"), ("norgb", "q4", "no_rgb"),
                            ("fast", "ok1", "too_fast")]
    res = _run(tmp_path, FakeSource(specs))
    assert res.counts["fake"]["quarantined"] == 4
    assert res.counts["fake"]["accepted"] == 5                       # the fast step is split, not dropped
    reasons = {}
    for r in Ledger(tmp_path).read("quarantine"):
        reasons.setdefault(r["record_id"], []).append(r["reason"])
    assert "fake/fast" not in reasons
    assert any("tracker glitch" in x for x in reasons["fake/glitch"])
    assert any("non-finite" in x for x in reasons["fake/nan"])
    assert any("too short" in x for x in reasons["fake/short"])
    assert any("missing camera frames" in x for x in reasons["fake/norgb"])
    assert all(x for xs in reasons.values() for x in xs)

    released = {m["garment_group"] for m in _members(tmp_path)}
    assert not released & {"fake|shirt|q1", "fake|shirt|q2", "fake|shirt|q3", "fake|shirt|q4"}
    assert not list((tmp_path / "curated").rglob("fake__glitch*"))


def _real_like_episode(n: int = 30, seed: int = 1) -> Episode:
    """States and actions that agree, with large hand moves and rotations."""
    from scipy.spatial.transform import Rotation as R
    rng = np.random.default_rng(seed)
    states = np.zeros((n + 1, 15))
    for sp, sr, sg in ((slice(0, 3), slice(3, 6), 6), (slice(7, 10), slice(10, 13), 13)):
        states[:, sp] = np.cumsum(rng.uniform(-0.07, 0.07, (n + 1, 3)), axis=0)
        states[:, sr] = R.from_rotvec(np.cumsum(rng.uniform(-0.2, 0.2, (n + 1, 3)), axis=0)).as_rotvec()
        states[:, sg] = (np.arange(n + 1) > n // 2).astype(float)
    states[:, 14] = np.arange(n + 1) / 10.0
    acts = []
    for sp, sr, sg in ((slice(0, 3), slice(3, 6), 6), (slice(7, 10), slice(10, 13), 13)):
        rot = R.from_rotvec(states[:, sr])
        acts += [np.diff(states[:, sp], axis=0), (rot[1:] * rot[:-1].inv()).as_rotvec(), states[1:, sg:sg + 1]]
    return Episode(states=states.astype(np.float32), actions=np.concatenate(acts, axis=1).astype(np.float32),
                   fps=10.0, action_space="human_bimanual_14d", backend="test", raw_sha256="x", raw_bytes=0)


def test_split_steps_fit_the_bounds_and_keep_the_recorded_path():
    from interfaces.constants import MAX_D_POS, MAX_D_ROT
    from scipy.spatial.transform import Rotation as R
    from warehouse_design.pipeline.transform import subdivide

    raw = _real_like_episode()
    out = subdivide(raw)
    a, s, src = out.actions, out.states, out.extras["source_step"]
    assert len(s) == len(a) + 1 and len(a) > len(raw.actions)
    assert np.abs(a[:, [0, 1, 2, 7, 8, 9]]).max() <= MAX_D_POS + 1e-6
    assert np.abs(a[:, [3, 4, 5, 10, 11, 12]]).max() <= MAX_D_ROT + 1e-6
    # every recorded state is still there, in order, and the sub-steps add up to each recorded step
    landed = np.r_[0, np.flatnonzero(np.diff(np.r_[src, -1]) != 0) + 1]
    np.testing.assert_allclose(s[landed], raw.states, atol=1e-5)
    for t in range(len(raw.actions)):
        part = a[src == t]
        np.testing.assert_allclose(part[:, [0, 1, 2, 7, 8, 9]].sum(0), raw.actions[t, [0, 1, 2, 7, 8, 9]],
                                   atol=1e-5)
        for rot in (slice(3, 6), slice(10, 13)):
            composed = R.identity()
            for row in part:
                composed = R.from_rotvec(row[rot]) * composed
            np.testing.assert_allclose(composed.as_rotvec(), raw.actions[t, rot], atol=1e-5)
        np.testing.assert_allclose(part[-1, [6, 13]], raw.actions[t, [6, 13]])
    # each action's gripper equals the gripper of the state it leads to
    np.testing.assert_allclose(a[:, [6, 13]], s[1:, [6, 13]])
    assert out.meta["n_split_steps"] > 0 and out.fps > raw.fps


def test_each_garment_is_in_exactly_one_split_and_sealed_test_stays_out(tmp_path):
    _run(tmp_path, FakeSource(_specs(20, 3)))
    split_of = Ledger(tmp_path).split_assignments()
    assert sorted(split_of.values()).count("test_sealed") == 2
    assert sorted(split_of.values()).count("val") == 2

    members = _members(tmp_path)
    garments.check_no_straddle(members)
    assert {m["split"] for m in members} <= {"train", "val"}
    sealed = {g for g, s in split_of.items() if s == "test_sealed"}
    assert not sealed & {m["garment_group"] for m in members}
    sealed_eps = list((tmp_path / "evaluation/test_sealed/test-v1/fake").iterdir())
    assert len(sealed_eps) == 2 * 3                                   # all takes of both sealed garments
    manifest = json.loads((tmp_path / "releases/test-v1/manifest.json").read_text())
    assert "test_sealed" not in json.dumps(manifest["source_counts"])


def test_split_assignments_are_frozen_when_garments_are_added(tmp_path):
    _run(tmp_path, FakeSource(_specs(10, 2)))
    before = Ledger(tmp_path).split_assignments()
    _run(tmp_path, FakeSource(_specs(30, 2)), replace_release=True)
    after = Ledger(tmp_path).split_assignments()
    assert all(after[g] == s for g, s in before.items())
    counts = {s: list(after.values()).count(s) for s in garments.SPLITS}
    assert counts == {"train": 24, "val": 3, "test_sealed": 3}


def test_network_errors_are_deferred_and_retried(tmp_path):
    src = FakeSource(_specs(4, 1), flaky={"fake/g01_t0"})
    first = _run(tmp_path, src)
    assert first.counts["fake"]["deferred"] == 1 and first.counts["fake"]["accepted"] == 3
    assert "fake/g01_t0" not in Ledger(tmp_path).latest_staging()
    second = _run(tmp_path, src, replace_release=True)
    assert second.counts["fake"]["accepted"] == 1 and second.counts["fake"]["unchanged"] == 3


def test_changed_release_is_not_overwritten_without_permission(tmp_path):
    _run(tmp_path, FakeSource(_specs(4, 1)))
    with pytest.raises(ReleaseExists):
        _run(tmp_path, FakeSource(_specs(5, 1)))
    res = _run(tmp_path, FakeSource(_specs(5, 1)), replace_release=True)
    assert res.release_status == "replaced"


def test_release_tables_have_no_missing_columns(tmp_path):
    _run(tmp_path, FakeSource(_specs(10, 1)))
    for name in ("raw_asset", "ingest_event", "episode", "release_member"):
        rows = pq.read_table(tmp_path / f"releases/test-v1/catalog/{name}.parquet").to_pylist()
        for col in ("raw_sha256", "idempotency_key", "bundle_sha256", "garment_group", "scene_group"):
            if rows and col in rows[0]:
                assert all(r[col] for r in rows), f"{name}.{col} has empty values"


@pytest.mark.parametrize("session, group", [
    ("lp_sstshirt_grey_3", "flatnfold|sstshirt|grey"),
    ("ml_daily_sstshirt_greyad_1", "flatnfold|sstshirt|greyad"),
    ("sstshirt_greyad_5", "flatnfold|sstshirt|greyad"),
    ("napkin_brown30_5", "flatnfold|napkin|brown30"),
    ("sweater_whitesnow_2", "flatnfold|sweater|whitesnow"),
])
def test_flatnfold_human_and_robot_takes_share_a_garment_group(session, group):
    assert garments.flatnfold_group(session) == group


def test_flatnfold_tracker_rows_with_empty_cells_are_counted_not_crashed():
    p, q = "\"{'x': 0.1, 'y': 0.2, 'z': 0.3}\"", "\"{'x': 0.0, 'y': 0.0, 'z': 0.0, 'w': 1.0}\""
    text = ("time,left_pos,left_ori,left_gripper,right_pos,right_ori,right_gripper\n"
            f"1000000000,{p},{q},0,{p},{q},0\n"
            f"1100000000,{p},{q},1,{p},{q},\n"
            f"1200000000,{p},{q},1,{p},{q},1\n")
    t, left, right, total, bad = parse_tracker(text)
    assert (total, bad, len(t)) == (3, 1, 2)
    states, actions, fps = to_contract(t, left, right)
    assert states.shape == (2, 15) and actions.shape == (1, 14) and fps == pytest.approx(5.0)
