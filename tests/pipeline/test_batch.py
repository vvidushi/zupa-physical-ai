"""Batch mode: remote-zip member reads, T-shirt batches, resume, quarantine checks."""
import io
import zipfile

import duckdb
import numpy as np
import pytest

from zupa.interfaces.constants import DEMO_FRAMES
from zupa.pipeline import remote_zip, tshirt
from zupa.pipeline.batch import _units, check, contract_actions, run_batches
from zupa.pipeline.remote_zip import RemoteZip


@pytest.fixture
def served(monkeypatch):
    """Serve in-memory byte strings as URLs to the range-request helpers."""
    blobs: dict[str, bytes] = {}
    monkeypatch.setattr(remote_zip, "http_size", lambda url: len(blobs[url]))
    monkeypatch.setattr(remote_zip, "http_range", lambda url, a, b, headers=None: blobs[url][a:b + 1])
    return blobs


def _zip(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for i, (name, data) in enumerate(files.items()):
            z.writestr(name, data, compress_type=zipfile.ZIP_DEFLATED if i % 2 else zipfile.ZIP_STORED)
    return buf.getvalue()


def test_remote_zip_reads_members_without_the_rest(served):
    files = {f"seq_{i}/data.bin": bytes([i]) * (1000 + i) for i in range(5)}
    served["u"] = _zip(files)
    z = RemoteZip(["u"])
    members = list(z.members())
    assert [m.name for m in members] == list(files)
    assert z.read_many(members[::-1]) == [files[m.name] for m in members[::-1]]


def test_remote_zip_split_across_parts(served):
    rng = np.random.default_rng(0)
    a, b = rng.bytes(5000), rng.bytes(7000)             # incompressible, so offsets are predictable
    blob = _zip({"a.txt": a, "b.txt": b})
    cut = [0, 3000, 9000, len(blob)]                     # member data straddles part boundaries
    for i in range(3):
        served[f"p{i}"] = blob[cut[i]:cut[i + 1]]
    z = RemoteZip(["p0", "p1", "p2"])
    # a real split zip records per-disk offsets; rebase the single-file offsets onto the parts
    out = []
    for m in z.members():
        disk = max(i for i in range(3) if cut[i] <= m.offset)
        out.append(z.read(remote_zip.Member(m.name, disk, m.offset - cut[disk], m.csize, m.usize, m.method)))
    assert out == [a, b]


def test_sim_batches_resume(tmp_path):
    kw = {"sources": ("sim",), "batch_size": 1, "data_root": tmp_path, "levels": ("L0",), "seeds": (0,),
          "log": lambda *_: None}
    first = run_batches(max_batches=1, **kw)
    assert first.ok and first.gates["sim"]["total"] == 1
    second = run_batches(**kw)                          # picks up the remaining episode only
    assert second.gates["sim"]["total"] == 1
    with duckdb.connect(str(second.warehouse), read_only=True) as con:
        assert con.execute("SELECT count(*) FROM records").fetchone()[0] == 2
        assert con.execute("SELECT count(*) FROM batches").fetchone()[0] == 2
    assert not list((tmp_path / "tmp" / "sim").glob("*.npz"))   # raw is not kept
    assert "Batches, this run" in second.report.read_text()


def test_flatnfold_checks():
    T = 40
    hand = np.zeros((T, 8), np.float32)
    hand[:, 6] = 1.0
    hand[:, 0] = np.linspace(0, 0.3, T)
    rgb = np.zeros((DEMO_FRAMES, 4, 4, 3), np.uint8)
    ep = {"t": np.arange(T, dtype=np.float32), "left": hand.copy(), "right": hand.copy(),
          **{f"demo_rgb_{v}": rgb for v in ("front", "top", "side")}}
    assert check("flatnfold", ep) == ["no grasp: gripper never closes"]
    ep["right"][10:20, 7] = 1
    assert check("flatnfold", ep) == []
    ep["left"][::2, 0] += 1.0                           # tracker flicker
    assert check("flatnfold", ep)[0].startswith("tracker jumps")


def test_contract_actions_are_clipped_deltas():
    pos = np.array([[0, 0, 0], [0.01, 0, 0], [0.5, 0, 0]], np.float32)
    quat = np.tile([0, 0, 0, 1.0], (3, 1))
    a = contract_actions(pos, quat, np.array([0, 1, 1], np.float32))
    assert a.shape == (2, 7)
    assert np.allclose(a[:, 0], [0.01, 0.05]) and np.allclose(a[:, 3:6], 0) and list(a[:, 6]) == [1, 1]


def test_rate_limits_are_transient_not_bad_data():
    import urllib.error

    from zupa.pipeline.remote_zip import is_transient

    def err(code):
        return urllib.error.HTTPError("u", code, "x", {}, None)
    assert is_transient(err(429)) and is_transient(err(503)) and is_transient(TimeoutError())
    assert not is_transient(err(404)) and not is_transient(ValueError("bad zip"))


def test_sim_split_by_seed_with_no_dev_test():
    units = _units("sim", None, ("L0",), tuple(range(10)))
    split = {u.meta["seed"]: u.meta["split"] for u in units}
    assert split == {s: "val" if s >= 8 else "train" for s in range(10)}


def test_flatnfold_takes_of_one_garment_share_a_split(tmp_path, monkeypatch):
    seqs = ["m_sstshirt_black", "lp_sstshirt_black_1", "s2_daily_sstshirt_black_2", "a_sstshirt_green",
            "z2_daily_sstshirt_grey_1", "ge_sstshirt_greyad", "lp_daily_sstshirt_whitenf_7"]
    index = {f"z/{q}": {"seq": q, "zip": "human.zip"} for q in seqs}
    monkeypatch.setattr(tshirt, "_cached", lambda path, build: index)
    units = {u.record_id.split("/")[-1]: u.meta for u in tshirt.FlatNFold().units(tmp_path)}
    assert {units[q]["garment"] for q in seqs[:3]} == {"sstshirt_black"}
    assert len({units[q]["split"] for q in seqs[:3]}) == 1
    # the same split the 298-80 source index uses (data/manifests/298-80_flatnfold_tshirt_source_v0.2.json)
    assert {m["garment"]: m["split"] for m in units.values()} == {
        "sstshirt_black": "train", "sstshirt_grey": "train", "sstshirt_whitenf": "train",
        "sstshirt_green": "val", "sstshirt_greyad": "test"}
