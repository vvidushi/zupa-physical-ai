"""Pipeline stages, warehouse and run log. See zupa/pipeline/__init__.py."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import time
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import cv2
import duckdb
import numpy as np

from zupa.interfaces.constants import ACTION_CHUNK, DEMO_FRAMES, MAX_D_POS
from zupa.interfaces.loaders import REPO_ROOT, dev_procedures

SOURCES = ("sim", "vrfolding", "flatnfold")
GATE_MIN = 0.90                  # same gate as the adapters: >= 90% of records must pass
FOLD_AREA_TOL = 0.15             # sim outlier rule, Workbook 2 §3.3
SPLIT_BUCKETS = 20               # groups hash into 20 buckets: 3 test, 3 val, 14 train (15/15/70)


@dataclass
class Record:
    record_id: str
    source: str
    payload: dict                # source-specific content
    sha256: str
    group: str                   # split key: records sharing a group never straddle splits
    meta: dict = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)


@dataclass
class PipelineResult:
    run_id: str
    stages: list[dict]           # one row per (source, stage)
    quarantined: list[tuple[str, str]]
    gates: dict[str, dict]
    seconds: float
    warehouse: Path
    report: Path

    @property
    def ok(self) -> bool:
        return all(g["pass"] for g in self.gates.values())


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def _split(group: str) -> str:
    """train / val / test by a hash of the group, so a garment never straddles splits."""
    b = zlib.crc32(group.encode()) % SPLIT_BUCKETS
    return "test" if b < 3 else "val" if b < 6 else "train"


# --- 1. ingest -------------------------------------------------------------------


def ingest_sim(raw: Path, procedures, levels, seeds, log) -> list[Record]:
    """Expert episodes from the simulator, cached: an episode already on disk is not regenerated."""
    from zupa.envs import make_env
    from zupa.envs.scripted import PickPlacePolicy
    from zupa.interfaces.schema import Demo

    raw.mkdir(parents=True, exist_ok=True)
    env, out = None, []
    for pid in procedures:
        for level in levels:
            for seed in seeds:
                rid = f"sim/{pid}_{level}_s{seed}"
                path = raw / f"{pid}_{level}_s{seed}.npz"
                if not path.exists():
                    env = env or make_env("grid")
                    obs = env.reset(procedure_id=pid, level=level, seed=seed)
                    pol = PickPlacePolicy()
                    pol.reset(Demo(procedure_id=pid, take=0, frames=[], source="softgym"))
                    frames, acts, done = [obs], [], False
                    for _ in range(200):
                        a = pol.act(obs)
                        if a is None:
                            done = True
                            break
                        obs = env.step(a)
                        frames.append(obs)
                        acts.append(np.r_[a.d_pos, a.d_rot, a.gripper])
                    names = sorted(frames[0].landmarks)
                    idx = np.linspace(0, len(frames) - 1, DEMO_FRAMES).round().astype(int)
                    np.savez_compressed(
                        path, actions=np.array(acts, np.float32), completed=done,
                        top_rgb=np.stack([frames[i].rgb["cam_top"] for i in idx]),
                        mask_first=frames[0].garment_mask, mask_last=frames[-1].garment_mask,
                        landmarks=np.array([[[*f.landmarks[n].xyz, f.landmarks[n].visible] for n in names]
                                            for f in (frames[i] for i in idx)], np.float32),
                        t=np.array([frames[i].t for i in idx], np.float32), names=np.array(names))
                    log(f"  generated {rid}")
                out.append(Record(rid, "sim", {"path": path}, hashlib.sha256(path.read_bytes()).hexdigest(),
                                  group=f"{pid}|{level}|{seed}",
                                  meta={"procedure": pid, "level": level, "seed": seed}))
    if env is not None:
        env.close()
    return out


def _adapter_sample(source: str) -> list[dict]:
    """The adapter's built-in sample, used until the real download is on disk."""
    spec = importlib.util.spec_from_file_location(f"_ingest_{source}", REPO_ROOT / "scripts" / f"ingest_{source}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._SAMPLE


def ingest_adapter(source: str, raw: Path, given: Path | None) -> tuple[list[Record], str]:
    """VR-Folding / Flat'n'Fold through Zoheb's adapters (zupa.data)."""
    from zupa.data.flatnfold import load_flatnfold
    from zupa.data.vrfolding import load_vrfolding

    load = load_vrfolding if source == "vrfolding" else load_flatnfold
    path, origin = given, "download"
    if path is None:
        real = [p for p in sorted(raw.glob("*")) if not p.name.startswith("_")] if raw.exists() else []
        if real:
            path = raw
        else:
            raw.mkdir(parents=True, exist_ok=True)
            path, origin = raw / "_sample.jsonl", "adapter sample"
            path.write_text("\n".join(json.dumps(r) for r in _adapter_sample(source)))
    records, _ = load(path)
    out = []
    for i, r in enumerate(records):
        group = r.get("garment") or f"{source}-{i}"
        out.append(Record(f"{source}/{i:05d}", source, r, _sha(r), group=f"{source}|{group}",
                          meta={"procedure": r.get("procedure"), "garment": r.get("garment")}))
    return out, origin


# --- 2. validate -------------------------------------------------------------------


def validate(records: list[Record]) -> None:
    sims = [r for r in records if r.source == "sim"]
    ratios: dict[str, list[float]] = {}
    for r in sims:
        z = np.load(r.payload["path"])
        a = z["actions"]
        r.payload["actions"] = a
        r.meta["n_actions"] = len(a)
        if a.size == 0 or not np.isfinite(a).all():
            r.reasons.append("non-finite or empty actions")
        elif (np.linalg.norm(a[:, :3], axis=1) > MAX_D_POS + 1e-6).any():
            r.reasons.append("action exceeds 5 cm step limit")
        if not bool(z["completed"]):
            r.reasons.append("expert did not finish within 200 steps")
        a0, a1 = int(z["mask_first"].sum()), int(z["mask_last"].sum())
        if a0 == 0:
            r.reasons.append("empty garment mask")
        else:
            r.meta["area_ratio"] = a1 / a0
            ratios.setdefault(r.meta["procedure"], []).append(a1 / a0)
    for r in sims:
        if "area_ratio" in r.meta:
            med = median(ratios[r.meta["procedure"]])
            dev = (r.meta["area_ratio"] - med) / med
            if abs(dev) > FOLD_AREA_TOL:
                r.reasons.append(f"fold-area ratio {r.meta['area_ratio']:.3f} is {dev:+.0%} from procedure median")
    for r in records:
        if r.source == "vrfolding":
            acts = r.payload.get("actions") or []
            r.meta["n_actions"] = len(acts)
            if not acts:
                r.reasons.append("no valid actions")
            elif not all(np.isfinite(x["d_pos"]).all() and np.isfinite(x["d_rot"]).all() for x in acts):
                r.reasons.append("non-finite actions")
        elif r.source == "flatnfold":
            r.meta["n_landmarks"] = len(r.payload.get("landmarks") or {})
            if not r.payload.get("landmarks"):
                r.reasons.append("no grasp point maps to the 12-landmark vocabulary")


def inject_bad(records: list[Record], n: int) -> None:
    """Demo only: corrupt n simulator records in memory (raw files untouched) to show quarantine."""
    for r in [r for r in records if r.source == "sim"][:n]:
        r.payload["actions"] = r.payload["actions"].copy()
        r.payload["actions"][len(r.payload["actions"]) // 2] = np.nan
        r.reasons.append("non-finite or empty actions (injected for demo)")
        r.sha256 = "injected-" + r.sha256


# --- 3. transform -------------------------------------------------------------------


def transform(r: Record, processed: Path) -> Path:
    out = processed / r.source / (r.record_id.split("/", 1)[1] + (".json" if r.source == "flatnfold" else ".npz"))
    out.parent.mkdir(parents=True, exist_ok=True)
    if r.source == "flatnfold":
        out.write_text(json.dumps({"garment": r.payload.get("garment"), "landmarks": r.payload["landmarks"],
                                   "unmapped": r.payload.get("unmapped", [])}))
        return out
    if r.source == "sim":
        z = np.load(r.payload["path"])
        actions = r.payload["actions"]
        extra = {"demo_rgb": np.stack([cv2.resize(f, (224, 224), interpolation=cv2.INTER_AREA) for f in z["top_rgb"]]),
                     "demo_landmarks": z["landmarks"], "demo_t": z["t"], "landmark_names": z["names"]}
    else:
        actions = np.array([[*x["d_pos"], *x["d_rot"], x["gripper"]] for x in r.payload["actions"]], np.float32)
        extra = {"demo_hand": np.array([[*f["pos"], *f["rot"], f["gripper"]] for f in r.payload["demo_frames"]],
                                        np.float32)}
    n = max(1, int(np.ceil(len(actions) / ACTION_CHUNK)))
    chunks, pad = np.zeros((n, ACTION_CHUNK, 7), np.float32), np.ones((n, ACTION_CHUNK), bool)
    for c in range(n):
        part = actions[c * ACTION_CHUNK:(c + 1) * ACTION_CHUNK]
        chunks[c, :len(part)], pad[c, :len(part)] = part, False
    np.savez_compressed(out, actions=actions, action_chunks=chunks, chunk_pad=pad, **extra)
    return out


# --- 4. warehouse ---------------------------------------------------------------------

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (run_id VARCHAR PRIMARY KEY, started_at TIMESTAMP, seconds DOUBLE,
    status VARCHAR, git_commit VARCHAR, n_loaded INTEGER, n_unchanged INTEGER, n_quarantined INTEGER);
CREATE TABLE IF NOT EXISTS records (record_id VARCHAR PRIMARY KEY, source VARCHAR, procedure VARCHAR,
    garment VARCHAR, level VARCHAR, seed INTEGER, n_actions INTEGER, n_landmarks INTEGER, area_ratio DOUBLE,
    split VARCHAR, processed_path VARCHAR, sha256 VARCHAR, run_id VARCHAR, loaded_at TIMESTAMP);
CREATE TABLE IF NOT EXISTS quarantine (record_id VARCHAR, run_id VARCHAR, source VARCHAR, reason VARCHAR,
    quarantined_at TIMESTAMP);
CREATE TABLE IF NOT EXISTS stage_log (run_id VARCHAR, source VARCHAR, stage VARCHAR, n_in INTEGER,
    n_out INTEGER, seconds DOUBLE);
CREATE TABLE IF NOT EXISTS gates (run_id VARCHAR, source VARCHAR, origin VARCHAR, passed INTEGER,
    total INTEGER, rate DOUBLE, ok BOOLEAN);
"""


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# --- run ----------------------------------------------------------------------------


def run_pipeline(sources=SOURCES, data_root: Path | None = None, report_dir: Path | None = None,
                 procedures: list[str] | None = None, levels=("L0", "L1", "L2", "L3"), seeds=(0, 1),
                 inject: int = 0, fresh: bool = False, inputs: dict[str, Path] | None = None,
                 log=print) -> PipelineResult:
    data_root = data_root or REPO_ROOT / "data"
    report_dir = report_dir or REPO_ROOT / "runs" / "pipeline"
    wh = data_root / "warehouse" / "zupa.duckdb"
    wh.parent.mkdir(parents=True, exist_ok=True)
    if fresh and wh.exists():
        wh.unlink()
    con = duckdb.connect(str(wh))
    con.execute(SCHEMA)
    started = datetime.now(timezone.utc)
    run_id = started.strftime("%Y%m%dT%H%M%S.%f")[:-3]   # ms, so back-to-back runs differ
    t_run = time.perf_counter()
    stages, quarantined, gates = [], [], {}
    n_loaded = n_unchanged = 0

    def stage(source, name, n_in, n_out, t0):
        stages.append({"source": source, "stage": name, "n_in": n_in, "n_out": n_out,
                       "seconds": round(time.perf_counter() - t0, 2)})

    for source in sources:
        log(f"[{source}] ingest")
        t0 = time.perf_counter()
        raw = data_root / "raw" / source
        if source == "sim":
            recs, origin = ingest_sim(raw, procedures or dev_procedures(), levels, seeds, log), "simulator"
        else:
            recs, origin = ingest_adapter(source, raw, (inputs or {}).get(source))
        stage(source, "ingest", len(recs), len(recs), t0)

        log(f"[{source}] validate ({len(recs)} records, from {origin})")
        t0 = time.perf_counter()
        validate(recs)
        if source == "sim" and inject:
            inject_bad(recs, inject)
        good = [r for r in recs if not r.reasons]
        stage(source, "validate", len(recs), len(good), t0)
        rate = len(good) / len(recs) if recs else 0.0
        gates[source] = {"origin": origin, "passed": len(good), "total": len(recs), "rate": rate,
                         "pass": bool(recs) and rate >= GATE_MIN}
        for r in recs:
            for reason in r.reasons:
                quarantined.append((r.record_id, reason))
                con.execute("INSERT INTO quarantine VALUES (?, ?, ?, ?, ?)", [r.record_id, run_id, source, reason, started])
            if r.reasons:
                con.execute("DELETE FROM records WHERE record_id = ?", [r.record_id])

        log(f"[{source}] transform + load")
        t0 = time.perf_counter()
        loaded = []
        for r in good:
            row = con.execute("SELECT sha256 FROM records WHERE record_id = ?", [r.record_id]).fetchone()
            if row and row[0] == r.sha256:
                n_unchanged += 1
                continue
            path = transform(r, data_root / "processed")
            m = r.meta
            con.execute("DELETE FROM records WHERE record_id = ?", [r.record_id])
            con.execute("INSERT INTO records VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", [
                r.record_id, source, m.get("procedure"), m.get("garment"), m.get("level"), m.get("seed"),
                m.get("n_actions"), m.get("n_landmarks"), m.get("area_ratio"), _split(r.group),
                str(path.relative_to(data_root)), r.sha256, run_id, datetime.now(timezone.utc)])
            loaded.append(r)
        n_loaded += len(loaded)
        stage(source, "transform+load", len(good), len(loaded), t0)
        log(f"[{source}] {len(loaded)} loaded, {len(good) - len(loaded)} unchanged, "
            f"{len(recs) - len(good)} quarantined; gate {'PASS' if gates[source]['pass'] else 'FAIL'} ({rate:.0%})")

    seconds = round(time.perf_counter() - t_run, 1)
    status = "ok" if all(g["pass"] for g in gates.values()) else "gate_failed"
    con.execute("INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?)", [
        run_id, started, seconds, status, _git_commit(), n_loaded, n_unchanged, len({q[0] for q in quarantined})])
    for s in stages:
        con.execute("INSERT INTO stage_log VALUES (?, ?, ?, ?, ?, ?)",
                    [run_id, s["source"], s["stage"], s["n_in"], s["n_out"], s["seconds"]])
    for src, g in gates.items():
        con.execute("INSERT INTO gates VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [run_id, src, g["origin"], g["passed"], g["total"], g["rate"], g["pass"]])

    from zupa.pipeline.report import write_report
    report = write_report(con, run_id, report_dir)
    con.close()
    return PipelineResult(run_id, stages, quarantined, gates, seconds, wh, report)
