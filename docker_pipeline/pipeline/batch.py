"""Batch mode: the T-shirt data, fetched and processed a batch of episodes at a time.

    python -m zupa.pipeline.batch --batch-size 20                  # every source, all batches
    python -m zupa.pipeline.batch --sources agilex --max-batches 1 # one batch, to try it out

Per source: list the T-shirt episodes, skip those already in the warehouse (loaded
or quarantined), then for each batch of ``batch_size`` episodes: fetch (only the
bytes needed, straight from Hugging Face / OneDrive), validate, transform to
``<data>/processed/<source>/``, load into the warehouse, log the batch. Raw data is
never kept, so the disk holds one batch in memory at most. Stopping at any point is
safe: the next run resumes with the first episode not yet in the warehouse. An
episode that fails on a rate limit or network error is deferred, not quarantined,
and is fetched again by the next run.

In Docker everything lives in the ``zupa-data`` volume mounted at /data (README:
"Data pipeline in Docker").
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
from scipy.spatial.transform import Rotation

from zupa.interfaces.constants import ACTION_CHUNK, DEMO_FRAMES, MAX_D_POS, MAX_D_ROT
from zupa.interfaces.loaders import REPO_ROOT
from zupa.pipeline import run as core
from zupa.pipeline.remote_zip import is_transient
from zupa.pipeline.tshirt import SOURCES as REAL
from zupa.pipeline.tshirt import Unit

TSHIRT_PROCEDURES = ("fold_tshirt_basic", "fold_tshirt_sleeves_in")
ALL_SOURCES = ("sim", *REAL)
JUMP_M = 0.25                    # a tracked hand moving this far in one step is a tracker glitch
JUMP_SHARE = 0.05                # more than 5% such steps -> quarantine

BATCH_SCHEMA = """
CREATE TABLE IF NOT EXISTS batches (run_id VARCHAR, source VARCHAR, batch INTEGER, n_episodes INTEGER,
    n_loaded INTEGER, n_quarantined INTEGER, seconds DOUBLE, finished_at TIMESTAMP);
ALTER TABLE batches ADD COLUMN IF NOT EXISTS n_deferred INTEGER DEFAULT 0;
"""


# --- validate ------------------------------------------------------------------------


def check(source: str, ep: dict) -> list[str]:
    """Reasons an episode is unusable; empty when it passes."""
    reasons = []
    if len(ep.get("t", ())) < DEMO_FRAMES:
        return [f"too short: {len(ep.get('t', ()))} steps < {DEMO_FRAMES}"]
    if source == "flatnfold":
        for view in ("front", "top", "side"):
            if len(ep.get(f"demo_rgb_{view}", ())) != DEMO_FRAMES:
                reasons.append(f"missing {view} camera frames")
        hands = np.stack([ep["left"], ep["right"]])
        if not np.isfinite(hands).all():
            reasons.append("non-finite tracker values")
        elif not (hands[:, :, 7] > 0).any():
            reasons.append("no grasp: gripper never closes")
        else:
            step = np.linalg.norm(np.diff(hands[:, :, :3], axis=1), axis=2)
            if (step > JUMP_M).mean() > JUMP_SHARE:
                reasons.append(f"tracker jumps: {(step > JUMP_M).mean():.0%} of steps move > {JUMP_M} m")
    elif source == "vrfolding":
        if len(ep["demo_cloth"]) != DEMO_FRAMES or not np.isfinite(ep["demo_cloth"].astype(np.float32)).all():
            reasons.append("missing or non-finite cloth mesh")
        if not (ep["grip_vertex"] >= 0).any():
            reasons.append("no grasp: neither hand holds the cloth")
    elif source == "agilex":
        for cam in ("cam_high", "cam_left_wrist", "cam_right_wrist"):
            if len(ep.get(f"demo_rgb_{cam}", ())) != DEMO_FRAMES:
                reasons.append(f"missing {cam} frames")
        if not np.isfinite(ep["joint_action"]).all():
            reasons.append("non-finite joint actions")
        elif ep["joint_action"].std(axis=0).max() < 1e-4:
            reasons.append("robot never moves")
    return reasons


# --- transform -----------------------------------------------------------------------


def contract_actions(pos: np.ndarray, quat: np.ndarray | None, grip: np.ndarray) -> np.ndarray:
    """Absolute poses -> (T-1, 7) clipped delta actions in our Action contract."""
    d_pos = np.clip(np.diff(pos, axis=0), -MAX_D_POS, MAX_D_POS)
    if quat is None:
        d_rot = np.zeros_like(d_pos)
    else:
        r = Rotation.from_quat(quat)
        d_rot = np.clip((r[1:] * r[:-1].inv()).as_rotvec(), -MAX_D_ROT, MAX_D_ROT)
    return np.concatenate([d_pos, d_rot, grip[1:, None]], axis=1).astype(np.float32)


def chunks(actions: np.ndarray) -> dict:
    n = max(1, int(np.ceil(len(actions) / ACTION_CHUNK)))
    out, pad = np.zeros((n, ACTION_CHUNK, actions.shape[1]), np.float32), np.ones((n, ACTION_CHUNK), bool)
    for c in range(n):
        part = actions[c * ACTION_CHUNK:(c + 1) * ACTION_CHUNK]
        out[c, :len(part)], pad[c, :len(part)] = part, False
    return {"action_chunks": out, "chunk_pad": pad}


def transform(source: str, u: Unit, ep: dict, processed: Path) -> Path:
    """Write the processed episode. Bimanual sources keep both hands; ``actions`` (and
    its chunks) is the hand that grasps more, in the 7-D contract. AgileX stays in its
    14-D joint space: no 7-D actions without the arm's kinematics."""
    extra = {}
    if source == "flatnfold":
        per = {h: contract_actions(ep[h][:, :3], ep[h][:, 3:7], (ep[h][:, 7] > 0).astype(np.float32))
               for h in ("left", "right")}
        main = max(per, key=lambda h: (ep[h][:, 7] > 0).sum())
        extra = {"actions_left": per["left"], "actions_right": per["right"], "actions": per[main],
                 "main_hand": np.array(main), **chunks(per[main])}
    elif source == "vrfolding":
        per = {}
        for h, col in (("left", 0), ("right", 1)):
            held = ep["grip_vertex"][:, col] >= 0
            pos = np.nan_to_num(ep[f"grasp_{h}"])
            act = contract_actions(pos, None, held.astype(np.float32))
            act[~(held[1:] & held[:-1]), :3] = 0.0           # motion is known only while holding
            per[h] = act
        main = max(per, key=lambda h: (ep["grip_vertex"][:, 0 if h == "left" else 1] >= 0).sum())
        extra = {"actions_left": per["left"], "actions_right": per["right"], "actions": per[main],
                 "main_hand": np.array(main), **chunks(per[main])}
    out = processed / source / (u.record_id.split("/", 1)[1].replace("/", "__") + ".npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **ep, **extra)
    return out


# --- run -----------------------------------------------------------------------------


def _units(source: str, cache: Path, levels, seeds) -> list[Unit]:
    if source == "sim":
        # by scene seed, as in Workbook 2 §3.5: the last 20% of seeds validate, the rest train; the
        # test set is the sealed held-out procedures (configs/splits.yaml), never a dev procedure
        n_val = max(1, round(len(seeds) * 0.2))
        return [Unit(f"sim/{p}_{lv}_s{s}", f"{p}|{lv}|{s}", {"procedure": p, "level": lv, "seed": s,
                     "split": "val" if s in seeds[-n_val:] else "train"})
                for p in TSHIRT_PROCEDURES for lv in levels for s in seeds]
    return REAL[source]().units(cache)


def _sim_batch(units: list[Unit], data_root: Path, log) -> list[tuple[Unit, list[str], Path | None, dict]]:
    """Simulator episodes go through the core pipeline's own ingest/validate/transform."""
    tmp = data_root / "tmp" / "sim"
    recs = []
    for u in units:
        m = u.meta
        recs += core.ingest_sim(tmp, [m["procedure"]], [m["level"]], [m["seed"]], log=lambda *_: None)
    core.validate(recs)
    out = []
    for u, r in zip(units, recs):
        path = None if r.reasons else core.transform(r, data_root / "processed")
        out.append((u, r.reasons, path, {**r.meta, "sha256": r.sha256}))
        Path(r.payload["path"]).unlink(missing_ok=True)       # raw is never kept
    return out


def run_batches(sources=ALL_SOURCES, batch_size: int = 20, max_batches: int | None = None,
                data_root: Path | None = None, report_dir: Path | None = None,
                levels=("L0", "L1", "L2", "L3"), seeds=tuple(range(10)), workers: int = 4,
                log=print) -> core.PipelineResult:
    data_root = Path(data_root or os.environ.get("ZUPA_DATA") or REPO_ROOT / "data")
    report_dir = Path(report_dir or data_root / "report")
    wh = data_root / "warehouse" / "zupa.duckdb"
    wh.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(wh))
    con.execute(core.SCHEMA + BATCH_SCHEMA)
    started = datetime.now(timezone.utc)
    run_id = started.strftime("%Y%m%dT%H%M%S.%f")[:-3]
    t_run = time.perf_counter()
    stages, quarantined, gates = [], [], {}
    n_loaded = n_unchanged = 0
    batches_left = max_batches

    for source in sources:
        if batches_left is not None and batches_left <= 0:
            break
        t0 = time.perf_counter()
        units = _units(source, data_root / "cache", levels, seeds)
        known = {r[0] for r in con.execute("SELECT record_id FROM records UNION SELECT record_id FROM quarantine "
                                           "WHERE source = ?", [source]).fetchall()}
        todo = [u for u in units if u.record_id not in known]
        n_unchanged += len(units) - len(todo)
        log(f"[{source}] {len(units)} T-shirt episodes, {len(units) - len(todo)} already done, {len(todo)} to go")
        stages.append({"source": source, "stage": "ingest", "n_in": len(units), "n_out": len(todo),
                       "seconds": round(time.perf_counter() - t0, 2)})
        fetcher = None if source == "sim" else REAL[source]()
        passed = total = 0
        for b in range(0, len(todo), batch_size):
            if batches_left is not None and batches_left <= 0:
                break
            batch, tb = todo[b:b + batch_size], time.perf_counter()
            if source == "sim":
                results = _sim_batch(batch, data_root, log)
            else:
                def work(u: Unit, fetcher=fetcher, source=source):
                    try:
                        ep = fetcher.fetch(u)
                    except Exception as e:                        # noqa: BLE001 - quarantined with the reason
                        if is_transient(e):                       # rate limit / network: retried next run
                            return u, None, None, {"error": f"{type(e).__name__}: {e}"[:200]}
                        return u, [f"fetch failed: {type(e).__name__}: {e}"[:300]], None, {}
                    reasons = check(source, ep)
                    path = None if reasons else transform(source, u, ep, data_root / "processed")
                    return u, reasons, path, {"n_actions": len(ep["t"]), "sha256": core._sha(u.ref)}
                with ThreadPoolExecutor(workers) as pool:
                    results = list(pool.map(work, batch))
            n_ok = n_bad = n_later = 0
            for u, reasons, path, info in results:
                if reasons is None:                               # deferred: not loaded, not quarantined
                    n_later += 1
                    continue
                total += 1
                if reasons:
                    n_bad += 1
                    for reason in reasons:
                        quarantined.append((u.record_id, reason))
                        con.execute("INSERT INTO quarantine VALUES (?, ?, ?, ?, ?)",
                                    [u.record_id, run_id, source, reason, datetime.now(timezone.utc)])
                    continue
                n_ok += 1
                m = {**u.meta, **info}
                con.execute("DELETE FROM records WHERE record_id = ?", [u.record_id])
                con.execute("INSERT INTO records VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", [
                    u.record_id, source, m.get("procedure"), m.get("garment", "tshirt"), m.get("level"),
                    m.get("seed"), m.get("n_actions"), None, m.get("area_ratio"), m.get("split") or core._split(u.group),
                    str(path.relative_to(data_root)), m.get("sha256"), run_id, datetime.now(timezone.utc)])
            passed += n_ok
            n_loaded += n_ok
            secs = round(time.perf_counter() - tb, 1)
            con.execute("INSERT INTO batches VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", [
                run_id, source, b // batch_size + 1, len(batch), n_ok, n_bad, secs, datetime.now(timezone.utc), n_later])
            log(f"[{source}] batch {b // batch_size + 1}/{-(-len(todo) // batch_size)}: "
                f"{n_ok} loaded, {n_bad} quarantined, {n_later} deferred (network), {secs}s")
            if batches_left is not None:
                batches_left -= 1
        stages.append({"source": source, "stage": "transform+load", "n_in": passed, "n_out": passed,
                       "seconds": round(time.perf_counter() - t0, 2)})
        if total:
            rate = passed / total
            gates[source] = {"origin": "simulator" if source == "sim" else "download", "passed": passed,
                             "total": total, "rate": rate, "pass": rate >= core.GATE_MIN}

    seconds = round(time.perf_counter() - t_run, 1)
    status = "ok" if all(g["pass"] for g in gates.values()) else "gate_failed"
    con.execute("INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?)", [
        run_id, started, seconds, status, core._git_commit(), n_loaded, n_unchanged,
        len({q[0] for q in quarantined})])
    for s in stages:
        con.execute("INSERT INTO stage_log VALUES (?, ?, ?, ?, ?, ?)",
                    [run_id, s["source"], s["stage"], s["n_in"], s["n_out"], s["seconds"]])
    for src, g in gates.items():
        con.execute("INSERT INTO gates VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [run_id, src, g["origin"], g["passed"], g["total"], g["rate"], g["pass"]])

    from zupa.pipeline.report import write_report
    report = write_report(con, run_id, report_dir)
    con.close()
    return core.PipelineResult(run_id, stages, quarantined, gates, seconds, wh, report)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ZUPA T-shirt data, in batches: sources -> DuckDB warehouse")
    ap.add_argument("--sources", nargs="+", choices=ALL_SOURCES, default=list(ALL_SOURCES))
    ap.add_argument("--batch-size", type=int, default=20, help="episodes per batch")
    ap.add_argument("--max-batches", type=int, help="stop after this many batches (all sources together)")
    ap.add_argument("--seeds", type=int, default=10, help="simulator seeds per procedure and level")
    ap.add_argument("--workers", type=int, default=4, help="episodes fetched in parallel")
    ap.add_argument("--data-root", type=Path, help="default: $ZUPA_DATA, else data/ in the repo")
    args = ap.parse_args(argv)

    res = run_batches(sources=args.sources, batch_size=args.batch_size, max_batches=args.max_batches,
                      data_root=args.data_root, seeds=tuple(range(args.seeds)), workers=args.workers)
    print(f"\nrun {res.run_id} finished in {res.seconds}s -> {res.warehouse}")
    for src, g in res.gates.items():
        print(f"  {src:10s} {g['passed']}/{g['total']} passed ({g['rate']:.0%}) gate {'PASS' if g['pass'] else 'FAIL'}")
    print(f"monitoring report: {res.report}")
    return 0 if res.ok else 1


if __name__ == "__main__":
    sys.exit(main())
