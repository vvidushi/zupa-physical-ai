"""Run the pipeline: ingest -> validate -> curate -> ledger, then split and gold release."""
from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from warehouse_design.ingest.remote_zip import is_transient
from warehouse_design.pipeline import garments, gold, quality, transform
from warehouse_design.pipeline.common import (
    TRANSFORM_VERSION,
    Deferred,
    Episode,
    Invalid,
    Source,
    Unit,
    idempotency_key,
    safe_name,
    sha256_file,
    short_hash,
)
from warehouse_design.pipeline.ledger import Ledger, RunLock


@dataclass
class RunResult:
    run_id: str
    counts: dict[str, dict[str, int]]          # source -> accepted/quarantined/deferred/unchanged (this run)
    gates: dict[str, dict]                     # source -> gate over everything the ledger holds
    quarantined: list[tuple[str, str]]         # (record_id, reason) quarantined in this run
    deferred: list[tuple[str, str]]
    release_dir: Path | None
    release_status: str
    split_counts: dict[str, dict[str, int]]
    seconds: float
    status: str = "ok"
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_payload(root: Path, unit: Unit, ep: Episode, key: str) -> tuple[str, str]:
    """Write the curated payload once; its name carries the idempotency key, so a
    payload is never overwritten with different content."""
    rel = f"curated/{unit.source}/{safe_name(unit.record_id)}__{key[:12]}.npz"
    path = root / rel
    if not path.is_file():
        arrays = {"states": ep.states.astype(np.float32), "actions": ep.actions.astype(np.float32)}
        if ep.rgb is not None:
            arrays["rgb"] = ep.rgb
        if ep.depth is not None:
            arrays["depth"] = ep.depth
        arrays.update(ep.extras)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, path)
    return rel, sha256_file(path)


def _process(src: Source, unit: Unit, root: Path, keyframes: int, known_key: str | None) -> dict:
    """Fetch, validate and curate one episode (runs in a worker thread)."""
    try:
        ep = transform.subdivide(src.fetch(unit))
    except Deferred as e:
        return {"kind": "deferred", "reason": str(e)}
    except Invalid as e:
        return {"kind": "invalid", "check": e.check_name, "reason": e.reason,
                "raw_sha256": e.raw_sha256, "raw_bytes": e.raw_bytes}
    except Exception as e:                                  # noqa: BLE001
        if is_transient(e) or isinstance(e, (TimeoutError, ConnectionError)):
            return {"kind": "deferred", "reason": f"{type(e).__name__}: {e}"}
        return {"kind": "invalid", "check": "fetch", "reason": f"fetch failed: {type(e).__name__}: {e}",
                "raw_sha256": "", "raw_bytes": 0}
    key = idempotency_key(unit, ep.raw_sha256)
    if known_key == key:
        return {"kind": "unchanged"}
    checks = quality.check_episode(unit.source, ep, keyframes, expect_rgb=src.has_rgb)
    failed = [c for c in checks if not c.passed]
    out = {"kind": "checked", "ep": ep, "key": key, "checks": checks, "failed": failed}
    if not failed:
        out["payload_key"], out["payload_sha256"] = _write_payload(root, unit, ep, key)
    return out


def run_pipeline(root: Path, sources: list[Source], release_id: str = "gpu-v1", *,
                 batch_size: int = 16, max_batches: int | None = None, limit: int | None = None,
                 keyframes: int = 16, recheck: bool = False, replace_release: bool = False,
                 build_release: bool = True, cache: Path | None = None,
                 log: Callable[[str], None] = print) -> RunResult:
    root = Path(root)
    cache = Path(cache or root / "cache")
    t_run = time.perf_counter()
    started = _now()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    quarantined, deferred, notes = [], [], []

    with RunLock(root):
        ledger = Ledger(root)
        latest = ledger.latest_staging()
        batches_left = max_batches
        for src in sources:
            if batches_left is not None and batches_left <= 0:
                break
            log(f"[{src.name}] listing episodes")
            units = sorted(src.units(cache), key=lambda u: u.record_id)
            ids = [u.record_id for u in units]
            if len(ids) != len(set(ids)):
                raise ValueError(f"{src.name}: duplicate record ids in the listing")
            if limit is not None:
                units = units[:limit]
            done = {rid for rid, r in latest.items()
                    if r["transform_version"] == TRANSFORM_VERSION and r["status"] in ("accepted", "quarantined")}
            todo = units if recheck else [u for u in units if u.record_id not in done]
            counts[src.name]["unchanged"] += len(units) - len(todo)
            log(f"[{src.name}] {len(units)} episodes: {len(units) - len(todo)} already in the ledger, "
                f"{len(todo)} to process")

            for b in range(0, len(todo), batch_size):
                if batches_left is not None and batches_left <= 0:
                    break
                batch, tb = todo[b:b + batch_size], time.perf_counter()
                batch_id = f"{run_id}-{src.name}-{b // batch_size:05d}"
                known = {u.record_id: latest[u.record_id]["idempotency_key"]
                         for u in batch if recheck and u.record_id in latest}
                with ThreadPoolExecutor(max(1, src.max_workers)) as pool:
                    results = list(pool.map(
                        lambda u, s=src, k=known: _process(s, u, root, keyframes, k.get(u.record_id)), batch))
                rows = _rows(src, batch, results, run_id, batch_id, counts, quarantined, deferred)
                # staging is written last: it is the commit marker for the batch
                for table in ("quarantine", "quality_check", "ingest_event", "staging"):
                    ledger.append(table, rows[table], batch_id)
                for r in rows["staging"]:
                    latest[r["record_id"]] = r
                c = counts[src.name]
                log(f"[{src.name}] batch {b // batch_size + 1}: {len(batch)} episodes in "
                    f"{time.perf_counter() - tb:.1f}s (total so far: {c['accepted']} accepted, "
                    f"{c['quarantined']} quarantined, {c['deferred']} deferred)")
                if batches_left is not None:
                    batches_left -= 1

        # gates over everything the ledger holds for each source
        gates = {}
        by_source = defaultdict(lambda: [0, 0])
        for r in latest.values():
            if r["transform_version"] == TRANSFORM_VERSION:
                by_source[r["source"]][1] += 1
                by_source[r["source"]][0] += r["status"] == "accepted"
        for s, (acc, tot) in sorted(by_source.items()):
            gates[s] = quality.gate(acc, tot)
        status = "ok" if all(g["pass"] for g in gates.values()) else "gate_failed"

        accepted = [r for r in latest.values()
                    if r["status"] == "accepted" and r["transform_version"] == TRANSFORM_VERSION]
        existing = ledger.split_assignments()
        new = garments.assign_splits({r["garment_group"] for r in accepted}, existing)
        if new:
            ledger.append("split_assignment", [
                {"garment_group": g, "stratum": garments.stratum(g), "split": s, "assigned_run_id": run_id}
                for g, s in sorted(new.items())], f"{run_id}-split")
        splits = {**existing, **new}
        split_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for g, s in splits.items():
            split_counts[garments.stratum(g)][s] += 1
        for st, c in sorted(split_counts.items()):
            if c.get("val", 0) == 0 or c.get("test_sealed", 0) == 0:
                notes.append(f"stratum {st} has {sum(c.values())} garment(s): no val/test garment yet")

        rel_dir, rel_status = None, "skipped"
        if build_release and accepted:
            rel_dir, rel_status, _ = gold.build_release(root, release_id, accepted, splits, keyframes,
                                                        replace=replace_release)
            log(f"release {release_id}: {rel_status} at {rel_dir}")

        totals = {k: sum(c[k] for c in counts.values()) for k in ("accepted", "quarantined", "deferred",
                                                                    "unchanged")}
        ledger.append("runs", [{
            "run_id": run_id, "started_at": started, "finished_at": _now(), "status": status,
            "sources": ",".join(s.name for s in sources), "n_accepted": totals["accepted"],
            "n_quarantined": totals["quarantined"], "n_deferred": totals["deferred"],
            "n_unchanged": totals["unchanged"], "release_id": release_id, "release_status": rel_status,
            "gates_json": json.dumps(gates, sort_keys=True),
        }], f"{run_id}-run")

    return RunResult(run_id, {k: dict(v) for k, v in counts.items()}, gates, quarantined, deferred,
                     rel_dir, rel_status, {k: dict(v) for k, v in split_counts.items()},
                     round(time.perf_counter() - t_run, 1), status, notes)


def _rows(src: Source, batch: list[Unit], results: list[dict], run_id: str, batch_id: str,
          counts, quarantined: list, deferred: list) -> dict[str, list[dict]]:
    rows: dict[str, list[dict]] = {t: [] for t in ("staging", "quarantine", "quality_check", "ingest_event")}
    now = _now()
    for u, res in zip(batch, results):
        kind = res["kind"]
        event_id = f"evt_{short_hash(run_id + u.record_id)}"
        if kind == "unchanged":
            counts[src.name]["unchanged"] += 1
            continue
        if kind == "deferred":
            counts[src.name]["deferred"] += 1
            deferred.append((u.record_id, res["reason"]))
            rows["ingest_event"].append(_event(event_id, "", run_id, batch_id, u, "deferred", res["reason"], 0, now))
            continue

        if kind == "invalid":
            ep, key = None, idempotency_key(u, res["raw_sha256"] or "unread")
            failed = [quality.Check(res["check"], False, res["reason"])]
            checks = failed
            raw_sha, raw_bytes = res["raw_sha256"], res["raw_bytes"]
        else:
            ep, key, checks, failed = res["ep"], res["key"], res["checks"], res["failed"]
            raw_sha, raw_bytes = ep.raw_sha256, ep.raw_bytes
        status = "quarantined" if failed else "accepted"
        reason = "; ".join(c.reason for c in failed)
        counts[src.name][status] += 1
        for i, c in enumerate(checks):
            rows["quality_check"].append({
                "check_id": f"{event_id}_{i:02d}", "event_id": event_id, "record_id": u.record_id,
                "check_name": c.name, "passed": c.passed,
                "observed": None if c.observed is None else float(c.observed),
                "limit": None if c.limit is None else float(c.limit), "reason": c.reason,
            })
        for c in failed:
            quarantined.append((u.record_id, c.reason))
            rows["quarantine"].append({
                "record_id": u.record_id, "source": u.source, "idempotency_key": key,
                "check_name": c.name, "reason": c.reason, "run_id": run_id, "quarantined_at": now,
            })
        rows["ingest_event"].append(_event(event_id, key, run_id, batch_id, u, status, reason, raw_bytes, now))
        rows["staging"].append({
            "record_id": u.record_id, "source": u.source, "sub_source": u.sub_source,
            "procedure_id": u.procedure_id, "garment_group": u.garment_group, "raw_uri": u.raw_uri,
            "raw_sha256": raw_sha, "raw_bytes": int(raw_bytes), "idempotency_key": key,
            "transform_version": TRANSFORM_VERSION, "status": status, "reason": reason,
            "payload_key": res.get("payload_key", ""), "payload_sha256": res.get("payload_sha256", ""),
            "action_space": ep.action_space if ep else "", "backend": ep.backend if ep else "",
            "n_states": len(ep.states) if ep else 0, "n_actions": len(ep.actions) if ep else 0,
            "fps": float(ep.fps) if ep else 0.0,
            "has_rgb": bool(ep is not None and ep.rgb is not None),
            "has_depth": bool(ep is not None and ep.depth is not None),
            "outcome_tag": (ep.meta.get("outcome_tag", "unlabeled") if ep else "unlabeled"),
            "run_id": run_id, "batch_id": batch_id, "staged_at": now,
        })
    return rows


def _event(event_id, key, run_id, batch_id, u: Unit, status, reason, n_bytes, now) -> dict:
    return {"event_id": event_id, "idempotency_key": key, "job_id": run_id, "batch_id": batch_id,
            "raw_id": u.record_id, "transform_version": TRANSFORM_VERSION, "status": status,
            "reason": reason, "bytes_processed": int(n_bytes), "timestamp_utc": now}
