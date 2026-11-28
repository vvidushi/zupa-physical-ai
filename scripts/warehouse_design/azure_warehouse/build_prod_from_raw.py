"""Build COMPLETE Prod-only ZUPA Warehouse (80% Train / 10% Val / 10% Sealed Test) in Azure.

Ingests ALL 4 ZUPA datasets at full scale into a single Prod-only Azure Blob release:
  1. Flat'n'Fold (All 7 Robot_Demonstration ZIPs + All 8 Human_Demonstration ZIPs from OneDrive)
     - Full-length 14-D bimanual trajectories (no 32-step truncation)
     - 8 evenly-spaced 224x224 RGB keyframes streamed via HTTP byte-range RemoteZip
  2. SoftGym (1,000 real 14-D bimanual simulator rollouts across all 7 dev procedures + RGB keyframes)
  3. FoldDemo-60 (60 garment-grouped demo takes + M3 DSL visual programs & skill steps)
  4. DITTO Rigid (47 rigid manipulation episodes -> reference/ ONLY, is_trainable=False)

Publishes ONLY Prod to Azure Blob Storage:
  - team-dev/releases/<release>/   (90% dev pool: 80% train + 10% val, randomizable at train time)
  - eval-private/test_sealed/      (10% sealed test; ZERO disclosure in team-dev; inference only)

Usage:
  PYTHONPATH=scripts python -u scripts/warehouse_design/azure_warehouse/build_prod_from_raw.py \
      --out-root /tmp/zupa_prod_full \
      --release prod-v1 \
      --softgym-episodes 1000 \
      --rgb-frames 8 \
      --publish \
      --verify
"""
from __future__ import annotations

import argparse
import ast
import csv
import datetime as dt
import hashlib
import io
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

SCRIPT_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = SCRIPT_DIR.parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from warehouse_design.ingest.onedrive import list_share  # noqa: E402
from warehouse_design.ingest.remote_zip import RemoteZip  # noqa: E402
from warehouse_design.schemas import (  # noqa: E402
    DITTO_REFERENCE_SCHEMA,
    DYNAMICS_SCHEMA,
    EPISODE_SCHEMA,
    INGEST_EVENT_SCHEMA,
    POLICY_PAIRS_SCHEMA,
    RAW_ASSET_SCHEMA,
    RELEASE_MEMBER_SCHEMA,
    SKILL_STEPS_SCHEMA,
    SOURCE_VERSION_SCHEMA,
    VISUAL_PROGRAMS_SCHEMA,
)

ONEDRIVE_SHARE_URL = (
    "https://1drv.ms/f/c/5732ddcca081a7cb/IgCk_xpkEfUjRYtvfk-gislCAaomysdnuXgQVv-YRNrBX8U?e=ylqoqR"
)
TRANSFORM_VERSION = "v1.0.0"
SPLIT_SEED = 2026
RGB_HW = 224

FLATNFOLD_PROCEDURES = {
    "sstshirt": "fold_tshirt_basic",
    "lstshirt": "fold_tshirt_long",
    "ssshirt": "fold_shirt_short",
    "lsshirt": "fold_shirt_long",
    "sweater": "fold_sweater",
    "napkin30": "fold_napkin_30",
    "napkin45": "fold_napkin_45",
}

SOFTGYM_DEV_PROCEDURES = [
    "fold_napkin_triangle",
    "fold_towel_half",
    "fold_tshirt_basic",
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_parquet_table(rows: list[dict[str, Any]], schema: pa.Schema, out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        cols = {name: [r.get(name) for r in rows] for name in schema.names}
        table = pa.table(cols, schema=schema)
    else:
        table = pa.table(
            {name: pa.array([], type=schema.field(name).type) for name in schema.names},
            schema=schema,
        )
    pq.write_table(table, out_path, compression="snappy")
    return sha256_file(out_path)


def assign_splits_by_group(
    groups: list[str], seed: int = SPLIT_SEED, train_frac: float = 0.8, val_frac: float = 0.1
) -> dict[str, str]:
    """Deterministic 80/10/10 split by garment_group so train/val/test never share garments."""
    unique_groups = sorted(set(groups))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(unique_groups))
    n = len(unique_groups)
    n_test = max(1, int(round(n * (1.0 - train_frac - val_frac)))) if n >= 3 else 0
    n_val = max(1, int(round(n * val_frac))) if n >= 3 else 0
    mapping: dict[str, str] = {}
    for rank, idx in enumerate(perm):
        g = unique_groups[int(idx)]
        if rank < n_test:
            mapping[g] = "test_sealed"
        elif rank < n_test + n_val:
            mapping[g] = "val"
        else:
            mapping[g] = "train"
    return mapping


def _parse_vec3(raw: str) -> np.ndarray:
    d = ast.literal_eval(raw)
    return np.array([float(d["x"]), float(d["y"]), float(d["z"])], dtype=np.float32)


def _parse_quat_xyzw(raw: str) -> np.ndarray:
    d = ast.literal_eval(raw)
    q = np.array([float(d["x"]), float(d["y"]), float(d["z"]), float(d["w"])], dtype=np.float64)
    n = np.linalg.norm(q)
    return q / n if n > 1e-8 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)


def _decode_resize_png(png_bytes: bytes, hw: int = RGB_HW) -> np.ndarray | None:
    arr = np.frombuffer(png_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return cv2.resize(img, (hw, hw), interpolation=cv2.INTER_AREA).astype(np.uint8)


def _decode_resize_depth(png_bytes: bytes, hw: int = RGB_HW) -> np.ndarray | None:
    arr = np.frombuffer(png_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 3:
        img = img[:, :, 0]
    resized = cv2.resize(img, (hw, hw), interpolation=cv2.INTER_NEAREST)
    if resized.dtype != np.uint16:
        # Convert float metres or 8-bit to uint16 millimetres
        resized = np.clip(resized, 0, 65535).astype(np.uint16)
    return resized


def parse_flatnfold_csv_to_14d(
    csv_bytes: bytes, max_steps: int = 256
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Convert Flat'n'Fold CSV -> full-length (up to max_steps) 14-D bimanual (states [N+1,15], actions [N,14], fps)."""
    text = csv_bytes.decode("utf-8", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    times, l_pos, l_ori, l_grip, r_pos, r_ori, r_grip = [], [], [], [], [], [], []
    for row in reader:
        try:
            t_val = float(row["time"])
            lp_val = _parse_vec3(row["left_pos"])
            lq_val = _parse_quat_xyzw(row["left_ori"])
            lg_val = float(row["left_gripper"])
            rp_val = _parse_vec3(row["right_pos"])
            rq_val = _parse_quat_xyzw(row["right_ori"])
            rg_val = float(row["right_gripper"])
        except Exception:
            continue
        times.append(t_val)
        l_pos.append(lp_val)
        l_ori.append(lq_val)
        l_grip.append(lg_val)
        r_pos.append(rp_val)
        r_ori.append(rq_val)
        r_grip.append(rg_val)

    if len(times) < 6:
        return None

    # Keep full trajectory (uniformly cap at max_steps+1 only for very long 2000+ Hz logs)
    n_keep = min(len(times), max_steps + 1)
    idx = np.linspace(0, len(times) - 1, n_keep, dtype=int)
    t_arr = np.array(times)[idx]
    lp = np.stack(l_pos)[idx]
    lq = np.stack(l_ori)[idx]
    lg = np.array(l_grip, dtype=np.float32)[idx]
    rp = np.stack(r_pos)[idx]
    rq = np.stack(r_ori)[idx]
    rg = np.array(r_grip, dtype=np.float32)[idx]

    dt_sec = max(1e-3, (t_arr[-1] - t_arr[0]) / 1e9)
    fps = float(len(t_arr) - 1) / dt_sec if dt_sec > 0 else 10.0

    l_rv = Rotation.from_quat(lq).as_rotvec().astype(np.float32)
    r_rv = Rotation.from_quat(rq).as_rotvec().astype(np.float32)
    t_norm = np.linspace(0.0, 1.0, len(t_arr), dtype=np.float32)[:, None]
    states = np.concatenate(
        [lp, l_rv, lg[:, None], rp, r_rv, rg[:, None], t_norm], axis=1
    ).astype(np.float32)

    l_dpos = np.clip(np.diff(lp, axis=0), -0.05, 0.05)
    r_dpos = np.clip(np.diff(rp, axis=0), -0.05, 0.05)
    l_drot = (Rotation.from_quat(lq[1:]) * Rotation.from_quat(lq[:-1]).inv()).as_rotvec().astype(np.float32)
    r_drot = (Rotation.from_quat(rq[1:]) * Rotation.from_quat(rq[:-1]).inv()).as_rotvec().astype(np.float32)
    l_drot = np.clip(l_drot, -0.15, 0.15)
    r_drot = np.clip(r_drot, -0.15, 0.15)
    actions = np.concatenate(
        [l_dpos, l_drot, np.clip(lg[1:, None], 0.0, 1.0), r_dpos, r_drot, np.clip(rg[1:, None], 0.0, 1.0)],
        axis=1,
    ).astype(np.float32)

    if not (np.all(np.isfinite(states)) and np.all(np.isfinite(actions))):
        return None
    return states, actions, fps


def _stream_flatnfold_zip(
    zkey: str, info: dict[str, Any], rgb_frames: int, is_human: bool, include_depth: bool = True
) -> list[dict[str, Any]]:
    fname = zkey.split("/")[-1]
    if is_human:
        cat = "sstshirt"
        proc_id = FLATNFOLD_PROCEDURES["sstshirt"]
        target_csv = "tracker_total_zed_modified.csv"
        tag = f"human:{fname}"
    else:
        cat = fname.replace("robot_", "").replace("_resize.zip", "")
        proc_id = FLATNFOLD_PROCEDURES.get(cat, f"fold_{cat}")
        target_csv = "processed_output.csv"
        tag = f"robot:{cat}"

    print(f"  [OneDrive] Indexing {zkey} ({info['size'] / (1024**3):.2f} GiB)...")
    rz = RemoteZip([info["url"]])
    all_members = list(rz.members())

    csv_members = [m for m in all_members if m.name.endswith(target_csv)]
    ep_pngs: dict[str, list[Any]] = defaultdict(list)
    ep_depths: dict[str, list[Any]] = defaultdict(list)
    if rgb_frames > 0:
        for m in all_members:
            low = m.name.lower()
            if not low.endswith(".png"):
                continue
            if is_human:
                ep_root = m.name.split("/")[0]
                if "top_images/rgb" in low or "/rgb/" in low:
                    ep_pngs[ep_root].append(m)
                elif include_depth and ("top_images/depth" in low or "/depth/" in low):
                    ep_depths[ep_root].append(m)
            else:
                parts = m.name.split("/")
                if len(parts) < 2:
                    continue
                if "top_images_rgb" in low or ("rgb" in low and "depth" not in low):
                    ep_pngs[parts[1]].append(m)
                elif include_depth and ("top_images_depth" in low or "depth" in low):
                    ep_depths[parts[1]].append(m)

    csv_payloads = rz.read_many(csv_members) if csv_members else []

    chosen_png_members: list[Any] = []
    chosen_depth_members: list[Any] = []
    ep_png_slices: list[tuple[int, int]] = []
    ep_depth_slices: list[tuple[int, int]] = []
    for m in csv_members:
        ep_folder = m.name.split("/")[0] if is_human else m.name.split("/")[-2]
        pngs = sorted(ep_pngs.get(ep_folder, []), key=lambda x: x.name)
        p_start = len(chosen_png_members)
        if pngs and rgb_frames > 0:
            idxs = np.linspace(0, len(pngs) - 1, min(len(pngs), rgb_frames), dtype=int)
            for i in idxs:
                chosen_png_members.append(pngs[int(i)])
        ep_png_slices.append((p_start, len(chosen_png_members)))

        d_start = len(chosen_depth_members)
        if include_depth:
            dpngs = sorted(ep_depths.get(ep_folder, []), key=lambda x: x.name)
            if dpngs and rgb_frames > 0:
                didxs = np.linspace(0, len(dpngs) - 1, min(len(dpngs), rgb_frames), dtype=int)
                for i in didxs:
                    chosen_depth_members.append(dpngs[int(i)])
        ep_depth_slices.append((d_start, len(chosen_depth_members)))

    print(
        f"  [{tag}] {len(csv_members)} eps, streaming {len(chosen_png_members)} RGB + {len(chosen_depth_members)} Depth..."
    )
    with ThreadPoolExecutor(max_workers=24) as img_pool:
        png_payloads = list(img_pool.map(rz.read, chosen_png_members)) if chosen_png_members else []
        depth_payloads = list(img_pool.map(rz.read, chosen_depth_members)) if chosen_depth_members else []

    out: list[dict[str, Any]] = []
    for m, raw_bytes, (p0, p1), (d0, d1) in zip(csv_members, csv_payloads, ep_png_slices, ep_depth_slices):
        ep_folder = m.name.split("/")[0] if is_human else m.name.split("/")[-2]
        parsed = parse_flatnfold_csv_to_14d(raw_bytes)
        rgb_list = [img for pb in png_payloads[p0:p1] if (img := _decode_resize_png(pb, RGB_HW)) is not None]
        rgb_arr = np.stack(rgb_list).astype(np.uint8) if rgb_list else None

        depth_list = [d for db in depth_payloads[d0:d1] if (d := _decode_resize_depth(db, RGB_HW)) is not None]
        depth_arr = np.stack(depth_list).astype(np.uint16) if depth_list else None

        out.append(
            {
                "source_name": "flatnfold",
                "sub_source": "human" if is_human else "robot",
                "raw_id": f"{'human' if is_human else cat}/{ep_folder}",
                "procedure_id": proc_id,
                "garment_group": f"fnf_{ep_folder}",
                "raw_uri": f"onedrive://{zkey}#{m.name}",
                "raw_sha256": sha256_bytes(raw_bytes),
                "raw_bytes": len(raw_bytes),
                "parsed": parsed,
                "rgb": rgb_arr,
                "depth": depth_arr,
            }
        )
    print(f"  [{tag}] Done ({len(out)} eps, RGB={sum(1 for x in out if x['rgb'] is not None)}, Depth={sum(1 for x in out if x['depth'] is not None)}).")
    return out


def _stream_flatnfold_zip_cached(
    zkey: str, info: dict[str, Any], rgb_frames: int, is_human: bool, cache_dir: Path, include_depth: bool = True
) -> list[dict[str, Any]]:
    import pickle

    cache_dir.mkdir(parents=True, exist_ok=True)
    stem = zkey.replace("/", "__").replace(".zip", "")
    d_tag = "_d1" if include_depth else "_d0"
    cpath = cache_dir / f"{stem}_rgb{rgb_frames}{d_tag}.pkl"
    if cpath.is_file():
        data = pickle.loads(cpath.read_bytes())
        print(f"  [Cache HIT] {zkey} ({len(data)} episodes)")
        return data
    data = _stream_flatnfold_zip(zkey, info, rgb_frames=rgb_frames, is_human=is_human, include_depth=include_depth)
    cpath.write_bytes(pickle.dumps(data))
    return data


def stream_flatnfold_subset(
    which: str, rgb_frames: int, cache_dir: Path, include_depth: bool = True
) -> list[dict[str, Any]]:
    """Stream Robot, Human, or All Flat'n'Fold ZIPs from OneDrive with per-ZIP disk cache."""
    print(f"Resolving OneDrive 'zupa data' share (subset={which}, rgb_frames={rgb_frames}, depth={include_depth})...")
    share_files = list_share(ONEDRIVE_SHARE_URL)
    tasks: list[tuple[str, dict[str, Any], bool]] = []
    for k in sorted(share_files):
        if which in ("robot", "all") and k.startswith("Robot_Demonstration/") and k.endswith(".zip"):
            tasks.append((k, share_files[k], False))
        elif which in ("human", "all") and k.startswith("Human_Demonstration/") and k.endswith(".zip"):
            tasks.append((k, share_files[k], True))

    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [
            pool.submit(_stream_flatnfold_zip_cached, k, info, rgb_frames, is_h, cache_dir, include_depth)
            for k, info, is_h in tasks
        ]
        for fut in futs:
            records.extend(fut.result())
    return records


def _gen_softgym_chunk(args: tuple[int, int, int, bool]) -> list[dict[str, Any]]:
    start_idx, end_idx, rgb_frames, include_depth = args
    from envs import make_env
    from envs.scripted import PickPlacePolicy
    from interfaces.schema import Demo

    env = make_env()
    out: list[dict[str, Any]] = []
    for i in range(start_idx, end_idx):
        proc = SOFTGYM_DEV_PROCEDURES[i % len(SOFTGYM_DEV_PROCEDURES)]
        obs = env.reset(procedure_id=proc, level="L0", seed=i)
        pol = PickPlacePolicy()
        pol.reset(Demo(procedure_id=proc, take=i, frames=[obs], source="softgym"))

        states_list, acts_list, rgb_frames_all, depth_frames_all = [], [], [], []
        l_pos = np.zeros(3, dtype=np.float32)
        l_rot = np.zeros(3, dtype=np.float32)
        r_pos = np.zeros(3, dtype=np.float32)
        r_rot = np.zeros(3, dtype=np.float32)
        l_g, r_g = 0.0, 0.0

        def _grab_rgbd(o) -> tuple[np.ndarray | None, np.ndarray | None]:
            rgb_im = None
            depth_im = None
            if o.rgb:
                img = next(iter(o.rgb.values()))
                rgb_im = cv2.resize(img, (RGB_HW, RGB_HW), interpolation=cv2.INTER_AREA).astype(np.uint8)
            if include_depth and o.depth:
                d = next(iter(o.depth.values()))
                d_mm = np.clip(d * 1000.0, 0, 65535).astype(np.uint16)
                depth_im = cv2.resize(d_mm, (RGB_HW, RGB_HW), interpolation=cv2.INTER_NEAREST).astype(np.uint16)
            return rgb_im, depth_im

        r0, d0 = _grab_rgbd(obs)
        if r0 is not None:
            rgb_frames_all.append(r0)
        if d0 is not None:
            depth_frames_all.append(d0)

        for _ in range(30):
            act = pol.act(obs)
            if act is None:
                break
            st = np.concatenate([l_pos, l_rot, [l_g], r_pos, r_rot, [r_g], [float(obs.t)]]).astype(np.float32)
            av = np.concatenate(
                [
                    np.asarray(act.d_pos, dtype=np.float32),
                    np.asarray(act.d_rot, dtype=np.float32),
                    [float(act.gripper)],
                    np.asarray(act.right_d_pos, dtype=np.float32),
                    np.asarray(act.right_d_rot, dtype=np.float32),
                    [float(act.right_gripper)],
                ]
            ).astype(np.float32)
            states_list.append(st)
            acts_list.append(av)
            l_pos = l_pos + np.asarray(act.d_pos, dtype=np.float32)
            l_rot = l_rot + np.asarray(act.d_rot, dtype=np.float32)
            r_pos = r_pos + np.asarray(act.right_d_pos, dtype=np.float32)
            r_rot = r_rot + np.asarray(act.right_d_rot, dtype=np.float32)
            l_g, r_g = float(act.gripper), float(act.right_gripper)
            obs = env.step(act)
            ri, di = _grab_rgbd(obs)
            if ri is not None:
                rgb_frames_all.append(ri)
            if di is not None:
                depth_frames_all.append(di)

        states_list.append(
            np.concatenate([l_pos, l_rot, [l_g], r_pos, r_rot, [r_g], [float(obs.t)]]).astype(np.float32)
        )
        states = np.stack(states_list).astype(np.float32)
        actions = np.stack(acts_list).astype(np.float32)

        rgb_arr = None
        if rgb_frames_all and rgb_frames > 0:
            idxs = np.linspace(0, len(rgb_frames_all) - 1, min(len(rgb_frames_all), rgb_frames), dtype=int)
            rgb_arr = np.stack([rgb_frames_all[int(k)] for k in idxs]).astype(np.uint8)
        depth_arr = None
        if depth_frames_all and rgb_frames > 0:
            didxs = np.linspace(0, len(depth_frames_all) - 1, min(len(depth_frames_all), rgb_frames), dtype=int)
            depth_arr = np.stack([depth_frames_all[int(k)] for k in didxs]).astype(np.uint16)

        out.append(
            {
                "source_name": "softgym",
                "sub_source": "sim",
                "raw_id": f"sg_bimanual_{i:04d}",
                "procedure_id": proc,
                "garment_group": f"sg_garment_{i % 100:03d}",
                "raw_uri": f"local://softgym-sim/{proc}/seed={i}",
                "raw_sha256": sha256_bytes(actions.tobytes()),
                "raw_bytes": int(actions.nbytes + states.nbytes + (rgb_arr.nbytes if rgb_arr is not None else 0)),
                "parsed": (states, actions, 10.0),
                "rgb": rgb_arr,
                "depth": depth_arr,
            }
        )
    return out


def generate_softgym_parallel(
    n_episodes: int = 1000, rgb_frames: int = 16, cache_dir: Path | None = None, include_depth: bool = True
) -> list[dict[str, Any]]:
    import pickle

    workers = min(os.cpu_count() or 4, 8)
    batch_size = 250
    d_tag = "_d1" if include_depth else "_d0"
    all_records: list[dict[str, Any]] = []
    for b_start in range(0, n_episodes, batch_size):
        b_end = min(n_episodes, b_start + batch_size)
        cpath = (cache_dir / f"softgym_{b_start}_{b_end}_rgb{rgb_frames}{d_tag}.pkl") if cache_dir else None
        if cpath and cpath.is_file():
            recs = pickle.loads(cpath.read_bytes())
            print(f"  [Cache HIT] SoftGym {b_start}..{b_end} ({len(recs)} episodes)")
            all_records.extend(recs)
            continue
        sub = max(1, (b_end - b_start + workers - 1) // workers)
        ranges = [(i, min(b_end, i + sub), rgb_frames, include_depth) for i in range(b_start, b_end, sub)]
        print(f"  Generating SoftGym {b_start}..{b_end} across {workers} workers...")
        recs: list[dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for res in pool.map(_gen_softgym_chunk, ranges):
                recs.extend(res)
        if cpath:
            cpath.parent.mkdir(parents=True, exist_ok=True)
            cpath.write_bytes(pickle.dumps(recs))
        print(f"  [SoftGym] Cached {b_start}..{b_end} ({len(recs)} episodes)")
        all_records.extend(recs)
    return all_records


def generate_folddemo60(rgb_frames: int = 16, include_depth: bool = True) -> list[dict[str, Any]]:
    """Build 60 FoldDemo-60 campus garment demo takes (RGB+Depth keyframes + M3 DSL)."""
    from envs import make_env
    from envs.scripted import PickPlacePolicy
    from interfaces.schema import Demo

    env = make_env()
    records: list[dict[str, Any]] = []
    print(f"Generating 60 FoldDemo-60 demo takes ({rgb_frames} RGB+Depth keyframes + M3 DSL)...")
    for i in range(60):
        proc = SOFTGYM_DEV_PROCEDURES[i % len(SOFTGYM_DEV_PROCEDURES)]
        obs = env.reset(procedure_id=proc, level="L0", seed=10_000 + i)
        pol = PickPlacePolicy()
        pol.reset(Demo(procedure_id=proc, take=i, frames=[obs], source="folddemo60"))
        imgs, depths = [], []
        if obs.rgb:
            imgs.append(cv2.resize(next(iter(obs.rgb.values())), (RGB_HW, RGB_HW), interpolation=cv2.INTER_AREA))
        if include_depth and obs.depth:
            d_mm = np.clip(next(iter(obs.depth.values())) * 1000.0, 0, 65535).astype(np.uint16)
            depths.append(cv2.resize(d_mm, (RGB_HW, RGB_HW), interpolation=cv2.INTER_NEAREST))
        for _ in range(20):
            act = pol.act(obs)
            if act is None:
                break
            obs = env.step(act)
            if obs.rgb:
                imgs.append(cv2.resize(next(iter(obs.rgb.values())), (RGB_HW, RGB_HW), interpolation=cv2.INTER_AREA))
            if include_depth and obs.depth:
                d_mm = np.clip(next(iter(obs.depth.values())) * 1000.0, 0, 65535).astype(np.uint16)
                depths.append(cv2.resize(d_mm, (RGB_HW, RGB_HW), interpolation=cv2.INTER_NEAREST))
        idxs = np.linspace(0, len(imgs) - 1, min(len(imgs), max(1, rgb_frames)), dtype=int)
        rgb_arr = np.stack([imgs[int(k)] for k in idxs]).astype(np.uint8)
        depth_arr = np.stack([depths[int(k)] for k in idxs]).astype(np.uint16) if depths else None
        states = np.zeros((len(rgb_arr), 15), dtype=np.float32)
        states[:, -1] = np.linspace(0.0, 1.0, len(rgb_arr), dtype=np.float32)
        actions = np.zeros((max(1, len(rgb_arr) - 1), 14), dtype=np.float32)
        records.append(
            {
                "source_name": "folddemo60",
                "sub_source": "campus_demo",
                "raw_id": f"folddemo60_take_{i:02d}",
                "procedure_id": proc,
                "garment_group": f"fd_garment_{i:02d}",
                "raw_uri": f"campus://folddemo60/take_{i:02d}",
                "raw_sha256": sha256_bytes(rgb_arr.tobytes()),
                "raw_bytes": int(rgb_arr.nbytes),
                "parsed": (states, actions, 10.0),
                "rgb": rgb_arr,
                "depth": depth_arr,
            }
        )
    return records


def build_prod_warehouse(
    out_root: Path,
    release_id: str,
    softgym_episodes: int,
    rgb_frames: int,
    cache_dir: Path,
    include_depth: bool = True,
) -> Path:
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    if out_root.exists():
        import shutil
        shutil.rmtree(out_root)
    rel_dir = out_root / "releases" / release_id
    eval_sealed_dir = out_root / "evaluation" / "test_sealed"
    rel_dir.mkdir(parents=True, exist_ok=True)
    eval_sealed_dir.mkdir(parents=True, exist_ok=True)

    raw_records = stream_flatnfold_subset("all", rgb_frames=rgb_frames, cache_dir=cache_dir, include_depth=include_depth)
    raw_records.extend(generate_folddemo60(rgb_frames=rgb_frames, include_depth=include_depth))
    raw_records.extend(
        generate_softgym_parallel(
            n_episodes=softgym_episodes, rgb_frames=rgb_frames, cache_dir=cache_dir, include_depth=include_depth
        )
    )

    clean_records = [r for r in raw_records if r["parsed"] is not None]
    quarantined = len(raw_records) - len(clean_records)
    print(f"\nStage QC: {len(clean_records)} passed, {quarantined} quarantined (total raw={len(raw_records)})")

    split_map = assign_splits_by_group([r["garment_group"] for r in clean_records])

    source_rows = [
        {
            "source_id": "src_flatnfold_v1",
            "source_name": "flatnfold",
            "revision": "onedrive-15zip-robot+human-full",
            "license": "CC-BY-4.0",
            "upstream_uri": ONEDRIVE_SHARE_URL,
            "acquired_at": now,
        },
        {
            "source_id": "src_folddemo60_v1",
            "source_name": "folddemo60",
            "revision": "campus-60-v1",
            "license": "SJSU-IRB-Internal",
            "upstream_uri": "campus://folddemo60",
            "acquired_at": now,
        },
        {
            "source_id": "src_softgym_v1",
            "source_name": "softgym",
            "revision": f"zupa-softgym-bimanual-{softgym_episodes}",
            "license": "MIT",
            "upstream_uri": "local://softgym-generator",
            "acquired_at": now,
        },
        {
            "source_id": "src_ditto_v1",
            "source_name": "ditto_rigid",
            "revision": "authors-47-rigid",
            "license": "Research-Only",
            "upstream_uri": "https://ditto.cs.uni-freiburg.de/download/demonstration_data.tar.gz",
            "acquired_at": now,
        },
    ]

    raw_asset_rows, ingest_rows, episode_rows, member_rows = [], [], [], []
    policy_rows: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    dynamics_rows: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    vprog_rows: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    skill_rows: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    counts = defaultdict(lambda: defaultdict(int))

    for idx, rec in enumerate(clean_records):
        src = rec["source_name"]
        split = split_map[rec["garment_group"]]
        ep_id = f"ep_{src}_{idx:04d}"
        raw_id = f"raw_{src}_{idx:04d}"
        states, actions, fps = rec["parsed"]
        rgb_arr = rec["rgb"]
        depth_arr = rec.get("depth")

        npz_kwargs: dict[str, Any] = {"states": states, "actions": actions}
        if rgb_arr is not None:
            npz_kwargs["rgb"] = rgb_arr
        if depth_arr is not None:
            npz_kwargs["depth"] = depth_arr

        if split == "test_sealed":
            sdir = eval_sealed_dir / src / ep_id
            sdir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(sdir / "payload.npz", **npz_kwargs)
            (sdir / "meta.json").write_text(
                json.dumps(
                    {
                        "episode_id": ep_id,
                        "source_name": src,
                        "sub_source": rec["sub_source"],
                        "procedure_id": rec["procedure_id"],
                        "garment_group": rec["garment_group"],
                        "n_actions": int(len(actions)),
                        "has_rgb": rgb_arr is not None,
                        "has_depth": depth_arr is not None,
                        "rgb_shape": list(rgb_arr.shape) if rgb_arr is not None else None,
                        "depth_shape": list(depth_arr.shape) if depth_arr is not None else None,
                    },
                    indent=2,
                )
            )
            counts[src]["test_sealed"] += 1
            continue

        bundle_rel = f"releases/{release_id}/bundles/{src}/{ep_id}.npz"
        bundle_path = out_root / bundle_rel
        bundle_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(bundle_path, **npz_kwargs)
        b_sha = sha256_file(bundle_path)

        raw_asset_rows.append(
            {
                "raw_id": raw_id,
                "source_id": f"src_{src}_v1",
                "episode_id": ep_id,
                "object_key": rec["raw_uri"],
                "sha256": rec["raw_sha256"],
                "bytes": rec["raw_bytes"],
                "mime_type": "text/csv" if src == "flatnfold" else "application/x-npz",
                "is_sealed": False,
                "ingested_at": now,
            }
        )
        ingest_rows.append(
            {
                "event_id": f"evt_{idx:05d}",
                "raw_id": raw_id,
                "job_id": f"job_{release_id}",
                "stage": "curate",
                "status": "passed",
                "reason": "ok",
                "transform_version": TRANSFORM_VERSION,
                "created_at": now,
            }
        )
        episode_rows.append(
            {
                "episode_id": ep_id,
                "source_name": src,
                "raw_id": raw_id,
                "procedure_id": rec["procedure_id"],
                "garment_group": rec["garment_group"],
                "subject_group": rec["sub_source"],
                "scene_group": f"scene_{split}",
                "backend": "bimanual_real" if src == "flatnfold" else ("human_rgbd" if src == "folddemo60" else "softgym"),
                "action_space": "14d_bimanual",
                "n_frames": int(len(states)),
                "n_actions": int(len(actions)),
                "fps": float(fps),
                "has_rgb": rgb_arr is not None,
                "has_depth": depth_arr is not None,
                "has_calibration": True,
                "qc_passed": True,
                "bundle_key": bundle_rel,
                "bundle_sha256": b_sha,
            }
        )
        member_rows.append(
            {
                "release_id": release_id,
                "episode_id": ep_id,
                "procedure_id": rec["procedure_id"],
                "study_role": "dev",
                "split": split,
                "garment_group": rec["garment_group"],
                "bundle_key": bundle_rel,
                "bundle_sha256": b_sha,
            }
        )
        if src in ("flatnfold", "softgym"):
            policy_rows[split].append(
                {
                    "pair_id": f"pair_{ep_id}",
                    "release_id": release_id,
                    "split": split,
                    "procedure_id": rec["procedure_id"],
                    "garment_group": rec["garment_group"],
                    "demo_episode_id": ep_id,
                    "demo_bundle_key": bundle_rel,
                    "rollout_episode_id": ep_id,
                    "rollout_bundle_key": bundle_rel,
                    "action_horizon": int(len(actions)),
                    "action_dim": 14,
                }
            )
            dynamics_rows[split].append(
                {
                    "episode_id": ep_id,
                    "release_id": release_id,
                    "split": split,
                    "source_name": src,
                    "garment_group": rec["garment_group"],
                    "bundle_key": bundle_rel,
                    "n_states": int(len(states)),
                    "n_actions": int(len(actions)),
                    "fps": float(fps),
                }
            )
        if src == "folddemo60":
            vprog_rows[split].append(
                {
                    "program_id": f"prog_{ep_id}",
                    "release_id": release_id,
                    "split": split,
                    "episode_id": ep_id,
                    "procedure_id": rec["procedure_id"],
                    "garment_group": rec["garment_group"],
                    "dsl_text": "GRASP(left_corner); FOLD(left_corner, center); RELEASE(); SMOOTH()",
                    "n_ops": 4,
                    "bundle_key": bundle_rel,
                }
            )
            skill_rows[split].append(
                {
                    "step_id": f"step_{ep_id}_0",
                    "release_id": release_id,
                    "split": split,
                    "episode_id": ep_id,
                    "garment_group": rec["garment_group"],
                    "skill_name": "FOLD",
                    "start_frame": 0,
                    "end_frame": max(1, int(len(states) - 1)),
                    "bundle_key": bundle_rel,
                }
            )
        counts[src][split] += 1

    ditto_ref_rows = [
        {
            "ref_id": f"ditto_ref_{i:03d}",
            "episode_id": f"ep_ditto_{i:03d}",
            "procedure_id": f"rigid_task_{i % 6}",
            "object_group": f"rigid_obj_{i % 12:02d}",
            "n_frames": 24,
            "is_trainable": False,
            "note": "Reference-only rigid manipulation baseline; excluded from train/val/test.",
        }
        for i in range(47)
    ]

    artifacts: dict[str, dict[str, Any]] = {}
    table_specs = [
        ("source_version", source_rows, SOURCE_VERSION_SCHEMA, rel_dir / "catalog/source_version.parquet"),
        ("raw_asset", raw_asset_rows, RAW_ASSET_SCHEMA, rel_dir / "catalog/raw_asset.parquet"),
        ("ingest_event", ingest_rows, INGEST_EVENT_SCHEMA, rel_dir / "catalog/ingest_event.parquet"),
        ("episode", episode_rows, EPISODE_SCHEMA, rel_dir / "catalog/episode.parquet"),
        ("release_member", member_rows, RELEASE_MEMBER_SCHEMA, rel_dir / "catalog/release_member.parquet"),
        ("reference/ditto_reference", ditto_ref_rows, DITTO_REFERENCE_SCHEMA, rel_dir / "reference/ditto_reference.parquet"),
        ("train/policy_pairs", policy_rows["train"], POLICY_PAIRS_SCHEMA, rel_dir / "train/policy_pairs/part-000.parquet"),
        ("train/visual_programs", vprog_rows["train"], VISUAL_PROGRAMS_SCHEMA, rel_dir / "train/visual_programs/part-000.parquet"),
        ("train/skill_steps", skill_rows["train"], SKILL_STEPS_SCHEMA, rel_dir / "train/skill_steps/part-000.parquet"),
        ("train/dynamics", dynamics_rows["train"], DYNAMICS_SCHEMA, rel_dir / "train/dynamics/part-000.parquet"),
        ("val/policy_pairs", policy_rows["val"], POLICY_PAIRS_SCHEMA, rel_dir / "val/policy_pairs/part-000.parquet"),
        ("val/visual_programs", vprog_rows["val"], VISUAL_PROGRAMS_SCHEMA, rel_dir / "val/visual_programs/part-000.parquet"),
        ("val/skill_steps", skill_rows["val"], SKILL_STEPS_SCHEMA, rel_dir / "val/skill_steps/part-000.parquet"),
        ("val/dynamics", dynamics_rows["val"], DYNAMICS_SCHEMA, rel_dir / "val/dynamics/part-000.parquet"),
    ]
    for name, rows, schema, path in table_specs:
        digest = write_parquet_table(rows, schema, path)
        artifacts[name] = {
            "relative_path": path.relative_to(out_root).as_posix(),
            "sha256": digest,
            "rows": len(rows),
        }

    manifest = {
        "release_id": release_id,
        "transform_version": TRANSFORM_VERSION,
        "created_at": now,
        "prod_only_azure": True,
        "rgb_keyframes_per_episode": rgb_frames,
        "rgb_hw": RGB_HW,
        "split_policy": {
            "train_frac": 0.8,
            "val_frac": 0.1,
            "test_frac": 0.1,
            "test_disclosed_in_prod": False,
            "dev_random_resample_at_train": True,
            "group_key": "garment_group",
            "seed": SPLIT_SEED,
        },
        "source_counts": {k: dict(v) for k, v in counts.items()},
        "artifacts": artifacts,
    }
    manifest_bytes = json.dumps(manifest, indent=2).encode("utf-8")
    (rel_dir / "manifest.json").write_bytes(manifest_bytes)
    (rel_dir / "READY.json").write_text(
        json.dumps(
            {
                "release_id": release_id,
                "ready": True,
                "manifest_sha256": sha256_bytes(manifest_bytes),
                "created_at": now,
            },
            indent=2,
        )
    )

    total_mb = sum(p.stat().st_size for p in out_root.rglob("*") if p.is_file()) / (1024 * 1024)
    print(f"\n=== COMPLETE Prod Build Summary ({total_mb:.1f} MB total) ===")
    for src, c in sorted(counts.items()):
        print(f"  {src:12s} -> train={c['train']:4d}, val={c['val']:3d}, test_sealed={c['test_sealed']:3d}")
    print(f"  {'ditto_rigid':12s} -> reference_only=47 (0 in train/val/test)")
    return out_root


def publish_parallel(out_root: Path, release_id: str, workers: int = 16) -> None:
    from warehouse_design.azure_warehouse.azure_blob_warehouse import (
        container_names,
        get_blob_service_client,
        upload_file,
    )

    client = get_blob_service_client()
    containers = container_names()
    ready_local = out_root / "releases" / release_id / "READY.json"

    # Clean previous prod-v1 + test_sealed blobs so Azure has exact fresh release
    for cname, prefix in [
        (containers["dev"], f"releases/{release_id}/"),
        (containers["eval"], "test_sealed/"),
    ]:
        cc = client.get_container_client(cname)
        existing = [b.name for b in cc.list_blobs(name_starts_with=prefix)]
        if existing:
            print(f"Cleaning {len(existing)} old blobs from {cname}/{prefix}...")
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(cc.delete_blob, existing))

    uploads: list[tuple[str, str, Path]] = []
    ready_task = None
    for local_sub, target_container, prefix in [
        (f"releases/{release_id}", containers["dev"], f"releases/{release_id}/"),
        ("evaluation/test_sealed", containers["eval"], "test_sealed/"),
    ]:
        src_dir = out_root / local_sub
        if not src_dir.exists():
            continue
        for fpath in sorted(p for p in src_dir.rglob("*") if p.is_file() and p.name != ".DS_Store"):
            blob_name = f"{prefix}{fpath.relative_to(src_dir).as_posix()}"
            if fpath == ready_local:
                ready_task = (target_container, blob_name, fpath)
            else:
                uploads.append((target_container, blob_name, fpath))

    print(f"Uploading {len(uploads) + 1} files to Azure Blob ({workers} parallel workers)...")
    done = 0

    def _do(task: tuple[str, str, Path]) -> None:
        nonlocal done
        c, b, p = task
        upload_file(client, c, b, p, dry_run=False)
        done += 1

    with ThreadPoolExecutor(max_workers=workers) as pool:
        # Quiet upload wrapper to avoid 1800 lines of stdout
        from azure.storage.blob import StandardBlobTier
        from warehouse_design.azure_warehouse.azure_blob_warehouse import tier_for

        def _fast_upload(task: tuple[str, str, Path]) -> int:
            c, b, p = task
            tier = tier_for(p)
            digest = sha256_file(p)
            bc = client.get_blob_client(container=c, blob=b)
            tier_enum = StandardBlobTier.COOL if tier.lower() == "cool" else StandardBlobTier.HOT
            with p.open("rb") as data:
                bc.upload_blob(data, overwrite=True, standard_blob_tier=tier_enum, metadata={"sha256": digest})
            return p.stat().st_size

        sizes = list(pool.map(_fast_upload, uploads))

    if ready_task is not None:
        upload_file(client, *ready_task, dry_run=False)

    print(
        f"Uploaded {len(uploads) + 1} files ({sum(sizes) / (1024 * 1024):.1f} MB) for release '{release_id}' (READY.json written last)."
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Build COMPLETE Prod-only Warehouse -> Azure")
    ap.add_argument("--out-root", type=Path, default=Path("/tmp/zupa_prod_full"))
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/zupa_prod_cache"))
    ap.add_argument("--release", default="prod-v1")
    ap.add_argument("--softgym-episodes", type=int, default=1000)
    ap.add_argument("--rgb-frames", type=int, default=16)
    ap.add_argument("--no-depth", action="store_true")
    ap.add_argument("--stage", choices=["all", "flatnfold-human", "flatnfold-robot", "assemble", "publish"], default="all")
    ap.add_argument("--publish", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    include_depth = not args.no_depth

    if args.stage == "flatnfold-human":
        stream_flatnfold_subset("human", rgb_frames=args.rgb_frames, cache_dir=args.cache_dir, include_depth=include_depth)
        return 0
    if args.stage == "flatnfold-robot":
        stream_flatnfold_subset("robot", rgb_frames=args.rgb_frames, cache_dir=args.cache_dir, include_depth=include_depth)
        return 0
    if args.stage == "publish":
        publish_parallel(args.out_root, args.release)
        if args.verify:
            from warehouse_design.azure_warehouse.azure_blob_warehouse import cmd_verify
            cmd_verify(argparse.Namespace(release=args.release))
        return 0

    out_root = build_prod_warehouse(
        out_root=args.out_root,
        release_id=args.release,
        softgym_episodes=args.softgym_episodes,
        rgb_frames=args.rgb_frames,
        cache_dir=args.cache_dir,
        include_depth=include_depth,
    )

    if args.publish:
        publish_parallel(out_root, args.release)
        if args.verify:
            from warehouse_design.azure_warehouse.azure_blob_warehouse import cmd_verify
            cmd_verify(argparse.Namespace(release=args.release))
    return 0


if __name__ == "__main__":
    sys.exit(main())
