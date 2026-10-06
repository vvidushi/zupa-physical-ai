"""Decode raw downloads to a fixed resolution and frame rate in data/interim/."""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd
import zarr

from zupa_pipeline.manifest import INTERIM, RAW

INTERIM_FPS = 10
INTERIM_HW = (240, 320)
GRIP_SLOTS = 8
MAX_POINTS = 30000


def _sample_indices(n_frames: int, src_fps: float, dst_fps: float) -> np.ndarray:
    return np.floor(np.arange(0, n_frames, src_fps / dst_fps)).astype(int)


def extract_agilex(cam: str = "cam_high") -> list[dict]:
    root = RAW / "agilex_fold"
    out = INTERIM / "agilex_fold"
    out.mkdir(parents=True, exist_ok=True)
    info = json.loads((root / "meta/info.json").read_text())
    src_fps = float(info["fps"])
    rows = []
    for ep in range(info["total_episodes"]):
        rec = {"episode_id": f"agilex_{ep:06d}", "source": "agilex_fold", "error": ""}
        video = root / f"videos/chunk-000/observation.images.{cam}/episode_{ep:06d}.mp4"
        table = root / f"data/chunk-000/episode_{ep:06d}.parquet"
        try:
            df = pd.read_parquet(table)
            frames = _decode_video(video)
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(rec)
            continue
        idx = _sample_indices(min(len(frames), len(df)), src_fps, INTERIM_FPS)
        h, w = INTERIM_HW
        small = np.stack([cv2.resize(frames[i], (w, h), interpolation=cv2.INTER_AREA) for i in idx])
        _write_mp4(out / f"{rec['episode_id']}_{cam}.mp4", small)
        np.savez_compressed(
            out / f"{rec['episode_id']}_signals.npz",
            action=np.stack(df["action"])[idx].astype(np.float32),
            state=np.stack(df["observation.state"])[idx].astype(np.float32),
            effort=np.stack(df["observation.effort"])[idx].astype(np.float32),
            src_index=idx,
        )
        rec.update(src_frames=len(frames), src_rows=len(df), src_fps=src_fps,
                   n_frames=len(idx), fps=INTERIM_FPS)
        rows.append(rec)
    return rows


def _decode_video(path: Path) -> list[np.ndarray]:
    with av.open(str(path)) as container:
        return [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]


def _write_mp4(path: Path, frames: np.ndarray) -> None:
    h, w = frames.shape[1:3]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), INTERIM_FPS, (w, h))
    for f in frames:
        writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    writer.release()


def _pad_grip(ids: np.ndarray) -> np.ndarray:
    out = np.full(GRIP_SLOTS, -1, np.int32)
    out[: len(ids)] = ids
    return out


def _pad_points(a: np.ndarray) -> np.ndarray:
    out = np.zeros((MAX_POINTS, a.shape[1]), a.dtype)
    out[: len(a)] = a
    return out


def extract_vrfolding() -> list[dict]:
    samples = RAW / "vrfolding" / "Top" / "samples"
    out = INTERIM / "vrfolding"
    out.mkdir(parents=True, exist_ok=True)
    episodes: dict[tuple[str, str], list[Path]] = {}
    for p in sorted(samples.iterdir()):
        inst, _, seq, frame = p.name.split("_")
        episodes.setdefault((inst, seq), []).append(p)

    rows = []
    for (inst, seq), paths in episodes.items():
        paths = sorted(paths, key=lambda p: int(p.name.split("_")[-1]))
        rec = {"episode_id": f"vrf_{inst}_{seq}", "source": "vrfolding", "error": "",
               "instance": inst, "sequence": seq, "n_frames": len(paths)}
        frames = []
        try:
            for p in paths:
                g = zarr.open_group(str(p), mode="r", zarr_format=2)
                frames.append({
                    "frame": int(p.name.split("_")[-1]),
                    "points": _pad_points(g["point_cloud/point"][:]),
                    "colors": _pad_points(g["point_cloud/rgb"][:]),
                    "n_points": g["point_cloud/point"].shape[0],
                    "view_points": g["point_cloud/sizes"][:],
                    "verts": g["mesh/cloth_verts"][:],
                    "nocs": g["mesh/cloth_nocs_verts"][:],
                    "faces": g["mesh/cloth_faces_tri"][:],
                    "grip_l": _pad_grip(g["grip_vertex_id/left_grip_vertex_id"][:]),
                    "grip_r": _pad_grip(g["grip_vertex_id/right_grip_vertex_id"][:]),
                    "surface_frac": float(g["marching_cube_mesh/is_vertex_on_surface"][:].mean()),
                    "scale": float(g.attrs["scale"]),
                })
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(rec)
            continue
        n_verts = {f["verts"].shape[0] for f in frames}
        arrays = {k: np.stack([f[k] for f in frames]) for k in
                  ("frame", "points", "colors", "n_points", "view_points", "grip_l", "grip_r",
                   "surface_frac", "scale")}
        if len(n_verts) == 1:
            arrays["verts"] = np.stack([f["verts"] for f in frames])
            arrays["nocs"] = np.stack([f["nocs"] for f in frames])
            arrays["faces"] = frames[0]["faces"]
        else:
            rec["error"] = f"inconsistent_mesh: vertex counts {sorted(n_verts)}"
        np.savez_compressed(out / f"{rec['episode_id']}.npz", **arrays)
        rows.append(rec)
    return rows


def _parse_pose(cell: object) -> dict | None:
    if not isinstance(cell, str):
        return None
    try:
        return ast.literal_eval(cell.replace("\u2212", "-"))
    except (SyntaxError, ValueError):
        return None


def extract_flatnfold() -> list[dict]:
    root = RAW / "flatnfold"
    out = INTERIM / "flatnfold"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for kind in ("human", "robot"):
        df = pd.read_csv(root / f"{kind}_combined_all_gripper_changes.csv")
        unparsed = minus_fixed = 0
        tidy = pd.DataFrame({
            "operator": df["name"], "garment": df["subname"],
            "category": df["subname"].str.split("_").str[0], "event_index": df["index"],
            "time_ns": df["time"], "left_gripper": df["left_gripper"],
            "right_gripper": df["right_gripper"],
        })
        for side in ("left", "right"):
            pos = df[f"original_pos_{side}"].map(_parse_pose)
            unparsed += int((pos.isna() & df[f"original_pos_{side}"].notna()).sum())
            minus_fixed += int(df[f"original_pos_{side}"].astype(str).str.contains("\u2212").sum())
            for axis in "xyz":
                tidy[f"pos_{side}_{axis}"] = pos.map(lambda d, a=axis: d[a] if d else math.nan)
        tidy.to_csv(out / f"{kind}_grasp_events.csv", index=False)
        rows.append({"episode_id": f"flatnfold_{kind}", "source": "flatnfold", "error": "",
                     "n_events": len(tidy),
                     "unicode_minus_cells_repaired": minus_fixed, "unparseable_cells": unparsed})
    return rows
