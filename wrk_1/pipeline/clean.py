"""Validate interim data, drop bad episodes with a logged reason, standardise."""
from __future__ import annotations

import json

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from zupa_pipeline.manifest import INTERIM, PROCESSED

# Proposed thresholds, not yet ratified by the team.
MIN_DURATION_S = 10.0
MAX_LEN_MISMATCH_FRAMES = 2
MAX_DUP_FRAME_FRAC = 0.5
MIN_VRF_FRAMES = 4
VISIBLE_EPS = 0.01
MASK_RES = 256
MASK_EXTENT = 1.0

AGILEX_FIELDS = {"rgb": "cam_high only", "depth": False, "cam_K": False, "cam_T": False,
                 "garment_mask": False, "landmarks": False, "action": "14-d joint space",
                 "t": True}
VRF_FIELDS = {"rgb": False, "depth": "merged into point cloud", "cam_K": False, "cam_T": False,
              "garment_mask": "top-down mesh silhouette", "landmarks": False,
              "action": False, "t": "source frame index only (fps not documented)"}


def _read_mp4(path) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.stack(frames) if frames else np.empty((0,))


def clean_agilex(extract_rows: list[dict]) -> tuple[list[dict], list[dict]]:
    out = PROCESSED / "agilex_fold"
    out.mkdir(parents=True, exist_ok=True)
    kept, dropped = [], []
    for rec in extract_rows:
        ep = rec["episode_id"]
        drop = _agilex_drop_reason(rec)
        sig_path = INTERIM / "agilex_fold" / f"{ep}_signals.npz"
        if not drop:
            sig = np.load(sig_path)
            rgb = _read_mp4(INTERIM / "agilex_fold" / f"{ep}_cam_high.mp4")
            drop = _agilex_signal_reason(rec, sig, rgb)
        if drop:
            dropped.append({"episode_id": ep, "source": "agilex_fold", "reason": drop[0],
                            "detail": drop[1]})
            continue
        n = len(rgb)
        np.savez_compressed(out / f"{ep}.npz", t=np.arange(n) / rec["fps"], rgb_cam_high=rgb,
                            action=sig["action"][:n], state=sig["state"][:n],
                            effort=sig["effort"][:n])
        dup = _dup_fraction(rgb)
        kept.append({"episode_id": ep, "source": "agilex_fold", "category": "tshirt",
                     "procedure": "tshirt_three_fold", "n_steps": n, "fps": rec["fps"],
                     "duration_s": n / rec["fps"], "dup_frame_frac": dup,
                     "len_gap_frames": rec["src_frames"] - rec["src_rows"],
                     "fields": json.dumps(AGILEX_FIELDS)})
    return kept, dropped


def _agilex_drop_reason(rec: dict) -> tuple[str, str] | None:
    if rec["error"]:
        return "unreadable", rec["error"]
    gap = abs(rec["src_frames"] - rec["src_rows"])
    if gap > MAX_LEN_MISMATCH_FRAMES:
        return "length_mismatch", f"video {rec['src_frames']} vs table {rec['src_rows']} frames"
    if rec["n_frames"] / rec["fps"] < MIN_DURATION_S:
        return "truncated", f"{rec['n_frames'] / rec['fps']:.1f}s < {MIN_DURATION_S}s"
    return None


def _agilex_signal_reason(rec: dict, sig, rgb: np.ndarray) -> tuple[str, str] | None:
    if len(rgb) != rec["n_frames"]:
        return "unreadable", f"re-read {len(rgb)} of {rec['n_frames']} interim frames"
    for key in ("action", "state"):
        bad = int((~np.isfinite(sig[key])).any(axis=1).sum())
        if bad:
            return "non_finite", f"{bad} rows in {key}"
    dup = _dup_fraction(rgb)
    if dup > MAX_DUP_FRAME_FRAC:
        return "frozen_video", f"{dup:.0%} duplicate consecutive frames"
    return None


def _dup_fraction(rgb: np.ndarray) -> float:
    if len(rgb) < 2:
        return 0.0
    same = (rgb[1:] == rgb[:-1]).reshape(len(rgb) - 1, -1).all(axis=1)
    return float(same.mean())


def silhouette(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Top-down occupancy mask of the cloth mesh; y is up in the source frame."""
    xy = (verts[:, [0, 2]] + MASK_EXTENT) / (2 * MASK_EXTENT) * (MASK_RES - 1)
    tri = np.round(xy[faces]).astype(np.int32)
    mask = np.zeros((MASK_RES, MASK_RES), np.uint8)
    cv2.fillPoly(mask, list(tri), 1)
    return mask


def vertex_visibility(verts: np.ndarray, points: np.ndarray) -> np.ndarray:
    dist, _ = cKDTree(points.astype(np.float32)).query(verts, k=1, workers=-1)
    return dist < VISIBLE_EPS


def clean_vrfolding(extract_rows: list[dict]) -> tuple[list[dict], list[dict]]:
    out = PROCESSED / "vrfolding"
    out.mkdir(parents=True, exist_ok=True)
    kept, dropped = [], []
    for rec in extract_rows:
        ep = rec["episode_id"]
        if rec["error"]:
            dropped.append({"episode_id": ep, "source": "vrfolding",
                            "reason": rec["error"].split(":")[0], "detail": rec["error"]})
            continue
        z = np.load(INTERIM / "vrfolding" / f"{ep}.npz")
        reason = _vrf_drop_reason(z)
        if reason:
            dropped.append({"episode_id": ep, "source": "vrfolding", "reason": reason[0],
                            "detail": reason[1]})
            continue
        verts = z["verts"].astype(np.float32)
        masks = np.stack([silhouette(v, z["faces"]) for v in verts])
        visible = np.stack([vertex_visibility(v, p[:n].astype(np.float32))
                            for v, p, n in zip(verts, z["points"], z["n_points"])])
        np.savez_compressed(
            out / f"{ep}.npz", frame=z["frame"], verts=verts, nocs=z["nocs"], faces=z["faces"],
            garment_mask=masks, vertex_visible=visible, grip_l=z["grip_l"], grip_r=z["grip_r"],
            view_points=z["view_points"], n_points=z["n_points"],
        )
        kept.append({"episode_id": ep, "source": "vrfolding", "category": "top",
                     "procedure": "unlabelled_fold", "n_steps": len(z["frame"]), "fps": np.nan,
                     "duration_s": np.nan, "dup_frame_frac": 0.0,
                     "partial_pointcloud_frac": float((z["n_points"] < 30000).mean()),
                     "fields": json.dumps(VRF_FIELDS)})
    return kept, dropped


def _vrf_drop_reason(z) -> tuple[str, str] | None:
    if "verts" not in z.files:
        return "inconsistent_mesh", "vertex count changes within the episode"
    n = len(z["frame"])
    if n < MIN_VRF_FRAMES:
        return "truncated", f"{n} frames < {MIN_VRF_FRAMES}"
    for key in ("points", "verts", "nocs"):
        if not np.isfinite(z[key].astype(np.float32)).all():
            return "non_finite", f"NaN/Inf in {key}"
    if (np.abs(z["verts"]) > 5).any():
        return "out_of_range", "mesh vertex outside +-5 units"
    return None


def clean_flatnfold(extract_rows: list[dict]) -> tuple[list[dict], list[dict]]:
    out = PROCESSED / "flatnfold"
    out.mkdir(parents=True, exist_ok=True)
    kept, dropped = [], []
    for rec in extract_rows:
        kind = rec["episode_id"].split("_")[1]
        df = pd.read_csv(INTERIM / "flatnfold" / f"{kind}_grasp_events.csv")
        n0 = len(df)
        df = df.dropna(subset=["pos_left_x", "pos_right_x"], how="all").drop_duplicates()
        df["demo_id"] = df["operator"] + "/" + df["garment"]
        df.to_csv(out / f"{kind}_grasp_events.csv", index=False)
        if n0 != len(df):
            dropped.append({"episode_id": f"flatnfold_{kind}", "source": "flatnfold",
                            "reason": "event_rows_without_pose_or_duplicate",
                            "detail": f"{n0 - len(df)} of {n0} event rows"})
        kept.append({"episode_id": f"flatnfold_{kind}", "source": "flatnfold",
                     "category": "mixed(8)", "procedure": "unlabelled", "n_steps": len(df),
                     "fps": np.nan, "duration_s": np.nan, "dup_frame_frac": np.nan,
                     "fields": json.dumps({"events_only": True})})
    return kept, dropped
