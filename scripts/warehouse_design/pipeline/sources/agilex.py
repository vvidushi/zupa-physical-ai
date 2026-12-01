"""AgileX bimanual cloth folding (HF ``villekuosmanen/agilex_tian_fold_cloth``, LeRobot format).

Ported from zupa/pipeline/tshirt.py (commit 0129f1f), without DuckDB: per episode one
Parquet file (timestamp, 14-D joint ``action``, 14-D ``observation.state``) and three
AV1 videos. AV1 needs ffmpeg (OpenCV wheels cannot decode it).

Actions stay in the robot's 14-D joint space (``joint_14d``): there are no arm
kinematics to turn them into metric end-effector deltas, so the +/-0.05 m bound does
not apply, and these episodes are not written to the 14-D EE policy/dynamics feeds.

The dataset does not say which garment each episode uses; each episode is treated as
its own garment group until that is known.
"""
from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from warehouse_design.ingest.remote_zip import http_get
from warehouse_design.pipeline.common import Episode, Invalid, Unit, keyframe_index, sha256_bytes
from warehouse_design.pipeline.sources._util import resize_rgb

BASE = "https://huggingface.co/datasets/villekuosmanen/agilex_tian_fold_cloth/resolve/main"
CAMS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
MAIN_CAM = "cam_high"


def ffmpeg_path() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    winget = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet"
    links = winget / "Links" / "ffmpeg.exe"
    if links.is_file():
        return str(links)
    for exe in sorted((winget / "Packages").glob("Gyan.FFmpeg*/*/bin/ffmpeg.exe")):
        return str(exe)
    raise FileNotFoundError("ffmpeg not found: install it (winget install Gyan.FFmpeg) or put it on PATH")


def video_frames(mp4: Path, idx: np.ndarray, out_dir: Path) -> np.ndarray:
    """Frames ``idx`` of a video, RGB, resized to 224x224."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sel = "+".join(f"eq(n\\,{int(i)})" for i in idx)
    subprocess.run([ffmpeg_path(), "-loglevel", "error", "-i", str(mp4), "-vf", f"select='{sel}'",
                    "-fps_mode", "passthrough", str(out_dir / "%03d.png")], check=True)
    frames = [cv2.imread(str(p))[:, :, ::-1] for p in sorted(out_dir.glob("*.png"))]
    return np.stack([resize_rgb(f) for f in frames]) if frames else np.zeros((0, 224, 224, 3), np.uint8)


class AgileXSource:
    name = "agilex"
    has_rgb = True
    max_workers = 2

    def __init__(self, keyframes: int = 16):
        self.keyframes = keyframes
        ffmpeg_path()          # a missing tool is a setup error, not a reason to quarantine data

    def units(self, cache: Path) -> list[Unit]:
        text = http_get(f"{BASE}/meta/episodes.jsonl")[0].decode()
        eps = [json.loads(x) for x in text.splitlines() if x.strip()]
        return [Unit(record_id=f"agilex/{e['episode_index']:06d}", source=self.name, sub_source="robot",
                     procedure_id="fold_cloth_agilex",
                     garment_group=f"agilex|cloth|ep{e['episode_index']:06d}",
                     raw_uri=f"hf://villekuosmanen/agilex_tian_fold_cloth/episode_{e['episode_index']:06d}",
                     ref={"ep": int(e["episode_index"]), "length": int(e.get("length", 0))})
                for e in eps]

    def fetch(self, unit: Unit) -> Episode:
        ep = unit.ref["ep"]
        data = http_get(f"{BASE}/data/chunk-000/episode_{ep:06d}.parquet")[0]
        table = pq.read_table(io.BytesIO(data)).to_pydict()
        order = np.argsort(np.asarray(table["frame_index"]), kind="stable")
        ts = np.asarray(table["timestamp"], np.float64)[order]
        act = np.asarray(table["action"], np.float32)[order]
        st = np.asarray(table["observation.state"], np.float32)[order]
        if act.ndim != 2 or act.shape[1] != 14 or st.shape != act.shape:
            raise Invalid("shape", f"unexpected AgileX shapes: action {act.shape}, state {st.shape}",
                          sha256_bytes(data), len(data))
        states = np.concatenate([st, (ts - ts[0])[:, None].astype(np.float32)], axis=1)
        actions = act[:-1]                      # action t moves state t -> t+1

        idx = keyframe_index(len(ts), self.keyframes)
        digests, n_bytes, cams = [sha256_bytes(data)], len(data), {}
        with tempfile.TemporaryDirectory() as tmp:
            for cam in CAMS:
                mp4 = Path(tmp) / f"{cam}.mp4"
                blob = http_get(f"{BASE}/videos/chunk-000/observation.images.{cam}/episode_{ep:06d}.mp4")[0]
                digests.append(sha256_bytes(blob))
                n_bytes += len(blob)
                mp4.write_bytes(blob)
                cams[cam] = video_frames(mp4, idx, Path(tmp) / cam)
        fps = float((len(ts) - 1) / (ts[-1] - ts[0])) if len(ts) > 1 and ts[-1] > ts[0] else 0.0
        return Episode(
            states=states, actions=actions, fps=fps, action_space="joint_14d", backend="agilex_arm",
            raw_sha256=sha256_bytes("".join(digests).encode()), raw_bytes=n_bytes,
            rgb=cams[MAIN_CAM] if len(cams[MAIN_CAM]) else None,
            extras={f"rgb_{c}": cams[c] for c in CAMS if c != MAIN_CAM},
            meta={"required_cams": tuple(c for c in CAMS if c != MAIN_CAM)},
        )
