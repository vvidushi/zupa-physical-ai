"""VR-Folding T-shirt folding videos (HF ``ZohebW/vr-folding-data``, a mirror of the
GarmentTracking CVPR 2023 release), read from the split zip by HTTP range requests.

Ported from zupa/pipeline/tshirt.py (commit 0129f1f). The release has no hand poses:
each frame has the cloth mesh and, per hand, the id of the grasped mesh vertex. A
hand's position while it holds the cloth is that vertex's position; while it does not
hold the cloth its position is unknown, so it is carried forward and its step is 0.
Rotation is not available (0). ``fps`` is unknown (stored as 0); the state time
column is the frame index.

Requires ``numcodecs`` (Blosc-compressed zarr chunks).
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from warehouse_design.ingest.remote_zip import Member, RemoteZip
from warehouse_design.pipeline.common import Episode, Invalid, Unit, keyframe_index, sha256_bytes
from warehouse_design.pipeline.sources._util import cached_json

HF = "https://huggingface.co/datasets"
PARTS = f"{HF}/ZohebW/vr-folding-data/resolve/main/data/folding/folding_dataset"
N_PARTS = 269                                  # .z01 .. .z268 and the final .zip
FETCH_THREADS = 6
_SAMPLE = re.compile(r"Tshirt/samples/(\d+)_Tshirt_(\d+)_(\d+)/(.+)$")
_KEEP = {"grip_vertex_id/left_grip_vertex_id/0": "gl", "grip_vertex_id/right_grip_vertex_id/0": "gr",
         "mesh/cloth_verts/0.0": "v", "mesh/cloth_verts/.zarray": "vz"}
_ORDER = ["Trousers", "Skirt", "Tshirt", "Top"]


class VRFoldingSource:
    name = "vrfolding"
    has_rgb = False               # the release has meshes, not camera images
    max_workers = 2

    def __init__(self, keyframes: int = 16):
        self.keyframes = keyframes
        self._zip: RemoteZip | None = None

    @property
    def zip(self) -> RemoteZip:
        if self._zip is None:
            self._zip = RemoteZip([f"{PARTS}.z{i:02d}" for i in range(1, N_PARTS)] + [f"{PARTS}.zip"])
        return self._zip

    def _category_at(self, pos: int) -> str:
        m = next(self.zip.members(int(pos), block=1 << 16))
        return m.name.split("/")[1]

    def _tshirt_start(self) -> int:
        """Categories are contiguous in the directory; bisect for the first Tshirt record."""
        lo, hi = 0, self.zip.cd_size
        while hi - lo > 1 << 16:
            mid = (lo + hi) // 2
            if _ORDER.index(self._category_at(mid)) < _ORDER.index("Tshirt"):
                lo = mid
            else:
                hi = mid
        return lo

    def _index(self) -> dict:
        frames: dict[str, dict[int, dict]] = defaultdict(dict)
        seen = False
        for m in self.zip.members(self._tshirt_start()):
            hit = _SAMPLE.search(m.name)
            if not hit:
                if seen and "/Tshirt/" not in m.name:
                    break
                continue
            seen = True
            inst, video, frame, rest = hit.groups()
            if rest in _KEEP:
                frames[f"{inst}_{video}"].setdefault(int(frame), {})[_KEEP[rest]] = \
                    [m.name, m.disk, m.offset, m.csize, m.usize, m.method]
        return {k: {str(f): v for f, v in sorted(fr.items())} for k, fr in frames.items()}

    def units(self, cache: Path) -> list[Unit]:
        index = cached_json(Path(cache) / "vrfolding" / "tshirt_index.json.gz", self._index)
        return [Unit(record_id=f"vrfolding/{key}", source=self.name, sub_source="vr",
                     procedure_id="fold_tshirt_basic",
                     garment_group=f"vrfolding|tshirt|{key.split('_')[0]}",
                     raw_uri=f"hf://ZohebW/vr-folding-data/folding/Tshirt/{key}",
                     ref={"frames": fr}) for key, fr in sorted(index.items())]

    def fetch(self, unit: Unit) -> Episode:
        from numcodecs import Blosc

        blosc = Blosc()
        frames = sorted(((int(f), m) for f, m in unit.ref["frames"].items()), key=lambda x: x[0])
        frames = [(f, m) for f, m in frames if {"gl", "gr", "v"} <= m.keys()]
        if len(frames) < 2:
            raise Invalid("raw_files", f"only {len(frames)} complete frames (grip ids + cloth mesh)")
        vz = next((m["vz"] for _, m in frames if "vz" in m), None)
        shape = tuple(json.loads(self.zip.read(Member(*vz)))["shape"]) if vz else (-1, 3)

        def one(m: dict) -> tuple[list[bytes], np.ndarray, list[int]]:
            raw = self.zip.read_many([Member(*m[k]) for k in ("gl", "gr", "v")])
            g = [int(np.frombuffer(blosc.decode(b), "<i4")[0]) for b in raw[:2]]
            return raw, np.frombuffer(blosc.decode(raw[2]), "<f4").reshape(shape), g

        with ThreadPoolExecutor(FETCH_THREADS) as pool:
            got = list(pool.map(one, [m for _, m in frames]))
        digest = sha256_bytes(b"".join(sha256_bytes(b).encode() for raw, _, _ in got for b in raw))
        n_bytes = sum(len(b) for raw, _, _ in got for b in raw)
        grip = np.array([g for _, _, g in got], np.int32).reshape(-1, 2)
        verts = [v for _, v, _ in got]

        held = np.zeros((len(frames), 2), bool)
        pos = np.full((len(frames), 2, 3), np.nan, np.float64)
        for t, (g, v) in enumerate(zip(grip, verts)):
            for h in (0, 1):
                if 0 <= g[h] < len(v):
                    held[t, h], pos[t, h] = True, v[g[h]]
        for h in (0, 1):                       # carry the last known position forward (and back)
            known = np.flatnonzero(held[:, h])
            if len(known) == 0:
                pos[:, h] = 0.0
                continue
            idx = np.maximum.accumulate(np.where(held[:, h], np.arange(len(frames)), -1))
            idx[idx < 0] = known[0]
            pos[:, h] = pos[idx, h]

        t = np.array([f for f, _ in frames], np.float32)
        zero = np.zeros((len(frames), 3))
        states = np.concatenate([pos[:, 0], zero, held[:, :1], pos[:, 1], zero, held[:, 1:], t[:, None]],
                                axis=1).astype(np.float32)
        acts = []
        for h in (0, 1):
            d = np.diff(pos[:, h], axis=0)
            d[~(held[1:, h] & held[:-1, h])] = 0.0          # motion is known only while holding
            acts += [d, np.zeros_like(d), held[1:, h:h + 1].astype(np.float64)]
        actions = np.concatenate(acts, axis=1).astype(np.float32)

        idx = keyframe_index(len(frames), self.keyframes)
        return Episode(
            states=states, actions=actions, fps=0.0, action_space="human_bimanual_14d", backend="vr",
            raw_sha256=digest, raw_bytes=n_bytes,
            extras={"demo_cloth": np.stack([verts[i] for i in idx]).astype(np.float16),
                    "grip_vertex": grip, "frame_index": t},
            meta={"rotation_available": False},
        )
