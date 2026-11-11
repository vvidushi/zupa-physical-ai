"""The real T-shirt folding sources, read episode by episode straight from where they live.

    agilex      villekuosmanen/agilex_tian_fold_cloth (HF): 20 bimanual robot episodes,
                joint actions + 3 AV1 camera videos
    vrfolding   ZohebW/vr-folding-data (HF): the VR-Folding folding split zip; its
                T-shirt frames are spread over parts z133..z215
    flatnfold   the team's OneDrive "zupa data" share: Flat'n'Fold short-sleeve T-shirt
                human demonstrations, one zip of ~20 sequences per 20 GB

Each source lists its episodes (``units``) once, caching the listing under
``<cache>/``, and ``fetch`` returns one episode as arrays. Only the bytes an episode
needs are downloaded (range requests into the remote zips), and nothing raw is kept.
"""
from __future__ import annotations

import gzip
import json
import re
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from zupa.interfaces.constants import DEMO_FRAMES
from zupa.pipeline.garments import garment_key, split_garments
from zupa.pipeline.remote_zip import Member, RemoteZip, http_get

IMG = 224
FETCH_THREADS = 6                                  # parallel range requests per episode
HF = "https://huggingface.co/datasets"
AGILEX = f"{HF}/villekuosmanen/agilex_tian_fold_cloth/resolve/main"
AGILEX_CAMS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
VRF_PARTS = f"{HF}/ZohebW/vr-folding-data/resolve/main/data/folding/folding_dataset"
VRF_N_PARTS = 269                                  # .z01 .. .z268 and the final .zip
FNF_SHARE = ("https://1drv.ms/f/c/5732ddcca081a7cb/"
             "IgCk_xpkEfUjRYtvfk-gislCAaomysdnuXgQVv-YRNrBX8U?e=j7ebWp")
FNF_VIEWS = {"front": "bag_images", "top": "bag_top_images", "side": "bag_side_images"}


@dataclass
class Unit:
    """One episode to fetch."""
    record_id: str
    group: str                                      # split key
    meta: dict
    ref: dict = field(default_factory=dict)         # source-specific locator


def demo_index(n: int) -> np.ndarray:
    """DEMO_FRAMES evenly spaced indices into n frames, first and last included."""
    return np.linspace(0, n - 1, DEMO_FRAMES).round().astype(int)


def _resize(img: np.ndarray) -> np.ndarray:
    return cv2.resize(img, (IMG, IMG), interpolation=cv2.INTER_AREA)


def _cached(path: Path, build):
    if path.exists():
        with gzip.open(path, "rt") as f:
            return json.load(f)
    data = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        json.dump(data, f)
    return data


def _download(url: str) -> bytes:
    return http_get(url)[0]


# --- AgileX ------------------------------------------------------------------------


class AgileX:
    name = "agilex"

    def units(self, cache: Path) -> list[Unit]:
        eps = [json.loads(x) for x in _download(f"{AGILEX}/meta/episodes.jsonl").decode().splitlines() if x]
        return [Unit(f"agilex/{e['episode_index']:06d}", f"agilex|{e['episode_index']}",
                     {"procedure": "fold_tshirt", "garment": "tshirt", "length": e["length"]},
                     {"ep": e["episode_index"]}) for e in eps]

    def fetch(self, u: Unit) -> dict:
        import duckdb

        ep = u.ref["ep"]
        with tempfile.TemporaryDirectory() as tmp:
            pq = Path(tmp) / "ep.parquet"
            pq.write_bytes(_download(f"{AGILEX}/data/chunk-000/episode_{ep:06d}.parquet"))
            with duckdb.connect() as con:                    # own connection: fetches run in threads
                rows = con.execute(f"SELECT timestamp, action, \"observation.state\" FROM '{pq}' "
                                   "ORDER BY frame_index").fetchall()
            out = {"t": np.array([r[0] for r in rows], np.float32),
                   "joint_action": np.array([r[1] for r in rows], np.float32),
                   "joint_state": np.array([r[2] for r in rows], np.float32)}
            idx = demo_index(len(rows))
            for cam in AGILEX_CAMS:
                mp4 = Path(tmp) / f"{cam}.mp4"
                mp4.write_bytes(_download(f"{AGILEX}/videos/chunk-000/observation.images.{cam}/episode_{ep:06d}.mp4"))
                out[f"demo_rgb_{cam}"] = _video_frames(mp4, idx, Path(tmp) / cam)
        out["demo_t"] = out["t"][idx]
        return out


def _video_frames(mp4: Path, idx: np.ndarray, out_dir: Path) -> np.ndarray:
    """Frames ``idx`` of an AV1 video via ffmpeg (OpenCV wheels cannot decode AV1)."""
    out_dir.mkdir()
    sel = "+".join(f"eq(n\\,{i})" for i in idx)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(mp4), "-vf", f"select='{sel}'",
                    "-fps_mode", "passthrough", str(out_dir / "%02d.png")], check=True)
    frames = [cv2.imread(str(p))[:, :, ::-1] for p in sorted(out_dir.glob("*.png"))]
    return np.stack([_resize(f) for f in frames]) if frames else np.zeros((0, IMG, IMG, 3), np.uint8)


# --- VR-Folding --------------------------------------------------------------------

_VRF_SAMPLE = re.compile(r"Tshirt/samples/(\d+)_Tshirt_(\d+)_(\d+)/(.+)$")
_VRF_KEEP = {"grip_vertex_id/left_grip_vertex_id/0": "gl", "grip_vertex_id/right_grip_vertex_id/0": "gr",
             "mesh/cloth_verts/0.0": "v", "mesh/cloth_verts/.zarray": "vz"}


class VRFolding:
    """The release has no hand poses (only the 8 MB example does). Each frame has the
    cloth mesh and, per hand, the id of the grasped mesh vertex, so a hand's position
    while it holds the cloth is that vertex's position."""

    name = "vrfolding"

    def __init__(self):
        self.zip = RemoteZip([f"{VRF_PARTS}.z{i:02d}" for i in range(1, VRF_N_PARTS)] + [f"{VRF_PARTS}.zip"])

    def _category_at(self, pos: int) -> str:
        m = next(self.zip.members(int(pos), block=1 << 16))
        return m.name.split("/")[1]

    def _tshirt_start(self) -> int:
        """Categories are contiguous in the directory (Trousers, Skirt, Tshirt, Top);
        bisect for the first Tshirt record."""
        lo, hi = 0, self.zip.cd_size
        order = ["Trousers", "Skirt", "Tshirt", "Top"]
        while hi - lo > 1 << 16:
            mid = (lo + hi) // 2
            if order.index(self._category_at(mid)) < order.index("Tshirt"):
                lo = mid
            else:
                hi = mid
        return lo

    def _index(self) -> dict:
        frames: dict[str, dict[int, dict]] = defaultdict(dict)
        seen = False
        for m in self.zip.members(self._tshirt_start()):
            hit = _VRF_SAMPLE.search(m.name)
            if not hit:
                if seen and "/Tshirt/" not in m.name:
                    break
                continue
            seen = True
            inst, video, frame, rest = hit.groups()
            if rest in _VRF_KEEP:
                frames[f"{inst}_{video}"].setdefault(int(frame), {})[_VRF_KEEP[rest]] = \
                    [m.disk, m.offset, m.csize, m.usize, m.method]
        return {k: {str(f): v for f, v in sorted(fr.items())} for k, fr in frames.items()}

    def units(self, cache: Path) -> list[Unit]:
        index = _cached(cache / "vrfolding_tshirt_index.json.gz", self._index)
        return [Unit(f"vrfolding/{key}", f"vrfolding|{key.split('_')[0]}",
                     {"procedure": "fold_tshirt", "garment": f"tshirt_{key.split('_')[0]}", "length": len(fr)},
                     {"frames": fr}) for key, fr in sorted(index.items())]

    def fetch(self, u: Unit) -> dict:
        from numcodecs import Blosc

        blosc = Blosc()
        frames = sorted(((int(f), m) for f, m in u.ref["frames"].items()), key=lambda x: x[0])
        frames = [(f, m) for f, m in frames if {"gl", "gr", "v"} <= m.keys()]
        vz = next((m["vz"] for _, m in frames if "vz" in m), None)
        shape = tuple(json.loads(self.zip.read(Member("", *vz)))["shape"]) if vz else (-1, 3)

        def one(m: dict) -> tuple[list[int], np.ndarray]:
            gl, gr, v = self.zip.read_many([Member("", *m[k]) for k in ("gl", "gr", "v")])
            g = [int(np.frombuffer(blosc.decode(b), "<i4")[0]) for b in (gl, gr)]
            return g, np.frombuffer(blosc.decode(v), "<f4").reshape(shape)

        with ThreadPoolExecutor(FETCH_THREADS) as pool:
            got = list(pool.map(one, [m for _, m in frames]))
        grip, verts = [g for g, _ in got], [v for _, v in got]
        grip = np.array(grip, np.int32).reshape(-1, 2)
        grasp = np.full((len(frames), 2, 3), np.nan, np.float32)
        for t, (g, v) in enumerate(zip(grip, verts)):
            for h in (0, 1):
                if 0 <= g[h] < len(v):
                    grasp[t, h] = v[g[h]]
        idx = demo_index(len(frames)) if frames else np.zeros(0, int)
        return {"t": np.array([f for f, _ in frames], np.float32), "grip_vertex": grip,
                "grasp_left": grasp[:, 0], "grasp_right": grasp[:, 1],
                "demo_cloth": np.stack([verts[i] for i in idx]).astype(np.float16) if frames else np.zeros((0, 0, 3)),
                "demo_t": np.array([frames[i][0] for i in idx], np.float32)}


# --- Flat'n'Fold -------------------------------------------------------------------

_FNF_POINT = re.compile(r"'([xyzw])':\s*([-0-9.eE+]+)")


def _vec(cell: str, keys: str) -> list[float]:
    d = dict(_FNF_POINT.findall(cell))
    return [float(d[k]) for k in keys]


def parse_tracker(text: str) -> dict:
    """tracker_total_zed_modified.csv -> per-hand (T, 8): xyz, quaternion xyzw, gripper."""
    import csv
    import io

    rows = list(csv.DictReader(io.StringIO(text)))
    t = np.array([int(r["time"]) for r in rows], np.int64)
    hands = {}
    for h in ("left", "right"):
        hands[h] = np.array([[*_vec(r[f"{h}_pos"], "xyz"), *_vec(r[f"{h}_ori"], "xyzw"), float(r[f"{h}_gripper"])]
                             for r in rows], np.float32)
    return {"t_ns": t, **hands}


class FlatNFold:
    name = "flatnfold"

    def __init__(self, kinds=("Human_Demonstration",), link: str = FNF_SHARE):
        self.kinds, self.link = kinds, link
        self._zips: dict[str, RemoteZip] = {}
        self._listing: dict | None = None

    def _files(self, fresh: bool = False) -> dict:
        """The share's zips for ``kinds``; download URLs expire, so ``fresh`` re-lists."""
        from zupa.pipeline.onedrive import list_share

        if fresh or self._listing is None:
            self._listing = {k: v for k, v in list_share(self.link).items()
                             if k.endswith(".zip") and k.split("/")[0] in self.kinds and v["size"] > 0}
        return self._listing

    def _zip(self, path: str) -> RemoteZip:
        if path not in self._zips:
            self._zips[path] = RemoteZip([self._files()[path]["url"]],
                                         lambda: [self._files(fresh=True)[path]["url"]])
        return self._zips[path]

    def _index(self) -> dict:
        seqs: dict[str, dict] = {}
        for path in sorted(self._files()):
            z = self._zip(path)
            for m in z.members():
                parts = m.name.split("/")
                if len(parts) < 2 or not parts[1]:
                    continue
                seq, rest = parts[0], "/".join(parts[1:])
                ref = [m.disk, m.offset, m.csize, m.usize, m.method]
                s = seqs.setdefault(f"{Path(path).stem}/{seq}", {"zip": path, "seq": seq, "files": {}, "rgb": {}})
                if rest in ("bag/tracker_total_zed_modified.csv", "result.json", "total_time.json",
                            "tracker_info.json"):
                    s["files"][rest] = ref
                for view, folder in FNF_VIEWS.items():
                    if rest.startswith(f"{folder}/rgb/") and rest.endswith(".png"):
                        s["rgb"].setdefault(view, []).append([rest, *ref])
        for s in seqs.values():
            for frames in s["rgb"].values():
                frames.sort()
        return seqs

    def units(self, cache: Path) -> list[Unit]:
        index = _cached(cache / "flatnfold_tshirt_index.json.gz", self._index)
        garments = {key: garment_key(s["seq"]) for key, s in index.items()}  # "lp_sstshirt_grey_3" -> "sstshirt_grey"
        split = split_garments(set(garments.values()))                     # the 298-80 source-index split
        out = []
        for key, s in sorted(index.items()):
            garment = garments[key]
            out.append(Unit(f"flatnfold/{key}", f"flatnfold|{garment}",
                            {"procedure": "fold_tshirt", "garment": garment, "split": split[garment],
                             "kind": "robot" if "robot" in s["zip"].lower() else "human"}, s))
        return out

    def fetch(self, u: Unit) -> dict:
        z, s = self._zip(u.ref["zip"]), u.ref
        rd = lambda ref: z.read(Member("", *ref))
        f = s["files"]
        if "bag/tracker_total_zed_modified.csv" not in f:
            return {"t": np.zeros(0, np.float32)}
        tr = parse_tracker(rd(f["bag/tracker_total_zed_modified.csv"]).decode())
        out = {"t": ((tr["t_ns"] - tr["t_ns"][0]) / 1e9).astype(np.float32), "left": tr["left"], "right": tr["right"]}
        for name in ("result.json", "total_time.json"):
            if name in f:
                out[name.split(".")[0]] = np.array(rd(f[name]).decode())
        picks = [(view, frames[i][1:]) for view, frames in s["rgb"].items() for i in demo_index(len(frames))]
        with ThreadPoolExecutor(FETCH_THREADS) as pool:
            pngs = list(pool.map(rd, [ref for _, ref in picks]))
        for view in s["rgb"]:
            imgs = [cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR) for (v, _), b in zip(picks, pngs) if v == view]
            out[f"demo_rgb_{view}"] = np.stack([_resize(im[:, :, ::-1]) for im in imgs if im is not None])
        stamps = [int(Path(fr[0]).stem) for fr in s["rgb"].get("front", [])]
        if stamps:
            out["demo_t"] = ((np.array(stamps)[demo_index(len(stamps))] - tr["t_ns"][0]) / 1e9).astype(np.float32)
        return out


SOURCES = {"agilex": AgileX, "vrfolding": VRFolding, "flatnfold": FlatNFold}

