"""Flat'n'Fold from the team's OneDrive share, read by HTTP range requests.

Human takes: ``Human_Demonstration/*.zip`` -> ``<take>/bag/tracker_total_zed_modified.csv``.
Robot takes: ``Robot_Demonstration/robot_<cat>_resize.zip`` -> ``robot_<cat>_resize/<take>/processed_output.csv``.
Both CSVs have ``time`` (ns), ``{left,right}_pos`` / ``_ori`` (quaternion xyzw) / ``_gripper``.

The episode keeps the full recorded rate (no downsampling); oversized steps are split
later by ``transform.subdivide``. Keyframes come from the top camera only
(``bag_top_images/rgb`` and ``/depth``), matching the loader's ``cam_top``.
"""
from __future__ import annotations

import csv
import io
import re
import threading
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from warehouse_design.ingest.onedrive import list_share
from warehouse_design.ingest.remote_zip import Member, RemoteZip
from warehouse_design.pipeline.common import (
    Episode,
    Invalid,
    Unit,
    keyframe_index,
    sha256_bytes,
)
from warehouse_design.pipeline.garments import flatnfold_group
from warehouse_design.pipeline.sources._util import cached_json, decode_depth, decode_rgb

# Same share and procedure map as warehouse_design/azure_warehouse/build_prod_from_raw.py
SHARE_URL = (
    "https://1drv.ms/f/c/5732ddcca081a7cb/IgCk_xpkEfUjRYtvfk-gislCAaomysdnuXgQVv-YRNrBX8U?e=ylqoqR"
)
PROCEDURES = {
    "sstshirt": "fold_tshirt_basic",
    "lstshirt": "fold_tshirt_long",
    "ssshirt": "fold_shirt_short",
    "lsshirt": "fold_shirt_long",
    "sweater": "fold_sweater",
    "napkin30": "fold_napkin_30",
    "napkin45": "fold_napkin_45",
}
KINDS = {"human": "Human_Demonstration/", "robot": "Robot_Demonstration/"}
HUMAN_CSV = "bag/tracker_total_zed_modified.csv"
ROBOT_CSV = "processed_output.csv"
TOP_RGB = re.compile(r"/bag_top_images/rgb/(\d+)\.png$")
TOP_DEPTH = re.compile(r"/bag_top_images/depth/(\d+)\.png$")
_POINT = re.compile(r"'([xyzw])':\s*([-0-9.eE+]+)")


def _vec(cell: str, keys: str) -> list[float]:
    d = dict(_POINT.findall(cell or ""))
    return [float(d[k]) for k in keys]


def parse_tracker(text: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """CSV -> (t_ns [T], left [T, 8], right [T, 8], rows_total, rows_unparseable).
    Per hand: xyz, quaternion xyzw, gripper."""
    t, hands, bad, total = [], {"left": [], "right": []}, 0, 0
    for r in csv.DictReader(io.StringIO(text)):
        total += 1
        try:
            row = {h: [*_vec(r[f"{h}_pos"], "xyz"), *_vec(r[f"{h}_ori"], "xyzw"), float(r[f"{h}_gripper"])]
                   for h in ("left", "right")}
            ti = int(r["time"])
        except (KeyError, ValueError, TypeError):
            bad += 1
            continue
        t.append(ti)
        for h, values in hands.items():
            values.append(row[h])
    return (np.array(t, np.int64), np.array(hands["left"], np.float64).reshape(-1, 8),
            np.array(hands["right"], np.float64).reshape(-1, 8), total, bad)


def to_contract(t_ns: np.ndarray, left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Absolute hand poses -> states [T, 15] and delta actions [T-1, 14] (no clipping)."""
    order = np.argsort(t_ns, kind="stable")
    t_ns, left, right = t_ns[order], left[order], right[order]
    t = (t_ns - t_ns[0]) / 1e9
    per_state, per_action = [], []
    for h in (left, right):
        q = h[:, 3:7]
        if (np.linalg.norm(q, axis=1) < 1e-8).any():
            raise Invalid("quaternion", "zero-length orientation quaternion in tracker data")
        rot = Rotation.from_quat(q)
        per_state += [h[:, :3], rot.as_rotvec(), h[:, 7:8]]
        per_action += [np.diff(h[:, :3], axis=0), (rot[1:] * rot[:-1].inv()).as_rotvec(), h[1:, 7:8]]
    states = np.concatenate([*per_state, t[:, None]], axis=1).astype(np.float32)
    actions = np.concatenate(per_action, axis=1).astype(np.float32)
    fps = float((len(t) - 1) / t[-1]) if len(t) > 1 and t[-1] > 0 else 0.0
    return states, actions, fps


class FlatNFoldSource:
    name = "flatnfold"
    has_rgb = True
    max_workers = 4

    def __init__(self, kinds=("human", "robot"), keyframes: int = 16, depth: bool = True,
                 link: str = SHARE_URL):
        self.kinds, self.keyframes, self.depth, self.link = tuple(kinds), keyframes, depth, link
        self._listing: dict | None = None
        self._zips: dict[str, RemoteZip] = {}
        self._lock = threading.Lock()

    # --- remote access -------------------------------------------------------------

    def _files(self, fresh: bool = False) -> dict:
        """The share's zips for ``kinds``; download URLs expire, so ``fresh`` re-lists."""
        with self._lock:
            if fresh or self._listing is None:
                prefixes = tuple(KINDS[k] for k in self.kinds)
                self._listing = {k: v for k, v in list_share(self.link).items()
                                 if k.endswith(".zip") and k.startswith(prefixes) and v["size"] > 0}
            return self._listing

    def _zip(self, path: str) -> RemoteZip:
        if path not in self._zips:
            url = self._files()[path]["url"]
            z = RemoteZip([url], lambda: [self._files(fresh=True)[path]["url"]])
            with self._lock:
                self._zips.setdefault(path, z)
        return self._zips[path]

    # --- listing -------------------------------------------------------------------

    def _index_zip(self, path: str) -> dict:
        human = path.startswith(KINDS["human"])
        eps: dict[str, dict] = {}
        for m in self._zip(path).members():
            parts = m.name.split("/")
            take = parts[0] if human else (parts[1] if len(parts) > 2 else "")
            if not take:
                continue
            ref = [m.name, m.disk, m.offset, m.csize, m.usize, m.method]
            e = eps.setdefault(take, {"csv": None, "rgb": [], "depth": []})
            if m.name.endswith("/" + (HUMAN_CSV if human else ROBOT_CSV)):
                e["csv"] = ref
            elif (hit := TOP_RGB.search(m.name)):
                e["rgb"].append([int(hit.group(1)), ref])
            elif (hit := TOP_DEPTH.search(m.name)):
                e["depth"].append([int(hit.group(1)), ref])
        for e in eps.values():
            e["rgb"].sort()
            e["depth"].sort()
        return eps

    def units(self, cache: Path) -> list[Unit]:
        out: dict[str, Unit] = {}
        for path in sorted(self._files()):
            human = path.startswith(KINDS["human"])
            stem = Path(path).stem
            index = cached_json(Path(cache) / "flatnfold" / f"{stem}.json.gz", lambda p=path: self._index_zip(p))
            cat = "sstshirt" if human else stem.removeprefix("robot_").removesuffix("_resize")
            kind = "human" if human else "robot"
            for take, e in sorted(index.items()):
                rid = f"flatnfold/{kind}/{take}"
                if rid in out:
                    raise ValueError(f"duplicate Flat'n'Fold take {take!r} in {path} and {out[rid].ref['zip']}")
                out[rid] = Unit(
                    record_id=rid, source=self.name, sub_source=kind,
                    procedure_id=PROCEDURES.get(cat, f"fold_{cat}"),
                    garment_group=flatnfold_group(take),
                    raw_uri=f"onedrive://{path}#{e['csv'][0] if e['csv'] else take}",
                    ref={"zip": path, **e},
                )
        return list(out.values())

    # --- one episode ---------------------------------------------------------------

    def fetch(self, unit: Unit) -> Episode:
        z, ref = self._zip(unit.ref["zip"]), unit.ref
        if ref["csv"] is None:
            raise Invalid("raw_files", "tracker CSV missing from the take")
        raw = z.read(Member(*ref["csv"]))
        raw_sha = sha256_bytes(raw)
        t_ns, left, right, total, bad = parse_tracker(raw.decode("utf-8", errors="replace"))
        if len(t_ns) < 2:
            raise Invalid("parse", f"tracker CSV has {len(t_ns)} parseable rows of {total}", raw_sha, len(raw))
        states, actions, fps = to_contract(t_ns, left, right)

        meta = {"bad_row_share": bad / max(total, 1),
                "rows_total": total, "rows_unparseable": bad}

        rgb = depth = None
        picks = [ref["rgb"][i][1] for i in keyframe_index(len(ref["rgb"]), self.keyframes)]
        dpicks = ([ref["depth"][i][1] for i in keyframe_index(len(ref["depth"]), self.keyframes)]
                  if self.depth else [])
        blobs = z.read_many([Member(*r) for r in picks + dpicks]) if picks or dpicks else []
        imgs = [im for b in blobs[:len(picks)] if (im := decode_rgb(b)) is not None]
        deps = [d for b in blobs[len(picks):] if (d := decode_depth(b)) is not None]
        if imgs:
            rgb = np.stack(imgs)
        if deps:
            depth = np.stack(deps)
        return Episode(
            states=states, actions=actions, fps=fps,
            action_space="human_bimanual_14d" if unit.sub_source == "human" else "bimanual_ee_14d",
            backend="human_rgbd" if unit.sub_source == "human" else "bimanual_real",
            raw_sha256=raw_sha, raw_bytes=len(raw), rgb=rgb, depth=depth, meta=meta,
        )
