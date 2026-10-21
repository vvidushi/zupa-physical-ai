"""Fetch a small, permitted development sample from each public source.

VR-Folding ships as a 138 GB split zip. Its central directory sits in the last
part, so frames are located there and pulled with HTTP range requests instead of
downloading the archive.
"""
from __future__ import annotations

import hashlib
import json
import random
import struct
import zlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import requests

from zupa_pipeline.manifest import RAW, file_record, write_json, write_manifest

HF = "https://huggingface.co/datasets"
VRF_BASE = f"{HF}/robotflow/vr-folding/resolve/main/data/folding"
VRF_CATEGORY = "Top"
VRF_TOTAL_PARTS = 268
LOCAL_HEADER = 30
LOCAL_EXTRA_SLACK = 256

AGILEX_REPO = f"{HF}/villekuosmanen/agilex_tian_fold_cloth/resolve/main"
AGILEX_CAMS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
FLATNFOLD_RAW = (
    "https://raw.githubusercontent.com/lipeng-zhuang521/flat-n-fold/main/"
    "Grasping_point/Grasping-Bert/grasping/data"
)

_session = requests.Session()


def _get(url: str, rng: tuple[int, int] | None = None, retries: int = 4) -> bytes:
    headers = {"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else {}
    for attempt in range(retries):
        try:
            r = _session.get(url, headers=headers, timeout=120, allow_redirects=True)
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if attempt == retries - 1:
                raise
    raise AssertionError


def _download(url: str, dest: Path) -> Path:
    if not dest.exists() or dest.stat().st_size == 0:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.write_bytes(_get(url))
        tmp.rename(dest)
    return dest


def _parse_central_directory(blob: bytes) -> list[dict]:
    """The last split part starts mid-directory, so resync on the first signature."""
    pos = blob.find(b"PK\x01\x02")
    entries = []
    while blob[pos:pos + 4] == b"PK\x01\x02":
        (_, _, _, _, _, _, _, _, csize, usize, nl, el, cl, disk, _, _, off) = struct.unpack(
            "<4sHHHHHHIIIHHHHHII", blob[pos:pos + 46]
        )
        entries.append({
            "name": blob[pos + 46:pos + 46 + nl].decode(),
            "csize": csize, "usize": usize, "disk": disk, "offset": off,
        })
        pos += 46 + nl + el + cl
    return entries


def _frame_groups(entries: list[dict]) -> OrderedDict[str, list[dict]]:
    groups: OrderedDict[str, list[dict]] = OrderedDict()
    for e in entries:
        parts = e["name"].split("/")
        if len(parts) > 3 and parts[2] == "samples" and "_" in parts[3]:
            groups.setdefault(parts[3], []).append(e)
    return groups


def _group_is_fetchable(g: list[dict]) -> bool:
    """Complete frame group, entirely inside one split part."""
    return len(g) == 50 and len({e["disk"] for e in g}) == 1


def _fetch_group(group: list[dict], root: Path) -> None:
    disk = group[0]["disk"]
    url = f"{VRF_BASE}/folding_dataset.z{disk + 1:02d}"
    start = group[0]["offset"]
    end = group[-1]["offset"] + LOCAL_HEADER + len(group[-1]["name"]) + LOCAL_EXTRA_SLACK
    end += group[-1]["csize"]
    blob = _get(url, (start, end))
    pos = 0
    for _ in group:
        sig, _, _, comp, _, _, _, csize, _, nl, el = struct.unpack("<4sHHHHHIIIHH", blob[pos:pos + 30])
        if sig != b"PK\x03\x04":
            raise OSError(f"bad local header in {url} at {start + pos}")
        name = blob[pos + 30:pos + 30 + nl].decode()
        body = blob[pos + 30 + nl + el:pos + 30 + nl + el + csize]
        pos += 30 + nl + el + csize
        dest = root / name.split("vr_folding_dataset.zarr/")[1]
        if name.endswith("/"):
            dest.mkdir(parents=True, exist_ok=True)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(zlib.decompress(body, -15) if comp == 8 else body)


def fetch_vrfolding(n_episodes: int, seed: int) -> list[dict]:
    root = RAW / "vrfolding"
    index = _download(f"{VRF_BASE}/folding_dataset.zip", root / "_index" / "folding_dataset.zip")
    entries = _parse_central_directory(index.read_bytes())
    groups = _frame_groups(entries)

    episodes: OrderedDict[tuple[str, str], list[str]] = OrderedDict()
    for key, g in groups.items():
        inst, _, seq, _ = key.split("_")
        episodes.setdefault((inst, seq), []).append(key)
    complete = [k for k, frames in episodes.items()
                if all(_group_is_fetchable(groups[f]) for f in frames)]
    chosen = sorted(random.Random(seed).sample(complete, min(n_episodes, len(complete))))
    complete_set = set(complete)
    exclusions = [
        {"episode_id": f"vrf_{inst}_{seq}", "source": "vrfolding", "stage": "download",
         "reason": ("incomplete_frame_group" if any(len(groups[f]) != 50 for f in frames)
                    else "frame_group_spans_two_parts"),
         "detail": f"{len(frames)} frames in index"}
        for (inst, seq), frames in episodes.items() if (inst, seq) not in complete_set
    ]
    write_manifest(exclusions, "download_exclusions")
    write_json({
        "category": VRF_CATEGORY,
        "frame_groups_in_index": len(groups),
        "frame_groups_incomplete": sum(len(g) != 50 for g in groups.values()),
        "frame_groups_spanning_two_parts": sum(len({e["disk"] for e in g}) > 1
                                               for g in groups.values()),
        "episodes_in_index": len(episodes),
        "episodes_fully_fetchable": len(complete),
        "episodes_selected": len(chosen),
        "seed": seed,
    }, "vrfolding_index_stats.json")

    zroot = root / VRF_CATEGORY / "samples"
    jobs = [(groups[f], root) for ep in chosen for f in episodes[ep]
            if not (zroot / f / ".zgroup").exists()]
    with ThreadPoolExecutor(max_workers=24) as pool:
        list(pool.map(lambda j: _fetch_group(*j), jobs))

    rows = []
    for f in sorted(p for p in zroot.iterdir() if p.is_dir()):
        h = hashlib.sha256()
        size = 0
        for p in sorted(f.rglob("*")):
            if p.is_file():
                h.update(p.relative_to(f).as_posix().encode())
                h.update(hashlib.sha256(p.read_bytes()).digest())
                size += p.stat().st_size
        rows.append({
            "source": "vrfolding", "file": str(f.relative_to(RAW)), "bytes": size,
            "sha256": h.hexdigest(), "licence": "MIT", "url": VRF_BASE,
            "date_obtained": date.today().isoformat(),
        })
    return rows


def fetch_agilex(n_episodes: int | None = None) -> list[dict]:
    root = RAW / "agilex_fold"
    meta = ["meta/info.json", "meta/episodes.jsonl", "meta/tasks.jsonl", "meta/episodes_stats.jsonl"]
    for m in meta:
        _download(f"{AGILEX_REPO}/{m}", root / m)
    total = json.loads((root / "meta/info.json").read_text())["total_episodes"]
    eps = range(total if n_episodes is None else min(n_episodes, total))
    targets = [f"data/chunk-000/episode_{i:06d}.parquet" for i in eps]
    targets += [f"videos/chunk-000/observation.images.{c}/episode_{i:06d}.mp4"
                for i in eps for c in AGILEX_CAMS]
    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(lambda t: _download(f"{AGILEX_REPO}/{t}", root / t), targets))
    lic = "Apache-2.0"
    return [file_record(p, "agilex_fold", lic, AGILEX_REPO.replace("/resolve/main", ""))
            for p in sorted(root.rglob("*")) if p.is_file()]


def fetch_flatnfold() -> list[dict]:
    root = RAW / "flatnfold"
    rows = []
    for kind in ("human", "robot"):
        dest = _download(f"{FLATNFOLD_RAW}/{kind}/combined_all_gripper_changes.csv",
                         root / f"{kind}_combined_all_gripper_changes.csv")
        rows.append(file_record(dest, "flatnfold", "MIT", "https://github.com/lipeng-zhuang521/flat-n-fold"))
    return rows
