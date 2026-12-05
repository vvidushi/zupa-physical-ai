"""Data loaders. The zero-update constraint and 80/10/10 sealed-test isolation are enforced here, in code.

Rule 1: a loader asked for a held-out procedure or sealed test episode in a training split RAISES.
Rule 2: every loader returns the shared schema types or verified Gold Parquet records.
Rule 3: GPU Lab trainers read staged Azure Blob releases (`prod/dev-v1/` with `READY.json`)
        and may randomly resample 80% train / 10% val by `garment_group` within the 90% dev pool.
"""
from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from interfaces.constants import DEMO_FRAMES
from interfaces.schema import Demo, Episode, HandTrack, Landmark, Obs

REPO_ROOT = Path(__file__).resolve().parents[2]
SPLITS_PATH = REPO_ROOT / "configs" / "splits.yaml"


class HeldOutLeakError(RuntimeError):
    """Raised when a held-out procedure or sealed test split is requested for training."""


def load_splits() -> dict:
    with open(SPLITS_PATH) as f:
        return yaml.safe_load(f)


def dev_procedures() -> list[str]:
    return list(load_splits()["dev"])


def heldout_procedures() -> list[str]:
    return list(load_splits()["heldout"])


def assert_not_heldout(procedure_ids: Iterable[str], split: str) -> None:
    """Guard. Call this at the top of every training-time data path."""
    if split not in ("train", "val"):
        return
    leaked = sorted(set(procedure_ids) & set(heldout_procedures()))
    if leaked:
        raise HeldOutLeakError(
            f"Held-out procedures {leaked} requested with split={split!r}. "
            "The held-out set is opened once, in 298B Phase 7."
        )


def load_warehouse_dev_splits(
    prod_dir: Path,
    seed: int | None = None,
    val_frac_of_dev: float = 1.0 / 9.0,
) -> tuple[list[dict], list[dict]]:
    """Load the 90% trainable dev pool from a staged Azure Blob Gold release (`prod/<release_id>/`).

    Enforces:
      - `READY.json` exists and `ready == True`
      - Zero `test` / `sealed` rows anywhere in `release_member.parquet`
      - Disjoint `garment_group`s between `train` and `val`
      - If `seed` is provided, randomly resamples ~80% train / ~10% val (8:1 within the 90% dev pool)
        by `garment_group` so trainers can randomize train/val without ever touching the 10% sealed test set.
    """
    import pyarrow.parquet as pq

    ready_path = prod_dir / "READY.json"
    if not ready_path.is_file():
        raise FileNotFoundError(f"Release not ready: missing {ready_path}")
    ready = json.loads(ready_path.read_text())
    if ready.get("ready") is not True:
        raise RuntimeError(f"Release {prod_dir} is not marked ready")

    members = pq.read_table(prod_dir / "catalog/release_member.parquet").to_pylist()
    bad_splits = {m["split"] for m in members} - {"train", "val"}
    if bad_splits:
        raise HeldOutLeakError(f"Forbidden split(s) {sorted(bad_splits)} found in prod release_member!")
    assert_not_heldout([m["procedure_id"] for m in members], split="train")

    if seed is None:
        train = [m for m in members if m["split"] == "train"]
        val = [m for m in members if m["split"] == "val"]
    else:
        groups = sorted({m["garment_group"] for m in members})
        rng = np.random.default_rng(seed)
        perm = [groups[i] for i in rng.permutation(len(groups))]
        n_val = max(1, round(val_frac_of_dev * len(perm))) if len(perm) > 1 else 0
        val_groups = set(perm[:n_val])
        train = [m for m in members if m["garment_group"] not in val_groups]
        val = [m for m in members if m["garment_group"] in val_groups]

    overlap = {m["garment_group"] for m in train} & {m["garment_group"] for m in val}
    if overlap:
        raise HeldOutLeakError(f"garment_group leakage between train and val: {sorted(overlap)}")
    return train, val


def _resolve_prod_dir(prod_dir: Path | str | None) -> Path:
    """Resolve a staged Azure Blob Gold release directory containing `READY.json`."""
    candidates: list[Path] = []
    if prod_dir is not None:
        candidates.append(Path(prod_dir))
    else:
        for env_var in ("ZUPA_WAREHOUSE_PROD_DIR", "ZUPA_PROD_DIR"):
            val = os.environ.get(env_var)
            if val:
                candidates.append(Path(val))
        candidates.extend([
            REPO_ROOT / "data" / "warehouse" / "prod-v1",
            REPO_ROOT / "data" / "warehouse" / "releases" / "prod-v1",
            Path("/tmp/zupa_prod_rgbd16/releases/prod-v1"),
        ])

    for cand in candidates:
        if (cand / "READY.json").is_file():
            return cand
        # Also accept parent root that contains `releases/prod-v1/READY.json`
        nested = cand / "releases" / "prod-v1"
        if (nested / "READY.json").is_file():
            return nested

    tried = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"No staged warehouse release with READY.json found (tried: {tried}). "
        "Stage a release via `python scripts/warehouse_design/azure_warehouse/azure_blob_warehouse.py "
        "stage-local --release prod-v1 --dest data/warehouse` or pass `prod_dir=...` / "
        "set `ZUPA_WAREHOUSE_PROD_DIR`."
    )


def _resolve_bundle_path(prod_dir: Path, bundle_key: str) -> Path:
    """Resolve `bundle_key` from `episode.parquet` under either staging layout."""
    direct = prod_dir / bundle_key
    if direct.is_file():
        return direct
    # `bundle_key` often starts with `releases/<release_id>/bundles/...`
    parts = Path(bundle_key).parts
    if len(parts) >= 3 and parts[0] == "releases":
        rel_inside = prod_dir / Path(*parts[2:])
        if rel_inside.is_file():
            return rel_inside
        if len(prod_dir.parents) >= 2:
            from_root = prod_dir.parents[1] / bundle_key
            if from_root.is_file():
                return from_root
    raise FileNotFoundError(f"Episode bundle not found for key {bundle_key!r} under {prod_dir}")


def _parse_landmarks_dict(raw: dict) -> dict[str, Landmark]:
    """Convert a JSON/dict landmark mapping into `dict[str, Landmark]`."""
    out: dict[str, Landmark] = {}
    for name, val in raw.items():
        if isinstance(val, Landmark):
            out[name] = val
        elif isinstance(val, dict):
            xyz = np.asarray(val["xyz"], dtype=np.float32)
            uv = np.asarray(val.get("uv", [0.0, 0.0]), dtype=np.float32)
            out[name] = Landmark(
                xyz=xyz,
                uv=uv,
                visible=bool(val.get("visible", True)),
                confidence=float(val.get("confidence", 1.0)),
            )
        else:
            xyz = np.asarray(val, dtype=np.float32)
            out[name] = Landmark(
                xyz=xyz,
                uv=np.zeros(2, dtype=np.float32),
                visible=True,
                confidence=1.0,
            )
    return out


def load_demo(
    procedure_id: str,
    take: int = 0,
    *,
    prod_dir: Path | str | None = None,
    episode_id: str | None = None,
    source: str | None = None,
    split: str | None = None,
    num_frames: int = DEMO_FRAMES,
    annotations_dir: Path | str | None = None,
    frame: str = "raw",
) -> Demo:
    """Load a single demonstration from a staged Azure Blob Gold release (`prod-v1`).

    Args:
        procedure_id: Canonical procedure name (e.g. ``"fold_tshirt_basic"``,
            ``"fold_towel_half"``, ``"fold_napkin_triangle"``).
        take: Zero-based index among matching episodes (sorted by ``episode_id``).
        prod_dir: Path to staged release directory containing ``READY.json``.
            Defaults to ``$ZUPA_WAREHOUSE_PROD_DIR`` or standard local staging paths.
        episode_id: Select a specific development episode instead of a positional
            ``take``. The procedure, source and split filters still apply.
        source: Optional source filter (``"flatnfold"``, ``"folddemo60"``, ``"softgym"``).
            When ``None``, matches any available source (preferring human demos first:
            ``flatnfold`` -> ``folddemo60`` -> ``softgym``).
        split: Optional split filter (``"train"`` or ``"val"``). Never allows sealed test.
        num_frames: Number of ``Obs`` frames in ``Demo.frames`` (defaults to ``DEMO_FRAMES``).
        annotations_dir: Optional external directory containing ``hands/`` and
            ``landmarks/`` episode sidecars. Defaults to the release directory.
        frame: ``"raw"`` (default) returns coordinates as stored. ``"sim"`` converts a
            Flat'n'Fold demo from the tracker frame to the simulator frame (z up, table at
            z = 0, standard-shirt scale; see ``interfaces/frames.py``): positions, rotations,
            action deltas, hands and landmarks together. SoftGym demos are already in the
            simulator frame and are returned unchanged. Images are never changed.

    Returns:
        A ``Demo`` populated with ``num_frames`` ``Obs`` keyframes (RGB + Depth in metres)
        plus full-length ``states``, ``actions``, ``fps``, ``episode_id``, and optional
        ``landmarks`` and ``hands`` when matching sidecars are present. Without
        fingertip sidecars, ``hands`` is None: legacy tracker positions are not fingertips.
        With ``frame="raw"``, Flat'n'Fold states, actions, hands and landmarks are in the raw
        tracker frame, not simulator z-up.
    """
    import pyarrow.parquet as pq

    from interfaces import frames as fr

    if frame not in fr.FRAMES:
        raise ValueError(f"frame must be one of {fr.FRAMES}, got {frame!r}")
    if episode_id is not None and take != 0:
        raise ValueError("select a demo by episode_id or take, not both")
    if split is not None and split not in ("train", "val"):
        raise HeldOutLeakError(f"load_demo only accepts split in ('train', 'val', None), got {split!r}")

    rel_dir = _resolve_prod_dir(prod_dir)
    ready = json.loads((rel_dir / "READY.json").read_text())
    if ready.get("ready") is not True:
        raise RuntimeError(f"Release {rel_dir} is not marked ready")

    members = pq.read_table(rel_dir / "catalog/release_member.parquet").to_pylist()
    member_by_id = {m["episode_id"]: m for m in members}
    bad_splits = {m["split"] for m in members} - {"train", "val"}
    if bad_splits:
        raise HeldOutLeakError(f"Forbidden split(s) {sorted(bad_splits)} found in prod release_member!")

    episodes = pq.read_table(rel_dir / "catalog/episode.parquet").to_pylist()
    source_rank = {"flatnfold": 0, "folddemo60": 1, "softgym": 2}

    matches: list[dict] = []
    for ep in episodes:
        if ep["procedure_id"] != procedure_id:
            continue
        if source is not None and ep["source_name"] != source:
            continue
        mem = member_by_id.get(ep["episode_id"])
        if mem is None or (split is not None and mem["split"] != split):
            continue
        matches.append(ep)

    if episode_id is not None and not any(ep["episode_id"] == episode_id for ep in matches):
        raise KeyError(f"Episode {episode_id!r} is not in the matching development demos")

    if not matches:
        avail_procs = sorted({ep["procedure_id"] for ep in episodes})
        avail_srcs = sorted({ep["source_name"] for ep in episodes if ep["procedure_id"] == procedure_id})
        raise KeyError(
            f"No demo found for procedure_id={procedure_id!r} (source={source!r}, split={split!r}) "
            f"in {rel_dir}. Available procedures: {avail_procs}; sources for procedure: {avail_srcs}."
        )

    matches.sort(key=lambda r: (source_rank.get(r["source_name"], 99), r["episode_id"]))
    if episode_id is not None:
        take = next(i for i, ep in enumerate(matches) if ep["episode_id"] == episode_id)
    if take < 0 or take >= len(matches):
        raise IndexError(
            f"take={take} out of range for procedure_id={procedure_id!r} "
            f"(source={source!r}, found {len(matches)} matching takes)."
        )

    rec = matches[take]
    bundle_path = _resolve_bundle_path(rel_dir, rec["bundle_key"])
    with np.load(bundle_path, allow_pickle=False) as bundle:
        states = np.asarray(bundle["states"], dtype=np.float32) if "states" in bundle else None
        actions = np.asarray(bundle["actions"], dtype=np.float32) if "actions" in bundle else None
        rgb_arr = np.asarray(bundle["rgb"], dtype=np.uint8) if "rgb" in bundle else None
        depth_arr = np.asarray(bundle["depth"]) if "depth" in bundle else None

    # Optional garment landmarks sidecar: `<rel_dir>/landmarks/<episode_id>.json`
    landmarks: dict[str, Landmark] = {}
    annotations_root = Path(annotations_dir) if annotations_dir is not None else rel_dir
    if annotations_dir is not None and ((annotations_root / "manifest.json").exists()
                                        or (annotations_root / "READY.json").exists()):
        from warehouse_design.annotation_release import verify

        verify(annotations_root, rel_dir)
    lm_sidecar = annotations_root / "landmarks" / f"{rec['episode_id']}.json"
    if lm_sidecar.is_file():
        landmarks = _parse_landmarks_dict(json.loads(lm_sidecar.read_text()))

    # Only expose actual fingertip tracks. Legacy warehouse states hold tracker
    # positions or simulated displacements, neither of which is a HandTrack.
    hands = None
    hand_sidecar = annotations_root / "hands" / f"{rec['episode_id']}.npz"
    if hand_sidecar.is_file():
        with np.load(hand_sidecar, allow_pickle=False) as track:
            hands = {
                hand: HandTrack(t=track["t"].copy(), pos=track[f"{hand}_pos"].copy(),
                                rot=track[f"{hand}_rot"].copy(),
                                gripper=track[f"{hand}_gripper"].copy())
                for hand in ("left", "right")
            }

    if frame == "sim" and rec["source_name"] in fr.TRACKER_FRAME_SOURCES:
        states = fr.states_to_sim(states) if states is not None else None
        actions = fr.actions_to_sim(actions) if actions is not None else None
        landmarks = {name: replace(lm, xyz=fr.points_to_sim(lm.xyz).astype(np.float32))
                     for name, lm in landmarks.items()}
        if hands is not None:
            hands = {hand: replace(h, pos=fr.points_to_sim(h.pos).astype(h.pos.dtype),
                                   rot=fr.orientations_to_sim(h.rot).astype(h.rot.dtype))
                     for hand, h in hands.items()}
    elif frame == "sim" and rec["source_name"] not in fr.SIM_FRAME_SOURCES:
        raise ValueError(f"no simulator-frame conversion for source {rec['source_name']!r}")

    fps = float(rec.get("fps") or 10.0)
    n_states = len(states) if states is not None else int(rec.get("n_frames") or num_frames)
    duration_s = max(0.0, (n_states - 1) / max(fps, 1e-6))
    if hands is not None:
        duration_s = float(hands["left"].t[-1])

    # Build `num_frames` uniformly sampled Obs keyframes
    n_rgb = len(rgb_arr) if rgb_arr is not None and len(rgb_arr) > 0 else 0
    n_depth = len(depth_arr) if depth_arr is not None and len(depth_arr) > 0 else 0
    rgb_idx = np.linspace(0, n_rgb - 1, num_frames, dtype=int) if n_rgb > 0 else None
    depth_idx = np.linspace(0, n_depth - 1, num_frames, dtype=int) if n_depth > 0 else None

    cam_K = {"cam_top": np.eye(3, dtype=np.float32)}
    cam_T = {"cam_top": np.eye(4, dtype=np.float32)}
    frames: list[Obs] = []
    for i in range(num_frames):
        rgb_dict: dict[str, np.ndarray] = {}
        depth_dict: dict[str, np.ndarray] = {}
        if rgb_idx is not None and rgb_arr is not None:
            img = rgb_arr[rgb_idx[i]]
            rgb_dict["cam_top"] = img
            hw = img.shape[:2]
        else:
            hw = (224, 224)
            rgb_dict["cam_top"] = np.zeros((*hw, 3), dtype=np.uint8)

        if depth_idx is not None and depth_arr is not None:
            d_raw = depth_arr[depth_idx[i]]
            # Warehouse stores depth as uint16 millimetres; Obs expects float32 metres
            d_m = d_raw.astype(np.float32) / 1000.0 if d_raw.dtype == np.uint16 else d_raw.astype(np.float32)
            depth_dict["cam_top"] = d_m
        else:
            depth_dict["cam_top"] = np.zeros(hw, dtype=np.float32)

        t_sec = duration_s * (i / max(1, num_frames - 1))
        frames.append(
            Obs(
                rgb=rgb_dict,
                depth=depth_dict,
                cam_K=cam_K,
                cam_T=cam_T,
                garment_mask=np.zeros(hw, dtype=np.uint8),
                landmarks=dict(landmarks),
                t=float(t_sec),
            )
        )

    return Demo(
        procedure_id=rec["procedure_id"],
        take=take,
        frames=frames,
        source=rec["source_name"],
        garment_id=rec.get("garment_group"),
        hands=hands,
        episode_id=rec["episode_id"],
        states=states,
        actions=actions,
        fps=fps,
        landmarks=landmarks or None,
    )


def load_episodes(split: str, procedures: list[str] | None = None) -> Iterator[Episode]:
    """Training tuples. Refuses held-out procedures for train/val splits."""
    procedures = procedures or dev_procedures()
    assert_not_heldout(procedures, split)
    raise NotImplementedError("Stage release from Azure Blob via azure_blob_warehouse.py stage-local")


def load_dsl_pairs(split: str, prod_dir: Path | None = None) -> Iterator[tuple]:
    """Load Model 3 (visual_programs + skill_steps) pairs from a staged Gold release."""
    import pyarrow.parquet as pq

    if split not in ("train", "val"):
        raise HeldOutLeakError(f"load_dsl_pairs only accepts train|val, got {split!r}")
    if prod_dir is None:
        raise FileNotFoundError("Pass prod_dir pointing to staged Azure Blob release (prod/dev-v1)")
    vp_path = prod_dir / split / "visual_programs/part-000.parquet"
    for row in pq.read_table(vp_path).to_pylist():
        yield row["bundle_key"], row["dsl_program"]
