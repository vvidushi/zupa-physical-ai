"""Model 1 (demo-conditioned ACT) — ONE script: Azure -> train -> best checkpoint -> Azure.

    # on the college GPU lab (needs scripts/warehouse_design/azure_warehouse/.env or AZURE_* env vars)
    python scripts/Model_1/run_m1.py --release prod-v1 --epochs 60

    # smoke test (a few minutes, no upload)
    python scripts/Model_1/run_m1.py --epochs 2 --max-episodes 40 --no-upload

What it does
  1. STAGE   downloads `team-dev/releases/<release>/` from Azure Blob to --data-dir (skips files that are
             already there) and verifies READY.json + manifest SHA-256. The sealed test set is never touched.
  2. DATA    80% train / 10% val by garment_group (`interfaces.loaders.load_warehouse_dev_splits`, which
             raises on any sealed row). Each training item = (demo of the same procedure from ANOTHER
             episode, current RGB keyframe, time, previous action) -> next 16 bimanual 14-D actions.
             Frozen ResNet-18 features are computed once and cached, so training the ACT head is fast.
  3. TRAIN   L1 action-chunk loss (ACT), AdamW + cosine LR, grad clipping, early stopping.
  4. SAVE    `best.pt` (lowest val L1), `last.pt` (resumable), `metrics.jsonl`, `train.log`, `config.json`
             under --out-dir/<run_id>/, and mirrored to `results-private/model_1/<run_id>/` on Azure
             after each epoch and at the end.

Outputs to watch:  train.log (human readable)  and  metrics.jsonl (one JSON object per epoch).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import math
import os
import random
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # make `scripts/` importable

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from interfaces.constants import ACTION_CHUNK, DEMO_FRAMES  # noqa: E402
from interfaces.encoder import DemoEncoder  # noqa: E402
from interfaces.loaders import (  # noqa: E402
    _resolve_bundle_path,
    load_warehouse_dev_splits,
)
from Model_1.train import _SCALE, ACTION_DIM, ActionChunkHead, chunk_loss  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
AZURE_PY = REPO_ROOT / "scripts" / "warehouse_design" / "azure_warehouse" / "azure_blob_warehouse.py"
EXEC_SOURCES = ("flatnfold", "softgym")   # folddemo60 is a human video with no actions: demo-only
SOURCE_ID = {"flatnfold": 0, "softgym": 1, "folddemo60": 2}
log = logging.getLogger("m1")


# =============================================================================================
# Config / logging
# =============================================================================================

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Model 1 (demo-conditioned ACT): Azure -> train -> Azure",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    g = p.add_argument_group("data / azure")
    g.add_argument("--release", default="prod-v1", help="warehouse release id in team-dev/releases/")
    g.add_argument("--data-dir", default=os.getenv("ZUPA_DATA_DIR", "/tmp/zupa_data"),
                   help="local scratch dir for the staged release + feature cache")
    g.add_argument("--skip-download", action="store_true", help="use --data-dir as is (already staged)")
    g.add_argument("--no-upload", action="store_true", help="do not write results to Azure results-private")
    g.add_argument("--results-prefix", default="model_1", help="blob prefix in results-private")
    g.add_argument("--workers", type=int, default=16, help="parallel Azure downloads")
    g.add_argument("--split-seed", type=int, default=None,
                   help="None = release's fixed train/val; int = re-sample train/val by garment_group")
    g.add_argument("--max-episodes", type=int, default=None, help="debug: cap train and val episodes")
    m = p.add_argument_group("model")
    m.add_argument("--backbone", default="resnet18")
    m.add_argument("--no-pretrained", action="store_true", help="random-init backbone (offline machines)")
    m.add_argument("--d-model", type=int, default=256)
    m.add_argument("--layers", type=int, default=4)
    m.add_argument("--heads", type=int, default=8)
    m.add_argument("--no-demo", action="store_true", help="ablation: drop demo conditioning")
    t = p.add_argument_group("training")
    t.add_argument("--epochs", type=int, default=60)
    t.add_argument("--batch-size", type=int, default=128)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--weight-decay", type=float, default=1e-2)
    t.add_argument("--warmup-steps", type=int, default=200)
    t.add_argument("--grad-clip", type=float, default=1.0)
    t.add_argument("--patience", type=int, default=15, help="early stop after N epochs w/o val gain (0=off)")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default="auto", help="auto | cuda | cuda:1 | mps | cpu")
    t.add_argument("--num-workers", type=int, default=0)
    t.add_argument("--log-every", type=int, default=50, help="print a step line every N steps")
    t.add_argument("--resume", default=None, help="path to last.pt to continue a run")
    o = p.add_argument_group("outputs")
    o.add_argument("--out-dir", default=os.getenv("ZUPA_OUT_DIR", "runs/model_1"))
    o.add_argument("--run-name", default=None)
    return p.parse_args(argv)


def setup_logging(run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / "train.log")):
        h.setFormatter(fmt)
        log.addHandler(h)


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =============================================================================================
# Azure: stage release (read) and results (write)
# =============================================================================================

def _azure():
    """Reuse the team's Azure client (auth via .env: Entra ID, connection string or SAS)."""
    spec = importlib.util.spec_from_file_location("azure_blob_warehouse", AZURE_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def stage_release(release: str, data_dir: Path, workers: int) -> Path:
    """Download `team-dev/releases/<release>/` -> data_dir (resumable) and verify the manifest."""
    az = _azure()
    client = az.get_blob_service_client()
    container = az.container_names()["dev"]
    cc = client.get_container_client(container)
    prefix = f"releases/{release}/"
    blobs = [(b.name, b.size) for b in cc.list_blobs(name_starts_with=prefix)]
    if not blobs:
        raise FileNotFoundError(f"No blobs under {container}/{prefix}. Check --release and Azure access.")
    total_mb = sum(s for _, s in blobs) / 2**20
    log.info("STAGE  %s/%s: %d blobs, %.1f MiB -> %s", container, prefix, len(blobs), total_mb, data_dir)

    todo = []
    for name, size in blobs:
        out = data_dir / name
        if not (out.is_file() and out.stat().st_size == size):
            todo.append((name, size))
    log.info("STAGE  %d already present, %d to download", len(blobs) - len(todo), len(todo))

    done = {"n": 0, "bytes": 0}
    t0 = time.time()

    def fetch(item: tuple[str, int]) -> None:
        name, size = item
        out = data_dir / name
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".part")
        tmp.write_bytes(cc.get_blob_client(name).download_blob().readall())
        tmp.replace(out)
        done["n"] += 1
        done["bytes"] += size
        if done["n"] % 100 == 0 or done["n"] == len(todo):
            log.info("STAGE  %d/%d files (%.1f MiB, %.1fs)", done["n"], len(todo), done["bytes"] / 2**20,
                     time.time() - t0)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(fetch, todo))

    rel_dir = data_dir / "releases" / release
    return _verify_release(rel_dir)


def _verify_release(rel_dir: Path) -> Path:
    ready = json.loads((rel_dir / "READY.json").read_text())
    if ready.get("ready") is not True:
        raise RuntimeError(f"{rel_dir} is not marked ready")
    digest = hashlib.sha256((rel_dir / "manifest.json").read_bytes()).hexdigest()
    if digest != ready["manifest_sha256"]:
        raise RuntimeError("manifest.json SHA-256 does not match READY.json (corrupt/partial download)")
    artifacts = json.loads((rel_dir / "manifest.json").read_text()).get("artifacts", {})
    for name in ("episode", "release_member"):
        if artifacts:
            expected = artifacts[name]["sha256"]
            path = rel_dir / "catalog" / f"{name}.parquet"
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise RuntimeError(f"Catalog checksum mismatch: {path}; re-stage the release")
    log.info("STAGE  release verified (READY.json ok, manifest sha256 %s...)", digest[:12])
    return rel_dir


class ResultsSink:
    """Mirror run artefacts to `results-private/<prefix>/<run_id>/`."""

    def __init__(self, enabled: bool, prefix: str, run_id: str, allow_existing: bool = False):
        self.enabled, self.prefix, self.run_id, self._cc = enabled, prefix, run_id, None
        self._uploaded: dict[str, tuple[int, int]] = {}
        if not enabled:
            return
        try:
            az = _azure()
            self._cc = az.get_blob_service_client(max_single_put_size=4 * 1024 * 1024,
                                                 max_block_size=4 * 1024 * 1024).get_container_client(
                                                     az.container_names()["results"])
            if not allow_existing and next(iter(self._cc.list_blobs(name_starts_with=f"{prefix}/{run_id}/")), None):
                raise FileExistsError(f"Azure run already exists: {prefix}/{run_id}")
            log.info("AZURE  results -> %s/%s/%s/", self._cc.container_name, prefix, run_id)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError("Azure results initialization failed; use --no-upload only for local runs") from e

    def upload(self, *paths: Path) -> bool:
        if not self.enabled:
            return True
        success = True
        for p in paths:
            if not p.is_file():
                log.warning("AZURE  missing output: %s", p)
                success = False
                continue
            stat = p.stat()
            signature = (stat.st_size, stat.st_mtime_ns)
            if self._uploaded.get(p.name) == signature:
                continue
            try:
                with p.open("rb") as f:
                    self._cc.upload_blob(f"{self.prefix}/{self.run_id}/{p.name}", f, overwrite=True,
                                         max_concurrency=4)
                self._uploaded[p.name] = signature
            except Exception as e:  # noqa: BLE001
                log.warning("AZURE  upload of %s failed (%s: %s)", p.name, type(e).__name__, e)
                success = False
        return success


# =============================================================================================
# Data
# =============================================================================================

@dataclass
class Ep:
    episode_id: str
    procedure_id: str
    source: str
    split: str
    fps: float
    bundle_key: str
    bundle_sha256: str = ""


def read_episodes(rel_dir: Path, members: list[dict]) -> list[Ep]:
    meta = {r["episode_id"]: r for r in pq.read_table(rel_dir / "catalog/episode.parquet").to_pylist()}
    out = []
    for m in members:
        e = meta[m["episode_id"]]
        out.append(Ep(m["episode_id"], m["procedure_id"], e["source_name"], m["split"],
                      float(e.get("fps") or 10.0), m["bundle_key"], m.get("bundle_sha256") or ""))
    return out


def load_features(rel_dir: Path, eps: list[Ep], encoder: DemoEncoder, cache_path: Path
                  ) -> tuple[dict[str, torch.Tensor], dict[str, np.ndarray]]:
    """Frozen-encoder features of each episode's RGB keyframes (cached) + its (N, 14) actions."""
    cache: dict[str, torch.Tensor] = torch.load(cache_path) if cache_path.is_file() else {}
    acts: dict[str, np.ndarray] = {}
    t0, new = time.time(), 0
    for i, ep in enumerate(eps):
        bundle = _resolve_bundle_path(rel_dir, ep.bundle_key)
        if ep.bundle_sha256:
            with bundle.open("rb") as f:
                actual = hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else None
            if actual is None:
                h = hashlib.sha256()
                with bundle.open("rb") as f:
                    for block in iter(lambda: f.read(1024 * 1024), b""):
                        h.update(block)
                actual = h.hexdigest()
            if actual != ep.bundle_sha256:
                raise RuntimeError(f"Bundle checksum mismatch: {bundle}; remove that file and re-stage")
        with np.load(bundle, allow_pickle=False) as b:
            acts[ep.episode_id] = np.asarray(b["actions"], dtype=np.float32)
            if ep.episode_id not in cache:
                cache[ep.episode_id] = encoder.encode_rgb(np.asarray(b["rgb"], dtype=np.uint8)).cpu()
                new += 1
        if (i + 1) % 200 == 0:
            log.info("FEATS  %d/%d episodes (%d encoded, %.0fs)", i + 1, len(eps), new, time.time() - t0)
    if new:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cache, cache_path)
        log.info("FEATS  encoded %d new episodes, cache saved -> %s", new, cache_path)
    return cache, acts


class ChunkData(Dataset):
    """(demo tokens, keyframe feature, time, prev action) -> 16 normalised bimanual actions."""

    def __init__(self, execs: list[Ep], pool: dict[str, list[Ep]], feats: dict[str, torch.Tensor],
                 acts: dict[str, np.ndarray], train: bool, seed: int, horizon: int = ACTION_CHUNK):
        self.execs, self.pool, self.feats, self.train, self.horizon = execs, pool, feats, train, horizon
        self.acts = {k: (v / _SCALE).astype(np.float32) for k, v in acts.items()}
        self.items: list[tuple[int, int, int]] = []     # (exec idx, keyframe k, action index)
        for i, ep in enumerate(execs):
            n_act, n_key = len(self.acts[ep.episode_id]), len(feats[ep.episode_id])
            for k in range(n_key):
                a = min(int(round(k * n_act / max(1, n_key - 1))), n_act - 1)
                self.items.append((i, k, a))
        rng = random.Random(seed)       # val: one fixed demo per item (deterministic validation)
        self.fixed = None if train else [rng.choice(self._candidates(execs[i])) for i, _, _ in self.items]

    def _candidates(self, ep: Ep) -> list[Ep]:
        c = [d for d in self.pool[ep.procedure_id] if d.episode_id != ep.episode_id]
        return c or self.pool[ep.procedure_id]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, j: int) -> dict:
        i, k, a = self.items[j]
        ep = self.execs[i]
        demo_ep = random.choice(self._candidates(ep)) if self.train else self.fixed[j]
        demo = self.feats[demo_ep.episode_id]
        idx = np.linspace(0, len(demo) - 1, DEMO_FRAMES).round().astype(int)
        acts = self.acts[ep.episode_id]
        chunk = np.zeros((self.horizon, ACTION_DIM), np.float32)
        pad = np.ones(self.horizon, bool)
        seg = acts[a:a + self.horizon]
        chunk[:len(seg)], pad[:len(seg)] = seg, False
        return {
            "demo_tokens": demo[idx],
            "obs_feat": self.feats[ep.episode_id][k],
            "obs_t": torch.tensor([a / ep.fps], dtype=torch.float32),
            "prev_action": torch.from_numpy(acts[a - 1] if a > 0 else np.zeros(ACTION_DIM, np.float32)),
            "actions": torch.from_numpy(chunk),
            "is_pad": torch.from_numpy(pad),
            "src": torch.tensor(SOURCE_ID[ep.source]),
        }


def build_data(args, rel_dir: Path, encoder: DemoEncoder, data_dir: Path):
    train_m, val_m = load_warehouse_dev_splits(rel_dir, seed=args.split_seed)
    train_e, val_e = read_episodes(rel_dir, train_m), read_episodes(rel_dir, val_m)
    if args.max_episodes:
        rng = random.Random(args.seed)
        train_e = rng.sample(train_e, min(args.max_episodes, len(train_e)))
        val_e = rng.sample(val_e, min(max(1, args.max_episodes // 8), len(val_e)))
    log.info("DATA   train %d eps | val %d eps | garment groups: train %d, val %d",
             len(train_e), len(val_e), len({m["garment_group"] for m in train_m}),
             len({m["garment_group"] for m in val_m}))

    cache_hash = hashlib.sha256((rel_dir / "manifest.json").read_bytes())
    for name, tensor in sorted(encoder.state_dict().items()):
        cache_hash.update(name.encode())
        cache_hash.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    cache_path = data_dir / f"feats_{args.release}_{args.backbone}_{cache_hash.hexdigest()[:20]}.pt"
    feats, acts = load_features(rel_dir, train_e + val_e, encoder, cache_path)

    def pool_of(eps: list[Ep]) -> dict[str, list[Ep]]:
        d: dict[str, list[Ep]] = {}
        for e in eps:
            d.setdefault(e.procedure_id, []).append(e)
        return d

    train_pool, val_pool = pool_of(train_e), pool_of(val_e)
    for proc, v in val_pool.items():                 # demos for val: val first, else the train pool
        if len(v) < 2:
            val_pool[proc] = v + train_pool.get(proc, [])

    def usable(e: Ep) -> bool:
        return e.source in EXEC_SOURCES and float(np.abs(acts[e.episode_id]).sum()) > 0

    train_x, val_x = [e for e in train_e if usable(e)], [e for e in val_e if usable(e)]
    tr = ChunkData(train_x, train_pool, feats, acts, train=True, seed=args.seed)
    va = ChunkData(val_x, val_pool, feats, acts, train=False, seed=args.seed)
    log.info("DATA   train items %d (%d exec eps) | val items %d (%d exec eps) | procedures: %s",
             len(tr), len(train_x), len(va), len(val_x), sorted(train_pool))
    return tr, va


# =============================================================================================
# Train / eval
# =============================================================================================

def to_device(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device) for k, v in batch.items()}


def forward(head: ActionChunkHead, b: dict) -> torch.Tensor:
    return head(b["demo_tokens"], b["obs_feat"], b["obs_t"], b["prev_action"])


@torch.no_grad()
def evaluate(head: ActionChunkHead, loader: DataLoader, device: torch.device) -> dict:
    """Val L1 (normalised units, 1.0 = full action range) + breakdowns + zero-action reference."""
    head.eval()
    tot = {"l1": 0.0, "zero": 0.0, "n": 0.0}
    comp = torch.zeros(3, device=device)       # pos, rot, grip
    comp_n = 0.0
    by_src: dict[int, list[float]] = {}
    for b in loader:
        b = to_device(b, device)
        pred = forward(head, b)
        keep = (~b["is_pad"]).float()
        err = (pred - b["actions"]).abs()                       # (B, H, 14)
        per_step = err.mean(-1)
        tot["l1"] += float((per_step * keep).sum())
        tot["zero"] += float((b["actions"].abs().mean(-1) * keep).sum())
        tot["n"] += float(keep.sum())
        for ci, sl in enumerate((slice(0, 3), slice(3, 6), slice(6, 7))):
            lr = [err[..., sl], err[..., 7:14][..., sl]]
            comp[ci] += float((torch.cat(lr, -1).mean(-1) * keep).sum())
        comp_n += float(keep.sum())
        for s in b["src"].unique().tolist():
            m = (b["src"] == s).float().unsqueeze(1) * keep
            by_src.setdefault(s, [0.0, 0.0])
            by_src[s][0] += float((per_step * m).sum())
            by_src[s][1] += float(m.sum())
    n = max(tot["n"], 1.0)
    inv = {v: k for k, v in SOURCE_ID.items()}
    out = {"val_l1": tot["l1"] / n, "val_zero_l1": tot["zero"] / n,
           "val_pos_l1": float(comp[0]) / max(comp_n, 1), "val_rot_l1": float(comp[1]) / max(comp_n, 1),
           "val_grip_l1": float(comp[2]) / max(comp_n, 1)}
    for s, (e, c) in by_src.items():
        out[f"val_l1_{inv[s]}"] = e / max(c, 1.0)
    return out


def lr_at(step: int, total: int, warmup: int, base: float) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    prog = (step - warmup) / max(1, total - warmup)
    return base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * prog)))


def save_ckpt(path: Path, head, opt, epoch: int, best: float, args, encoder_state: dict, release_sha: str,
              extra: dict | None = None) -> None:
    checkpoint = {
        "model": head.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch, "best_val_l1": best,
        "model_cfg": {"feat_dim": 512, "d_model": args.d_model, "layers": args.layers, "heads": args.heads,
                      "horizon": ACTION_CHUNK, "demo_frames": DEMO_FRAMES, "use_demo": not args.no_demo},
        "encoder_cfg": {"backbone": args.backbone, "pretrained": not args.no_pretrained},
        "encoder_state": encoder_state,
        "release": args.release, "release_manifest_sha256": release_sha, "args": vars(args), **(extra or {}),
    }
    temporary = path.with_suffix(path.suffix + ".part")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def fmt_eta(sec: float) -> str:
    sec = int(max(sec, 0))
    return f"{sec // 3600:d}h{sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60:d}m{sec % 60:02d}s"


def main(argv: list[str] | None = None) -> float:
    args = parse_args(argv)
    run_id = args.run_name or f"m1_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_s{args.seed}"
    run_dir = Path(args.out_dir) / run_id
    if run_dir.exists() and not args.resume:
        raise FileExistsError(f"Run directory already exists: {run_dir}; choose another --run-name")
    setup_logging(run_dir)
    data_dir = Path(args.data_dir)
    set_seed(args.seed)
    device = pick_device(args.device)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
    log.info("RUN    %s | device=%s | torch %s | out=%s", run_id, device, torch.__version__, run_dir)
    if device.type == "cuda":
        log.info("RUN    GPU: %s", torch.cuda.get_device_name(device))
    sink = ResultsSink(not args.no_upload, args.results_prefix, run_id, allow_existing=bool(args.resume))
    if not sink.upload(run_dir / "config.json"):
        raise RuntimeError("Azure results write check failed; verify access before training")

    # 1. stage ----------------------------------------------------------------------------
    rel_dir = data_dir / "releases" / args.release
    rel_dir = _verify_release(rel_dir) if args.skip_download else stage_release(args.release, data_dir,
                                                                                 args.workers)
    release_sha = hashlib.sha256((rel_dir / "manifest.json").read_bytes()).hexdigest()

    # 2. data -----------------------------------------------------------------------------
    ck = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    if ck and (ck.get("release") != args.release or ck["encoder_cfg"] !=
               {"backbone": args.backbone, "pretrained": not args.no_pretrained}):
        raise ValueError("resume checkpoint release or encoder settings do not match this run")
    if ck and ck.get("release_manifest_sha256") != release_sha:
        raise ValueError("resume checkpoint was not created from this exact release manifest")
    if ck:
        for key in ("split_seed", "seed", "max_episodes", "batch_size", "d_model", "layers", "heads", "no_demo"):
            if ck["args"].get(key) != getattr(args, key):
                raise ValueError(f"resume checkpoint setting {key} does not match this run")
    if ck and "encoder_state" not in ck and args.no_pretrained:
        raise ValueError("cannot resume a random encoder checkpoint that did not save encoder weights")
    if ck and ck["epoch"] + 1 >= args.epochs:
        raise ValueError("--epochs must be greater than the completed checkpoint epoch")
    if ck and not (run_dir / "best.pt").is_file():
        previous_best = Path(args.resume).parent / "best.pt"
        if not previous_best.is_file():
            raise FileNotFoundError("resuming requires best.pt beside the resume checkpoint")
        shutil.copyfile(previous_best, run_dir / "best.pt")
    encoder = DemoEncoder(args.backbone, pretrained=not args.no_pretrained and not (ck and "encoder_state" in ck)).to(device)
    if ck and "encoder_state" in ck:
        encoder.load_state_dict(ck["encoder_state"])
    encoder_state = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}
    train_ds, val_ds = build_data(args, rel_dir, encoder, data_dir)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError("empty train or val set; check release / --max-episodes")
    del encoder                                           # features are cached; free GPU memory
    if device.type == "cuda":
        torch.cuda.empty_cache()
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False,
                          num_workers=args.num_workers)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False,
                        num_workers=args.num_workers)

    # 3. model ----------------------------------------------------------------------------
    head = ActionChunkHead(512, d_model=args.d_model, layers=args.layers, heads=args.heads,
                           use_demo=not args.no_demo).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    n_par = sum(p.numel() for p in head.parameters())
    log.info("MODEL  ActionChunkHead %.2fM params | demo conditioning: %s", n_par / 1e6, not args.no_demo)

    start_epoch, best, bad = 0, float("inf"), 0
    if ck:
        head.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start_epoch, best = ck["epoch"] + 1, ck["best_val_l1"]
        log.info("RESUME from %s (epoch %d, best val L1 %.4f)", args.resume, start_epoch, best)

    steps_per_epoch = max(1, len(train_dl))
    total_steps = args.epochs * steps_per_epoch
    step = start_epoch * steps_per_epoch
    base = evaluate(head, val_dl, device)
    log.info("EVAL   before training: val L1 %.4f | predict-zero reference %.4f", base["val_l1"],
             base["val_zero_l1"])

    # 4. train ----------------------------------------------------------------------------
    metrics_path = run_dir / "metrics.jsonl"
    t_start = time.time()
    for epoch in range(start_epoch, args.epochs):
        head.train()
        run_loss, n_b, t_ep = 0.0, 0, time.time()
        for it, b in enumerate(train_dl):
            b = to_device(b, device)
            lr = lr_at(step, total_steps, args.warmup_steps, args.lr)
            for g in opt.param_groups:
                g["lr"] = lr
            loss = chunk_loss(forward(head, b), b["actions"], b["is_pad"])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"loss became {float(loss)} at step {step}; lower --lr")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(head.parameters(), args.grad_clip)
            opt.step()
            run_loss += float(loss.detach())
            n_b += 1
            step += 1
            if (it + 1) % args.log_every == 0 or it + 1 == steps_per_epoch:
                ran = max(step - start_epoch * steps_per_epoch, 1)
                eta = (time.time() - t_start) / ran * (total_steps - step)
                log.info("TRAIN  ep %3d/%d  step %5d/%d  loss %.4f  lr %.2e  |g| %.2f  %.0f it/s  ETA %s",
                         epoch + 1, args.epochs, step, total_steps, loss.item(), lr, float(gn),
                         (it + 1) / (time.time() - t_ep), fmt_eta(eta))

        ev = evaluate(head, val_dl, device)
        improved = ev["val_l1"] < best - 1e-5
        if improved:
            best, bad = ev["val_l1"], 0
        else:
            bad += 1
        rec = {"epoch": epoch + 1, "train_l1": run_loss / max(n_b, 1), "lr": lr, "best_val_l1": best,
               "improved": improved, "epoch_sec": round(time.time() - t_ep, 1), **ev}
        with metrics_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        src_str = " ".join(f"{k[7:]}={v:.4f}" for k, v in ev.items() if k.startswith("val_l1_"))
        log.info("EVAL   ep %3d/%d  train %.4f | val %.4f (pos %.3f rot %.3f grip %.3f) [%s] | best %.4f %s",
                 epoch + 1, args.epochs, rec["train_l1"], ev["val_l1"], ev["val_pos_l1"], ev["val_rot_l1"],
                 ev["val_grip_l1"], src_str, best, "** NEW BEST **" if improved else f"(no gain {bad})")

        save_ckpt(run_dir / "last.pt", head, opt, epoch, best, args, encoder_state, release_sha)
        if improved:
            save_ckpt(run_dir / "best.pt", head, opt, epoch, best, args, encoder_state, release_sha,
                      {"val_metrics": ev})
            log.info("SAVE   best.pt (epoch %d, val L1 %.4f)", epoch + 1, best)
        epoch_files = [run_dir / "last.pt", metrics_path, run_dir / "train.log"]
        if improved:
            epoch_files.append(run_dir / "best.pt")
        if not sink.upload(*epoch_files):
            log.warning("AZURE  epoch %d upload incomplete; will retry when the run finishes", epoch + 1)
        if args.patience and bad >= args.patience:
            log.info("STOP   early stopping: no val improvement for %d epochs", bad)
            break

    log.info("DONE   best val L1 %.4f (zero-action reference %.4f) in %s", best, base["val_zero_l1"],
             fmt_eta(time.time() - t_start))
    uploaded = sink.upload(run_dir / "best.pt", run_dir / "last.pt", metrics_path, run_dir / "train.log",
                           run_dir / "config.json")
    if not uploaded:
        raise RuntimeError(f"One or more Azure uploads failed; local outputs remain in {run_dir}")
    if sink.enabled:
        log.info("AZURE  uploaded run artefacts -> results-private/%s/%s/", args.results_prefix, run_id)
    return best


if __name__ == "__main__":
    main()
