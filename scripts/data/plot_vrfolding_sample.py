"""Show one transformed VR-Folding sample: array shapes + 3D trajectory plot.

Run after `scripts/ingest_vrfolding.py --self-test` (or a real ingest):
    PYTHONPATH=. python scripts/plot_vrfolding_sample.py

Produces docs/figures/vrfolding_sample_trajectory.png and prints shapes to stdout.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMOS = REPO_ROOT / "data" / "processed" / "demos" / "vrfolding_demos.jsonl"
OUT_DIR = REPO_ROOT / "docs" / "figures"


def load_first_record() -> dict:
    with open(DEMOS) as f:
        return json.loads(f.readline())


def print_shapes(rec: dict) -> None:
    actions = np.array([a["d_pos"] + a["d_rot"] + [a["gripper"]] for a in rec["actions"]])
    demo = np.array([[*f["pos"], *f["rot"], f["gripper"]] for f in rec["demo_frames"]])

    print(f"=== Transformed VR-Folding sample: {rec['garment']} ({rec['procedure']}) ===")
    print(f"  source         : {rec['source']}")
    print(f"  n_raw_frames   : {rec['n_raw_frames']}")
    print(f"  actions         : {actions.shape}    (N-1 steps x [d_pos(3) d_rot(3) gripper(1)])")
    print(f"  demo_frames     : {demo.shape}    (subsampled x [pos(3) rot(3) gripper(1)])")
    print()
    print("  actions array (first 4 rows):")
    header = "  {:>8s} {:>8s} {:>8s} {:>8s} {:>8s} {:>8s} {:>7s}".format(
        "d_x", "d_y", "d_z", "d_rx", "d_ry", "d_rz", "grip")
    print(header)
    for row in actions[:4]:
        print("  " + " ".join(f"{v:8.4f}" for v in row))
    print()
    print("  demo_frames array:")
    header = "  {:>8s} {:>8s} {:>8s} {:>8s} {:>8s} {:>8s} {:>7s}".format(
        "x", "y", "z", "rx", "ry", "rz", "grip")
    print(header)
    for row in demo:
        print("  " + " ".join(f"{v:8.4f}" for v in row))


def plot_trajectory(rec: dict) -> Path:
    frames = rec["demo_frames"]
    xs = [f["pos"][0] for f in frames]
    ys = [f["pos"][1] for f in frames]
    zs = [f["pos"][2] for f in frames]
    grips = [f["gripper"] for f in frames]

    fig = plt.figure(figsize=(10, 4))

    # --- 3D trajectory ---
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    colors = ["tab:red" if g > 0.5 else "tab:blue" for g in grips]
    ax3d.plot(xs, ys, zs, "k-", alpha=0.3, linewidth=1)
    for i, (x, y, z, c) in enumerate(zip(xs, ys, zs, colors)):
        marker = "s" if grips[i] > 0.5 else "o"
        ax3d.scatter(x, y, z, c=c, marker=marker, s=60, zorder=5)
    ax3d.scatter(xs[0], ys[0], zs[0], c="green", marker="^", s=100, zorder=6, label="start")
    ax3d.scatter(xs[-1], ys[-1], zs[-1], c="black", marker="v", s=100, zorder=6, label="end")
    ax3d.set_xlabel("X (m)")
    ax3d.set_ylabel("Y (m)")
    ax3d.set_zlabel("Z (m)")
    ax3d.set_title(f"EE trajectory: {rec['garment']} / {rec['procedure']}")
    ax3d.legend(fontsize=8, loc="upper left")

    # --- delta actions bar chart ---
    ax2d = fig.add_subplot(1, 2, 2)
    actions = rec["actions"]
    steps = np.arange(len(actions))
    dx = [a["d_pos"][0] for a in actions]
    dy = [a["d_pos"][1] for a in actions]
    dz = [a["d_pos"][2] for a in actions]
    w = 0.25
    ax2d.bar(steps - w, dx, w, label="d_x", color="tab:red", alpha=0.7)
    ax2d.bar(steps, dy, w, label="d_y", color="tab:green", alpha=0.7)
    ax2d.bar(steps + w, dz, w, label="d_z", color="tab:blue", alpha=0.7)
    ax2d.set_xlabel("Action step")
    ax2d.set_ylabel("Delta (m)")
    ax2d.set_title("Per-step delta positions")
    ax2d.set_xticks(steps)
    ax2d.legend(fontsize=8)
    ax2d.axhline(0, color="k", linewidth=0.5)

    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "vrfolding_sample_trajectory.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"\nSaved: {out.relative_to(REPO_ROOT)}")
    return out


if __name__ == "__main__":
    rec = load_first_record()
    print_shapes(rec)
    plot_trajectory(rec)
