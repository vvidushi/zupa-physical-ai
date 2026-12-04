"""Visualize one raw sample frame from VR-Folding and Flat'n'Fold.

Generates docs/figures/raw_sample_vrfolding.png and raw_sample_flatnfold.png,
each showing the raw data geometry + an annotation table. Uses the built-in
self-test samples (synthetic but schema-faithful).

    PYTHONPATH=. python scripts/plot_raw_samples.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "docs" / "figures"


# ── VR-Folding ────────────────────────────────────────────────────────────────

def plot_vrfolding_raw() -> Path:
    """One raw VR-Folding frame: EE trajectory in 3D + annotation table."""
    sample_path = REPO_ROOT / "data" / "raw" / "vrfolding" / "_sample.jsonl"
    with open(sample_path) as f:
        rec = json.loads(f.readline())  # first trajectory (shirt)

    frames = rec["frames"]
    xs = [f["pos"][0] for f in frames]
    ys = [f["pos"][1] for f in frames]
    zs = [f["pos"][2] for f in frames]

    fig = plt.figure(figsize=(12, 5))
    fig.suptitle("VR-Folding: Raw Sample Frame (shirt / fold)", fontsize=13, fontweight="bold")

    # Left: 3D plot of raw hand positions
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.plot(xs, ys, zs, "k--", alpha=0.4, linewidth=1)
    for i, f in enumerate(frames):
        grip = f.get("gripper", 0)
        if isinstance(grip, bool):
            grip = 1.0 if grip else 0.0
        c = "tab:red" if grip > 0.5 else "tab:blue"
        m = "s" if grip > 0.5 else "o"
        ax.scatter(f["pos"][0], f["pos"][1], f["pos"][2],
                   c=c, marker=m, s=80, zorder=5)
        ax.text(f["pos"][0], f["pos"][1], f["pos"][2] + 0.005,
                f"f{i}", fontsize=7, ha="center")

    # Legend via dummy artists (one entry per state)
    ax.scatter([], [], c="tab:blue", marker="o", s=60, label="gripper open")
    ax.scatter([], [], c="tab:red", marker="s", s=60, label="gripper closed")
    ax.legend(fontsize=7, loc="upper left")

    ax.set_xlabel("X (m)", fontsize=9)
    ax.set_ylabel("Y (m)", fontsize=9)
    ax.set_zlabel("Z (m)", fontsize=9)
    ax.set_title("Raw hand positions", fontsize=10)

    # Right: annotation table
    ax_t = fig.add_subplot(1, 2, 2)
    ax_t.axis("off")
    ax_t.set_title("Raw annotation fields", fontsize=10)

    col_labels = ["frame", "pos (x, y, z)", "rot / quat", "gripper"]
    table_data = []
    for i, f in enumerate(frames):
        pos_str = f"[{f['pos'][0]:+.2f}, {f['pos'][1]:+.2f}, {f['pos'][2]:+.2f}]"
        rot = f.get("rot") or f.get("quat")
        rot_str = str([round(v, 3) for v in rot]) if rot else "—"
        grip = f.get("gripper", 0)
        grip_str = str(grip)
        table_data.append([f"f{i}", pos_str, rot_str, grip_str])

    tbl = ax_t.table(cellText=table_data, colLabels=col_labels,
                      loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1.0, 1.5)
    for (row, col), cell in tbl.get_celld().items():
        if row == 0:
            cell.set_facecolor("#4472C4")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#D9E2F3" if row % 2 == 0 else "white")

    # Add metadata text
    meta_text = (
        f"source: VR-Folding (GarmentTracking, CVPR 2023)\n"
        f"garment: {rec.get('category', '?')}    procedure: {rec.get('procedure', '?')}\n"
        f"frames: {len(frames)}    format: per-frame pos/rot/gripper\n"
        f"real schema: 25-joint hand skeleton + grip_vertex_id (zarr)"
    )
    ax_t.text(0.5, -0.05, meta_text, transform=ax_t.transAxes,
              fontsize=7.5, ha="center", va="top", family="monospace",
              bbox=dict(boxstyle="round,pad=0.4", facecolor="#f0f0f0", edgecolor="#cccccc"))

    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "raw_sample_vrfolding.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved: {out.relative_to(REPO_ROOT)}")
    return out


# ── Flat'n'Fold ───────────────────────────────────────────────────────────────

def plot_flatnfold_raw() -> Path:
    """One raw Flat'n'Fold record: grasp points on a garment outline + annotation table."""
    sample_path = REPO_ROOT / "data" / "raw" / "flatnfold" / "_sample.jsonl"
    with open(sample_path) as f:
        rec = json.loads(f.readline())  # first record (tshirt_01)

    grasps = rec.get("grasps", [])

    fig = plt.figure(figsize=(12, 5))
    fig.suptitle("Flat'n'Fold: Raw Sample Record (tshirt_01)", fontsize=13, fontweight="bold")

    # Left: 2D plot of grasp points on a schematic garment
    ax = fig.add_subplot(1, 2, 1)

    # Draw a simple T-shirt outline
    tshirt_x = [-0.35, -0.35, -0.15, -0.15, 0.15, 0.15, 0.35, 0.35,
                0.2, 0.2, -0.2, -0.2, -0.35]
    tshirt_y = [0.15, 0.35, 0.35, 0.45, 0.45, 0.35, 0.35, 0.15,
                0.15, -0.4, -0.4, 0.15, 0.15]
    ax.fill(tshirt_x, tshirt_y, color="#e8e8e8", edgecolor="#999999", linewidth=1.5)
    ax.text(0, 0.0, "garment\noutline", ha="center", va="center",
            fontsize=8, color="#bbbbbb", style="italic")

    # Plot grasp points
    colors = plt.cm.Set1(np.linspace(0, 0.5, len(grasps)))
    point_data = []
    for i, g in enumerate(grasps):
        name = g.get("name", f"point_{i}")
        xyz = g.get("xyz") or g.get("position")
        if xyz is None:
            continue
        ax.scatter(xyz[0], xyz[1], c=[colors[i]], s=120, zorder=5,
                   edgecolors="black", linewidths=1.2)
        ax.annotate(name, (xyz[0], xyz[1]), textcoords="offset points",
                    xytext=(8, 8), fontsize=8, fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color="black", lw=0.8))
        point_data.append((name, xyz))

    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(-0.55, 0.55)
    ax.set_xlabel("X (m)", fontsize=9)
    ax.set_ylabel("Y (m)", fontsize=9)
    ax.set_title("Raw grasp-point annotations", fontsize=10)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)

    # Right: annotation table
    ax_t = fig.add_subplot(1, 2, 2)
    ax_t.axis("off")
    ax_t.set_title("Raw annotation fields", fontsize=10)

    col_labels = ["field", "value"]
    table_data = [
        ["garment", rec.get("garment", "?")],
        ["category", rec.get("category", "?")],
    ]
    for name, xyz in point_data:
        xyz_str = f"[{xyz[0]:+.1f}, {xyz[1]:+.1f}, {xyz[2]:+.1f}]"
        table_data.append([f"grasp: {name}", xyz_str])

    tbl = ax_t.table(cellText=table_data, colLabels=col_labels,
                      loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.0, 1.8)
    for (row, col), cell in tbl.get_celld().items():
        if row == 0:
            cell.set_facecolor("#4472C4")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#D9E2F3" if row % 2 == 0 else "white")

    # Metadata
    meta_text = (
        f"source: Flat'n'Fold (Zhuang et al., arXiv:2409.18297)\n"
        f"format: per-garment grasp-point annotations (name + xyz)\n"
        f"real schema: multi-view RGB-D + point clouds + grasp annotations\n"
        f"use in ZUPA: perception pretraining (cloth masks + landmarks)"
    )
    ax_t.text(0.5, -0.05, meta_text, transform=ax_t.transAxes,
              fontsize=7.5, ha="center", va="top", family="monospace",
              bbox=dict(boxstyle="round,pad=0.4", facecolor="#f0f0f0", edgecolor="#cccccc"))

    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    out = OUT_DIR / "raw_sample_flatnfold.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved: {out.relative_to(REPO_ROOT)}")
    return out


if __name__ == "__main__":
    plot_vrfolding_raw()
    plot_flatnfold_raw()
