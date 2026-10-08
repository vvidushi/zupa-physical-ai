"""Render the 2.5 Gantt and PERT charts as PNGs for the Workbook docx.

Run: python document/assets/_make_schedule_charts.py
Outputs: document/assets/zupa_gantt.png, document/assets/zupa_pert.png
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent

STATUS_COLOR = {
    "done": "#2e7d32",
    "active": "#ef8c00",
    "todo": "#9e9e9e",
}

# (id, label, start, end, status, critical)
TASKS = [
    ("T1", "T1 Repo/env/CI (E,all)", "2026-10-04", "2026-10-11", "done", False),
    ("T3", "T3 Data contract (all)", "2026-10-04", "2026-10-18", "active", True),
    ("T5", "T5 SoftGym env (B)", "2026-10-06", "2026-10-24", "active", False),
    ("T6", "T6 Eval harness·Gate1 (B)", "2026-10-18", "2026-10-25", "todo", True),
    ("T7", "T7 Perception (A)", "2026-10-11", "2026-11-12", "active", False),
    ("T9", "T9 Episodes (B,D)", "2026-10-25", "2026-11-15", "todo", True),
    ("T10", "T10 DITTO·Gate3 (C)", "2026-10-18", "2026-11-14", "active", False),
    ("T11", "T11 Demo encoder (D)", "2026-11-01", "2026-11-15", "todo", False),
    ("T12", "T12 Model 1 ACT (D)", "2026-11-01", "2026-12-05", "todo", True),
    ("T13", "T13 Model 2 (D)", "2026-11-15", "2026-12-05", "todo", False),
    ("T14", "T14 BiFold+DSL (E)", "2026-10-11", "2026-11-29", "active", False),
    ("T15", "T15 Model 3 VLM (E)", "2026-11-01", "2026-12-05", "active", False),
    ("T16", "T16 Model 4 WM (C)", "2026-11-15", "2026-12-05", "todo", False),
    ("T17", "T17 L0 fold+report (all)", "2026-12-01", "2026-12-12", "todo", True),
]


def _d(s: str):
    return date.fromisoformat(s)


def gantt():
    fig, ax = plt.subplots(figsize=(11, 6.5))
    labels = []
    for i, (tid, label, s, e, status, crit) in enumerate(reversed(TASKS)):
        y = i
        start, end = _d(s), _d(e)
        ax.barh(y, (end - start).days, left=start, height=0.55,
                color=STATUS_COLOR[status],
                edgecolor="#b00020" if crit else "none",
                linewidth=2.2 if crit else 0)
        labels.append(label)
    ax.set_yticks(range(len(TASKS)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.set_xlim(_d("2026-10-01"), _d("2026-12-14"))
    ax.set_title("ZUPA 298A Gantt — tasks, timeline, owner, status", fontsize=12, weight="bold")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    legend = [mpatches.Patch(color=STATUS_COLOR["done"], label="Done"),
              mpatches.Patch(color=STATUS_COLOR["active"], label="In progress"),
              mpatches.Patch(color=STATUS_COLOR["todo"], label="Not started"),
              mpatches.Patch(facecolor="white", edgecolor="#b00020", linewidth=2.2,
                             label="Critical path")]
    ax.legend(handles=legend, loc="lower right", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(OUT / "zupa_gantt.png", dpi=150)
    plt.close(fig)


# PERT: node -> (layer_x, y), edges, critical set
NODES = {
    "T3 Data\ncontract": (0, 2.5),
    "T4 Success\nfn": (1, 4.2),
    "T5 SoftGym\nenv": (1, 3.1),
    "T7 Perception": (1, 2.0),
    "T11 Demo\nencoder": (1, 0.9),
    "T14 BiFold+\nDSL (E)": (1, -0.3),
    "T6 Eval\nharness G1": (2, 4.2),
    "T9 Episodes": (2, 2.6),
    "T10 DITTO\nG3": (2, 1.2),
    "T15 Model 3\n(E)": (2, -0.3),
    "T12 Model 1\nACT": (3, 3.0),
    "T16 Model 4": (3, 1.2),
    "T13 Model 2": (4, 3.6),
    "T17 Close-out": (4, 1.8),
}
EDGES = [
    ("T3 Data\ncontract", "T4 Success\nfn"), ("T3 Data\ncontract", "T5 SoftGym\nenv"),
    ("T3 Data\ncontract", "T7 Perception"), ("T3 Data\ncontract", "T11 Demo\nencoder"),
    ("T3 Data\ncontract", "T14 BiFold+\nDSL (E)"),
    ("T4 Success\nfn", "T6 Eval\nharness G1"), ("T5 SoftGym\nenv", "T6 Eval\nharness G1"),
    ("T5 SoftGym\nenv", "T9 Episodes"), ("T7 Perception", "T9 Episodes"),
    ("T7 Perception", "T10 DITTO\nG3"), ("T9 Episodes", "T12 Model 1\nACT"),
    ("T11 Demo\nencoder", "T12 Model 1\nACT"), ("T6 Eval\nharness G1", "T12 Model 1\nACT"),
    ("T12 Model 1\nACT", "T13 Model 2"), ("T14 BiFold+\nDSL (E)", "T15 Model 3\n(E)"),
    ("T7 Perception", "T15 Model 3\n(E)"), ("T9 Episodes", "T16 Model 4"),
    ("T12 Model 1\nACT", "T17 Close-out"), ("T15 Model 3\n(E)", "T17 Close-out"),
    ("T16 Model 4", "T17 Close-out"),
]
CRIT = {"T3 Data\ncontract", "T4 Success\nfn", "T6 Eval\nharness G1", "T9 Episodes",
        "T12 Model 1\nACT", "T17 Close-out"}
CRIT_EDGES = {("T3 Data\ncontract", "T4 Success\nfn"), ("T4 Success\nfn", "T6 Eval\nharness G1"),
              ("T6 Eval\nharness G1", "T12 Model 1\nACT"), ("T9 Episodes", "T12 Model 1\nACT"),
              ("T12 Model 1\nACT", "T17 Close-out")}


def pert():
    fig, ax = plt.subplots(figsize=(12, 6.5))
    for a, b in EDGES:
        xa, ya = NODES[a]; xb, yb = NODES[b]
        crit = (a, b) in CRIT_EDGES
        ax.annotate("", xy=(xb - 0.04, yb), xytext=(xa + 0.04, ya),
                    arrowprops=dict(arrowstyle="-|>",
                                    color="#b00020" if crit else "#9aa0a6",
                                    lw=2.2 if crit else 1.0,
                                    connectionstyle="arc3,rad=0.03"))
    for name, (x, y) in NODES.items():
        crit = name in CRIT
        ax.add_patch(mpatches.FancyBboxPatch(
            (x - 0.33, y - 0.33), 0.66, 0.66, boxstyle="round,pad=0.02",
            facecolor="#ffe7e7" if crit else "#eef1f5",
            edgecolor="#b00020" if crit else "#5f6368", linewidth=2.0 if crit else 1.0))
        ax.text(x, y, name, ha="center", va="center", fontsize=8,
                weight="bold" if crit else "normal")
    ax.set_xlim(-0.6, 4.6); ax.set_ylim(-1.1, 5.0)
    ax.axis("off")
    ax.set_title("ZUPA PERT — tasks, dependencies, and critical path (red)",
                 fontsize=12, weight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "zupa_pert.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    gantt()
    pert()
    print("wrote", OUT / "zupa_gantt.png", "and", OUT / "zupa_pert.png")
