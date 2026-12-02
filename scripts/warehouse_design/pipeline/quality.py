"""Reason-coded validation. Every failed check becomes a quarantine reason.

Policy follows docs/WAREHOUSE_DESIGN_STRATEGY.md (staging & QC): finite values,
``len(states) == len(actions) + 1``, and per-arm action bounds of +/-0.05 m and
+/-0.15 rad per step. Nothing is clipped: oversized steps are first split into equal
sub-steps (``transform.subdivide``, team decision 2026-11-30); a step that is still out
of bounds, or any raw step over 0.25 m (a tracker glitch), quarantines the episode.
Source-specific rules are ported from zupa/pipeline (commit 0129f1f).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from interfaces.constants import DEMO_FRAMES, MAX_D_POS, MAX_D_ROT
from warehouse_design.pipeline.common import ACTION_DIM, EE_SPACES, JOINT_SPACE, STATE_DIM, Episode

GATE_MIN = 0.90            # a source passes its gate when >= 90% of its episodes are accepted
EPS = 1e-6
STILL_STD = 1e-4           # AgileX: joint std below this on every joint means the robot never moved
BAD_ROW_SHARE = 0.05       # raw rows that cannot be parsed are dropped; more than 5% quarantines


@dataclass
class Check:
    name: str
    passed: bool
    reason: str = ""                 # human-readable, set when the check fails
    observed: float | None = None
    limit: float | None = None


def _ok(name: str, observed: float | None = None, limit: float | None = None) -> Check:
    return Check(name, True, "", observed, limit)


def _fail(name: str, reason: str, observed: float | None = None, limit: float | None = None) -> Check:
    return Check(name, False, reason, observed, limit)


def _arm_slices():
    # (label, d_pos slice, d_rot slice, gripper index) in the 14-D action
    return (("left", slice(0, 3), slice(3, 6), 6), ("right", slice(7, 10), slice(10, 13), 13))


def check_episode(source: str, ep: Episode, keyframes: int, expect_rgb: bool) -> list[Check]:
    """All checks for one episode; the episode is accepted only if every check passes."""
    s, a = ep.states, ep.actions
    if s.ndim != 2 or a.ndim != 2 or s.shape[1] != STATE_DIM or a.shape[1] != ACTION_DIM:
        return [_fail("shape", f"bad shapes: states {s.shape}, actions {a.shape} "
                               f"(want [N+1, {STATE_DIM}], [N, {ACTION_DIM}])")]
    checks: list[Check] = []

    if len(s) != len(a) + 1:
        checks.append(_fail("state_action_length",
                            f"len(states)={len(s)} != len(actions)+1={len(a) + 1}", len(s), len(a) + 1))
    else:
        checks.append(_ok("state_action_length"))

    if len(a) < DEMO_FRAMES:
        checks.append(_fail("min_length", f"too short: {len(a)} actions < {DEMO_FRAMES}",
                            len(a), DEMO_FRAMES))
    else:
        checks.append(_ok("min_length", len(a), DEMO_FRAMES))

    finite = bool(np.isfinite(s).all() and np.isfinite(a).all())
    checks.append(_ok("finite") if finite else _fail("finite", "non-finite values in states or actions"))
    if not finite or len(a) == 0:
        return checks + _source_checks(source, ep, keyframes, expect_rgb)

    from warehouse_design.pipeline.transform import GLITCH_M
    glitch = float(ep.meta.get("max_raw_step_m", 0.0)) > GLITCH_M   # steps were left unsplit
    if ep.action_space in EE_SPACES:
        for arm, pos, rot, grip in _arm_slices():
            if glitch:                       # the glitch check below gives the one real reason
                break
            dpos = float(np.abs(a[:, pos]).max())
            n_pos = int((np.abs(a[:, pos]) > MAX_D_POS + EPS).any(axis=1).sum())
            checks.append(_ok(f"{arm}_pos_bound", dpos, MAX_D_POS) if n_pos == 0 else _fail(
                f"{arm}_pos_bound",
                f"{arm} arm step exceeds +/-{MAX_D_POS} m in {n_pos}/{len(a)} steps (max {dpos:.3f} m)",
                dpos, MAX_D_POS))
            drot = float(np.abs(a[:, rot]).max())
            n_rot = int((np.abs(a[:, rot]) > MAX_D_ROT + EPS).any(axis=1).sum())
            checks.append(_ok(f"{arm}_rot_bound", drot, MAX_D_ROT) if n_rot == 0 else _fail(
                f"{arm}_rot_bound",
                f"{arm} arm rotation exceeds +/-{MAX_D_ROT} rad in {n_rot}/{len(a)} steps (max {drot:.3f} rad)",
                drot, MAX_D_ROT))
            g = a[:, grip]
            if g.min() < -EPS or g.max() > 1 + EPS:
                checks.append(_fail(f"{arm}_gripper_range",
                                    f"{arm} gripper outside [0, 1]: [{g.min():.3f}, {g.max():.3f}]"))
            else:
                checks.append(_ok(f"{arm}_gripper_range"))
        closes = bool((a[:, 6] > 0.5).any() or (a[:, 13] > 0.5).any())
        checks.append(_ok("grasp") if closes else _fail("grasp", "no grasp: neither gripper ever closes"))
    elif ep.action_space == JOINT_SPACE:
        std = float(a.std(axis=0).max())
        checks.append(_ok("moves", std, STILL_STD) if std >= STILL_STD else _fail(
            "moves", f"robot never moves (max joint std {std:.2e})", std, STILL_STD))
    else:
        checks.append(_fail("action_space", f"unknown action space {ep.action_space!r}"))

    return checks + _source_checks(source, ep, keyframes, expect_rgb)


def _source_checks(source: str, ep: Episode, keyframes: int, expect_rgb: bool) -> list[Check]:
    checks: list[Check] = []
    if expect_rgb:
        n = 0 if ep.rgb is None else len(ep.rgb)
        checks.append(_ok("rgb_keyframes", n, keyframes) if n == keyframes else _fail(
            "rgb_keyframes", f"missing camera frames: {n}/{keyframes} RGB keyframes", n, keyframes))
    for cam in ep.meta.get("required_cams", ()):
        n = len(ep.extras.get(f"rgb_{cam}", ()))
        checks.append(_ok(f"{cam}_frames") if n == keyframes else _fail(
            f"{cam}_frames", f"missing {cam} frames: {n}/{keyframes}", n, keyframes))
    if "completed" in ep.meta:
        checks.append(_ok("expert_completed") if ep.meta["completed"] else _fail(
            "expert_completed", f"expert did not finish within {ep.meta.get('max_steps')} steps"))
    if "bad_row_share" in ep.meta:
        share = float(ep.meta["bad_row_share"])
        checks.append(_ok("unparseable_rows", share, BAD_ROW_SHARE) if share <= BAD_ROW_SHARE else _fail(
            "unparseable_rows",
            f"{ep.meta.get('rows_unparseable')}/{ep.meta.get('rows_total')} raw rows unparseable ({share:.0%})",
            share, BAD_ROW_SHARE))
    if "max_raw_step_m" in ep.meta:
        from warehouse_design.pipeline.transform import GLITCH_M
        m = float(ep.meta["max_raw_step_m"])
        checks.append(_ok("glitch", m, GLITCH_M) if m <= GLITCH_M else _fail(
            "glitch", f"tracker glitch: one raw step moves {m:.3f} m (> {GLITCH_M} m)", m, GLITCH_M))
        n_raw = int(ep.meta.get("n_raw_actions", 0))
        n_split = int(ep.meta.get("n_split_steps", 0))
        checks.append(_ok("split_steps", n_split / max(n_raw, 1), None))   # informational
    if source == "vrfolding":
        cloth = ep.extras.get("demo_cloth")
        ok = cloth is not None and len(cloth) == keyframes and np.isfinite(cloth.astype(np.float32)).all()
        checks.append(_ok("cloth_mesh") if ok else _fail("cloth_mesh", "missing or non-finite cloth mesh"))
    return checks


def gate(accepted: int, total: int) -> dict:
    rate = accepted / total if total else 0.0
    return {"accepted": accepted, "total": total, "rate": rate, "pass": total > 0 and rate >= GATE_MIN}
