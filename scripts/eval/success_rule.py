"""298-77: set and test the success rule against 30 hand-labelled episodes.

Gate 1 only shows the rule separates a perfect fold from random flailing. Here
the rule is tested where it matters, near the boundary:

  make   run a pool of episodes whose outcomes range from a clean fold to none
         at all (clean, sloppy place points, unfinished folds, perturbations,
         random), pick 30 of them spread across clear passes, clear fails and
         borderline cases, and write a blind labelling page (no metrics shown)
  check  read the human labels, measure agreement with success() at the
         current thresholds, sweep (tau, eps) and report where agreement holds

Round 1 (65% agreement) showed the absolute rule fails correct folds that sit
elsewhere on the table. Round 2 tests the pose-aligned rule
(metrics.success_aligned) on fresh scenes, with thresholds fixed from round 1
BEFORE labelling (V2_TAU, V2_EPS), and episodes picked by variant rather than
by score, so the selection doesn't lean on the rule under test. Expert targets
whose fold area is off by more than TARGET_TOL from the procedure's nominal
fold are left out: a malformed target can't test the rule.

Round 2 reached 68%, every miss a fold the rule failed and the labeller
passed, some of them unfinished. Round 3 (298-110) repeats round 2's selection
on the two-hand simulator and fresh scenes (R3_SEEDS), with a written guideline
on the page, and checks the rule the harness actually scores with
(metrics.success, which judges shape alone when the target hides every
landmark), reporting the aligned rule alongside.

Round 3 labelling is deferred to 298B. A first pass did not follow the
guideline (unfolded results marked success), so no round-3 labels are
committed; the manifest is, so the same 30 episodes can be labelled later.
Fix first: the two-hand long-sleeve expert fold leaves a crumpled target.

Targets are built as in Gate 1: the expert's fold of the same scene. The
episode manifest and the labels live in data/labels/ and are committed, so the
agreement number can be re-checked without re-labelling.
"""
from __future__ import annotations

import base64
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from envs import make_env
from envs.scripted import (
    FOLD_SCRIPTS,
    PickPlacePolicy,
    RandomPolicy,
    record_demo,
    template_from_demo,
)
from interfaces.constants import SUCCESS_IOU_TAU, SUCCESS_LANDMARK_EPS
from interfaces.loaders import REPO_ROOT, dev_procedures
from interfaces.schema import Demo, Obs, Perturbation

from eval.harness import run_trial
from eval.metrics import align_mask, aligned_landmark_error

LABELS_DIR = REPO_ROOT / "data" / "labels"
MANIFEST_PATH = LABELS_DIR / "success_episodes.json"
LABELS_PATH = LABELS_DIR / "success_labels.json"
MANIFEST_R2_PATH = LABELS_DIR / "success_episodes_r2.json"
LABELS_R2_PATH = LABELS_DIR / "success_labels_r2.json"
MANIFEST_R3_PATH = LABELS_DIR / "success_episodes_r3.json"
LABELS_R3_PATH = LABELS_DIR / "success_labels_r3.json"
V2_TAU, V2_EPS = 0.82, 0.05       # fixed from round 1 (90% region: tau 0.80-0.85, eps 4-8 cm) before round 2
TARGET_TOL = 0.15
R2_SEEDS = (10, 11)
R3_SEEDS = (12, 13)
R2_QUOTA = {"clean": 5, "sloppy": 9, "partial": 6, "perturbed": 8, "random": 2}
RULES = {"absolute": ("final_iou", "landmark_err_m"), "aligned": ("aligned_iou", "aligned_err_m")}
N_EPISODES = 30
AGREEMENT_MIN = 0.90
SLOPPY_OFFSETS = (0.01, 0.02, 0.03, 0.045, 0.06, 0.09)   # metres off the place point
PERTURB_AT_STEP = 10
TAUS = tuple(round(t, 2) for t in np.arange(0.50, 0.96, 0.05))
EPSS = (0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06, 0.08)


class SloppyPolicy(PickPlacePolicy):
    """The scripted fold, but each release lands `offset` metres off target, or stops early."""
    name = "sloppy"

    def __init__(self, offset: float = 0.0, keep: int | None = None, seed: int = 0):
        super().__init__()
        self.offset, self.keep, self.seed = offset, keep, seed

    def reset(self, demo: Demo) -> None:
        super().reset(demo)
        if self.keep is not None:
            self._steps = self._steps[:self.keep]
        self._rng = np.random.default_rng(self.seed)

    def _waypoints(self, src: np.ndarray, dst: np.ndarray) -> list:
        a = self._rng.uniform(0, 2 * np.pi)   # each hand misses in its own direction
        return super()._waypoints(src, dst + self.offset * np.array([np.cos(a), np.sin(a), 0.0]))


@dataclass
class EpisodeSpec:
    procedure: str
    level: str
    seed: int
    variant: str                 # clean | sloppy | partial | perturbed | random
    offset: float = 0.0          # sloppy
    keep: int | None = None      # partial: folds done out of the script
    perturbation: str | None = None

    def policy(self):
        if self.variant == "random":
            return RandomPolicy(seed=self.seed)
        return SloppyPolicy(offset=self.offset, keep=self.keep, seed=self.seed)


def candidate_specs(procedures: list[str] | None = None, levels=("L0", "L1", "L2"),
                    seeds=(0, 1)) -> list[EpisodeSpec]:
    specs = []
    for pid in procedures or dev_procedures():
        n_folds = len(FOLD_SCRIPTS[pid])
        for i, seed in enumerate(seeds):
            level = levels[(i + len(specs)) % len(levels)]
            base = {"procedure": pid, "level": level, "seed": seed}
            specs.append(EpisodeSpec(**base, variant="clean"))
            specs += [EpisodeSpec(**base, variant="sloppy", offset=o) for o in SLOPPY_OFFSETS]
            specs += [EpisodeSpec(**base, variant="partial", keep=k) for k in range(n_folds)]
            specs += [EpisodeSpec(**base, variant="perturbed", perturbation=p)
                      for p in ("grasp_slip", "cloth_displacement", "partial_fold_reversal",
                                "fabric_bunching")]
            specs.append(EpisodeSpec(**base, variant="random"))
    return specs


def run_spec(env, spec: EpisodeSpec) -> dict:
    """One episode: metrics plus the start, final and target top-view images."""
    target_demo = record_demo(env, spec.procedure, spec.level, spec.seed)
    target = template_from_demo(target_demo)
    pert = Perturbation(kind=spec.perturbation, at_step=PERTURB_AT_STEP) if spec.perturbation else None
    rec = run_trial(spec.policy(), env, target_demo, spec.procedure, spec.level, spec.seed, target,
                    perturbation=pert)
    final = env.observe()        # the state run_trial scored
    a_iou, M = align_mask(final.garment_mask, target.mask)
    a_err = aligned_landmark_error(final, target, M)
    start = target_demo.frames[0].garment_mask.sum()
    return {
        "spec": asdict(spec), "final_iou": round(rec.final_iou, 4),
        "landmark_err_m": round(rec.landmark_error, 4) if math.isfinite(rec.landmark_error) else None,
        "rule_success": bool(rec.success),
        "aligned_iou": round(a_iou, 4), "aligned_err_m": round(a_err, 4) if math.isfinite(a_err) else None,
        "target_area_ratio": round(float(target.mask.sum() / start), 4) if start else None,
        "target_all_hidden": not any(target.visible.values()),
        "images": {"start": _top(rec.steps[0].obs if rec.steps else final),
                   "final": _top(final), "target": _top(target_demo.frames[-1])},
    }


def _top(obs: Obs) -> np.ndarray:
    return obs.rgb["cam_top"]


def zone(ep: dict) -> str:
    iou, err = ep["final_iou"], ep["landmark_err_m"]
    if iou >= 0.85 and err is not None and err <= 0.015:
        return "clear_pass"
    if iou < 0.6 or err is None or err > 0.08:
        return "clear_fail"
    return "boundary"


def select(pool: list[dict], n: int = N_EPISODES, seed: int = 0) -> list[dict]:
    """About a quarter clear passes, a quarter clear fails, the rest near the boundary,
    spread across procedures, then shuffled so the labeller can't infer anything from order."""
    rng = np.random.default_rng(seed)
    quota = {"clear_pass": n // 4, "clear_fail": n // 4}
    quota["boundary"] = n - sum(quota.values())
    chosen = []
    for z, k in quota.items():
        by_pid: dict[str, list[dict]] = {}
        for ep in pool:
            if zone(ep) == z:
                by_pid.setdefault(ep["spec"]["procedure"], []).append(ep)
        for eps_ in by_pid.values():
            rng.shuffle(eps_)
        picked = []                  # round-robin over procedures
        while len(picked) < k and any(by_pid.values()):
            for pid in sorted(by_pid, key=lambda p: sum(c["spec"]["procedure"] == p for c in chosen)):
                if by_pid[pid] and len(picked) < k:
                    picked.append(by_pid[pid].pop())
        chosen += picked
    if len(chosen) < n:          # a short zone: top up from what's left
        rest = [ep for ep in pool if ep not in chosen]
        rng.shuffle(rest)
        chosen += rest[:n - len(chosen)]
    order = rng.permutation(len(chosen))
    return [dict(chosen[i], id=f"E{j + 1:02d}") for j, i in enumerate(order)]


def make(out_dir: Path, procedures: list[str] | None = None, log=print) -> Path:
    env = make_env("grid")
    specs = candidate_specs(procedures)
    pool = []
    for k, spec in enumerate(specs, 1):
        pool.append(run_spec(env, spec))
        log(f"[{k}/{len(specs)}] {spec.procedure} {spec.level}/{spec.seed} {spec.variant} -> {zone(pool[-1])}")
    env.close()

    chosen = select(pool)
    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = [{k: v for k, v in ep.items() if k != "images"} for ep in chosen]
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=1) + "\n")
    out_dir.mkdir(parents=True, exist_ok=True)
    page = out_dir / "label_episodes.html"
    page.write_text(_label_page(chosen))
    return page


def rescore(manifest: list[dict], log=print) -> list[dict]:
    """Re-run a labelled manifest's episodes and add the aligned-rule metrics, keeping ids."""
    env = make_env("grid")
    out = []
    for ep in manifest:
        new = run_spec(env, EpisodeSpec(**ep["spec"]))
        out.append(dict(ep, **{k: v for k, v in new.items() if k not in ("images", "spec")}))
        log(f"{ep['id']} rescored")
    env.close()
    return out


def round2_specs(procedures: list[str] | None = None, seeds=R2_SEEDS) -> list[EpisodeSpec]:
    return candidate_specs(procedures, levels=("L0", "L1", "L2", "L3"), seeds=seeds)


def target_ok(ep: dict, nominal: dict[str, float]) -> bool:
    r, ref = ep["target_area_ratio"], nominal[ep["spec"]["procedure"]]
    return r is not None and abs(r - ref) <= TARGET_TOL * ref


def select_by_variant(pool: list[dict], quota: dict[str, int] = R2_QUOTA, seed: int = 2) -> list[dict]:
    """Fill each variant's quota round-robin over procedures; never look at the scores."""
    rng = np.random.default_rng(seed)
    chosen = []
    for variant, k in quota.items():
        by_pid: dict[str, list[dict]] = {}
        for ep in pool:
            if ep["spec"]["variant"] == variant:
                by_pid.setdefault(ep["spec"]["procedure"], []).append(ep)
        for eps_ in by_pid.values():
            rng.shuffle(eps_)
        picked = []
        while len(picked) < k and any(by_pid.values()):
            for pid in sorted(by_pid, key=lambda p: (sum(c["spec"]["procedure"] == p for c in chosen + picked), p)):
                if by_pid[pid] and len(picked) < k:
                    picked.append(by_pid[pid].pop())
        chosen += picked
    order = rng.permutation(len(chosen))
    return [dict(chosen[i], id=f"R{j + 1:02d}") for j, i in enumerate(order)]


def make_round2(out_dir: Path, procedures: list[str] | None = None, log=print, rnd: int = 2) -> Path:
    """Rounds 2 and 3: the same selection, on round-specific scenes, files and page."""
    env = make_env("grid")
    nominal = {}
    for pid in procedures or dev_procedures():
        d = record_demo(env, pid, "L0", 0)
        nominal[pid] = float(d.frames[-1].garment_mask.sum() / d.frames[0].garment_mask.sum())
    specs = round2_specs(procedures, seeds=R3_SEEDS if rnd == 3 else R2_SEEDS)
    pool = []
    for k, spec in enumerate(specs, 1):
        ep = run_spec(env, spec)
        if target_ok(ep, nominal):
            pool.append(ep)
        log(f"[{k}/{len(specs)}] {spec.procedure} {spec.level}/{spec.seed} {spec.variant}"
            + ("" if pool and pool[-1] is ep else "  (target malformed, left out)"))
    env.close()
    chosen = select_by_variant(pool)
    if rnd == 3:
        chosen = [dict(ep, id="T3" + ep["id"][1:]) for ep in chosen]
    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    (MANIFEST_R3_PATH if rnd == 3 else MANIFEST_R2_PATH).write_text(json.dumps(
        [{k: v for k, v in ep.items() if k != "images"} for ep in chosen], indent=1) + "\n")
    out_dir.mkdir(parents=True, exist_ok=True)
    page = out_dir / f"label_episodes_round{rnd}.html"
    html = (_label_page(chosen).replace("zupa-298-77-labels", f"zupa-298-77-labels-r{rnd}")
            .replace("298-77: label each result.", f"298-77 round {rnd}: label each result.")
            .replace("success_labels.json", f"success_labels_r{rnd}.json"))
    if rnd == 3:
        html = html.replace(_QUESTION, _GUIDELINE)
    page.write_text(html)
    return page


def _jpeg(img: np.ndarray, width: int = 320) -> str:
    h, w = img.shape[:2]
    small = cv2.resize(img, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    assert ok
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def _crop(images: dict[str, np.ndarray], pad: int = 24) -> dict[str, np.ndarray]:
    """Zoom all three views onto the cloth with one shared box, so they stay comparable."""
    bg = images["start"][0, 0].astype(int)
    on = np.zeros(images["start"].shape[:2], dtype=bool)
    for img in images.values():
        on |= np.abs(img.astype(int) - bg).sum(axis=2) > 30
    ys, xs = np.nonzero(on)
    if not len(ys):
        return images
    h, w = on.shape
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, h)
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, w)
    side = max(y1 - y0, x1 - x0)              # square, so every card has the same shape
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    y0, x0 = min(max(cy - side // 2, 0), max(h - side, 0)), min(max(cx - side // 2, 0), max(w - side, 0))
    return {k: img[y0:y0 + side, x0:x0 + side] for k, img in images.items()}


def _label_page(episodes: list[dict]) -> str:
    cards = []
    for ep in episodes:
        im = _crop(ep["images"])
        cards.append(
            f'<section class="ep" data-id="{ep["id"]}"><h2>{ep["id"]}</h2><div class="imgs">'
            f'<figure><img src="{_jpeg(im["start"])}"><figcaption>1. Start</figcaption></figure>'
            f'<figure><img src="{_jpeg(im["target"])}"><figcaption>2. Target: what it should look like</figcaption></figure>'
            f'<figure><img src="{_jpeg(im["final"])}"><figcaption><b>3. Result: judge this one</b></figcaption></figure>'
            '</div><div class="btns"><button data-v="success">Success</button>'
            '<button data-v="fail">Fail</button><button data-v="unsure">Unsure</button>'
            '<input placeholder="note (optional)"></div></section>')
    return _PAGE.replace("{{CARDS}}", "\n".join(cards)).replace("{{N}}", str(len(episodes)))


_QUESTION = """Question for every episode: <i>would you accept the Result as
the same fold as the Target?</i> Judge the fold, not the exact position on the table. Use Unsure only if you
genuinely can't tell. Scores are hidden on purpose."""

# Round 3: round 2's misses were all lenient labels, some on unfinished folds.
_GUIDELINE = """Question for every episode: <i>would you accept the Result as
the same fold as the Target?</i> <b>Success</b> only if every fold in the Target is done and its edges line up
about as well as a person would accept (a couple of cm off is fine). <b>Fail</b> if any fold is missing or
half-done, a flap is flipped back, or the cloth is bunched or twisted so the shape differs. Ignore where the
cloth sits on the table and small rotations. Use Unsure only if you genuinely can't tell. Scores are hidden
on purpose."""

_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Success Rule Labels</title>
<style>
:root{--bg:#fafafa;--fg:#1a1a1a;--card:#fff;--line:#ddd;--muted:#666;--ok:#1e7d3a;--bad:#b42318;--mid:#8a6d00}
@media (prefers-color-scheme:dark){:root{--bg:#141414;--fg:#eee;--card:#1e1e1e;--line:#333;--muted:#aaa;--ok:#4cc26a;--bad:#ff6b5e;--mid:#e0b93a}}
body{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;margin:0 auto;max-width:1100px;padding:16px}
header{position:sticky;top:0;background:var(--bg);padding:8px 0;border-bottom:1px solid var(--line);z-index:1}
.ep{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px;margin:14px 0}
.ep h2{margin:0 0 8px;font-size:16px}.imgs{display:flex;gap:8px;flex-wrap:wrap}
figure{margin:0;flex:1 1 30%;min-width:200px}img{width:100%;border-radius:4px;display:block}
figcaption{color:var(--muted);font-size:13px;text-align:center}
.btns{display:flex;gap:8px;margin-top:10px;flex-wrap:wrap}
button{font:inherit;padding:6px 16px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg);cursor:pointer}
input{font:inherit;flex:1;min-width:160px;padding:6px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg)}
.ep[data-label=success]{border-color:var(--ok)}.ep[data-label=fail]{border-color:var(--bad)}.ep[data-label=unsure]{border-color:var(--mid)}
.ep[data-label=success] [data-v=success]{background:var(--ok);color:#fff}
.ep[data-label=fail] [data-v=fail]{background:var(--bad);color:#fff}
.ep[data-label=unsure] [data-v=unsure]{background:var(--mid);color:#fff}
#save{background:var(--fg);color:var(--bg)}
</style></head><body>
<header><b>298-77: label each result.</b> <span id="count">0</span>/{{N}} labelled
<button id="save">Download labels</button>
<p style="margin:4px 0;color:var(--muted);font-size:13px">Question for every episode: <i>would you accept the Result as
the same fold as the Target?</i> Judge the fold, not the exact position on the table. Use Unsure only if you
genuinely can't tell. Scores are hidden on purpose.</p></header>
{{CARDS}}
<script>
const KEY='zupa-298-77-labels';let L={};try{L=JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){}
const eps=[...document.querySelectorAll('.ep')];
function paint(){eps.forEach(s=>{const v=L[s.dataset.id];if(v){s.dataset.label=v.label;s.querySelector('input').value=v.note||''}});
document.getElementById('count').textContent=Object.values(L).filter(v=>v.label).length;
try{localStorage.setItem(KEY,JSON.stringify(L))}catch(e){}}
eps.forEach(s=>{const id=s.dataset.id;
s.querySelectorAll('button').forEach(b=>b.onclick=()=>{L[id]=Object.assign(L[id]||{},{label:b.dataset.v});paint()});
s.querySelector('input').oninput=e=>{L[id]=Object.assign(L[id]||{},{note:e.target.value});paint()}});
document.getElementById('save').onclick=()=>{const a=document.createElement('a');
a.href=URL.createObjectURL(new Blob([JSON.stringify(L,null,1)],{type:'application/json'}));
a.download='success_labels.json';a.click()};paint();
</script></body></html>
"""


# --- check ---------------------------------------------------------------------


@dataclass
class Agreement:
    n: int
    agree: int
    tp: int
    fp: int
    fn: int
    tn: int

    @property
    def rate(self) -> float:
        return self.agree / self.n if self.n else float("nan")


def agreement(rows: list[dict], tau: float, eps: float, rule: str = "absolute") -> Agreement:
    tp = fp = fn = tn = 0
    for r in rows:
        pred = rule_says(r, tau, eps, rule)
        human = r["label"] == "success"
        tp += pred and human
        fp += pred and not human
        fn += (not pred) and human
        tn += (not pred) and (not human)
    return Agreement(n=len(rows), agree=tp + tn, tp=tp, fp=fp, fn=fn, tn=tn)


def labelled_rows(manifest: list[dict], labels: dict) -> tuple[list[dict], list[str]]:
    """Join labels onto the manifest; 'unsure' and missing labels are left out and listed."""
    rows, skipped = [], []
    for ep in manifest:
        lab = (labels.get(ep["id"]) or {}).get("label")
        if lab in ("success", "fail"):
            rows.append(dict(ep, label=lab, note=labels[ep["id"]].get("note", "")))
        else:
            skipped.append(f"{ep['id']} ({lab or 'unlabelled'})")
    return rows, skipped


def check(manifest: list[dict], labels: dict, tau: float = SUCCESS_IOU_TAU,
          eps: float = SUCCESS_LANDMARK_EPS, rule: str = "absolute") -> dict:
    rows, skipped = labelled_rows(manifest, labels)
    now = agreement(rows, tau, eps, rule)
    grid = {(t, e): agreement(rows, t, e, rule).rate for t in TAUS for e in EPSS}
    best = max(grid.values()) if grid else float("nan")
    return {
        "rows": rows, "skipped": skipped, "current": now, "tau": tau, "eps": eps, "rule": rule,
        "passes": now.rate >= AGREEMENT_MIN, "grid": grid, "best": best,
        "disagreements": [r for r in rows if (r["label"] == "success") != rule_says(r, tau, eps, rule)],
    }


def rule_says(r: dict, tau: float, eps: float, rule: str = "absolute") -> bool:
    iou_key, err_key = RULES[rule]
    if rule == "absolute" and r.get("target_all_hidden"):
        return r[iou_key] >= tau            # as metrics.success: shape alone
    err = math.inf if r[err_key] is None else r[err_key]
    return r[iou_key] >= tau and err <= eps


def write_check_report(res: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    a = res["current"]
    iou_key, err_key = RULES[res["rule"]]
    what = "aligned IoU" if res["rule"] == "aligned" else "IoU"
    lines = [
        f"# 298-77 success rule ({res['rule']}): {'PASS' if res['passes'] else 'FAIL'}", "",
        f"Rule: {what} >= {res['tau']} and max visible landmark error <= {res['eps'] * 100:.1f} cm.",
        f"Agreement with hand labels: **{a.agree}/{a.n} = {a.rate:.0%}** (needs >= {AGREEMENT_MIN:.0%}).", "",
        "| | Human: success | Human: fail |", "|---|---|---|",
        f"| Rule: success | {a.tp} | {a.fp} |", f"| Rule: fail | {a.fn} | {a.tn} |", "",
    ]
    if res["skipped"]:
        lines += [f"Left out ({len(res['skipped'])}): " + ", ".join(res["skipped"]), ""]
    lines += ["## Agreement over thresholds", "",
              "| tau \\ eps (cm) | " + " | ".join(f"{e * 100:g}" for e in EPSS) + " |",
              "|---|" + "---|" * len(EPSS)]
    for t in TAUS:
        lines.append(f"| {t:.2f} | " + " | ".join(
            f"**{res['grid'][(t, e)]:.0%}**" if (t, e) == (res["tau"], res["eps"])
            else f"{res['grid'][(t, e)]:.0%}" for e in EPSS) + " |")
    if res["disagreements"]:
        lines += ["", "## Disagreements", "", "| Episode | Variant | IoU | Landmark err | Human | Note |",
                  "|---|---|---|---|---|---|"]
        for r in res["disagreements"]:
            s = r["spec"]
            v = s["variant"] + (f" {s['offset'] * 100:g} cm" if s["variant"] == "sloppy" else "") + \
                (f" {s['keep']} fold(s)" if s["variant"] == "partial" else "") + \
                (f" {s['perturbation']}" if s["perturbation"] else "")
            err = "too few shared" if r[err_key] is None else f"{r[err_key] * 100:.1f} cm"
            lines.append(f"| {r['id']} {s['procedure']} {s['level']} | {v} | {r[iou_key]:.2f} | "
                         f"{err} | {r['label']} | {r['note']} |")
    path = out_dir / f"success_rule_check_{res['rule']}.md"
    path.write_text("\n".join(lines) + "\n")
    (out_dir / f"success_rule_scatter_{res['rule']}.svg").write_text(
        scatter_svg(res["rows"], res["tau"], res["eps"], iou_key, err_key))
    return path


def scatter_svg(rows: list[dict], tau: float, eps: float, iou_key: str = "final_iou",
                err_key: str = "landmark_err_m", w: int = 560, h: int = 400) -> str:
    """IoU vs landmark error per episode, coloured by the human label, with the rule's box."""
    pad, emax = 50, 0.12
    def x(iou): return pad + iou * (w - 2 * pad)
    def y(err): return h - pad - min(err, emax) / emax * (h - 2 * pad)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="sans-serif" font-size="12">',
             f'<rect width="{w}" height="{h}" fill="#fff"/>',
             (f'<rect x="{x(tau):.1f}" y="{y(eps):.1f}" width="{x(1) - x(tau):.1f}" '
              f'height="{y(0) - y(eps):.1f}" fill="#1e7d3a" fill-opacity="0.08" stroke="#1e7d3a" '
              'stroke-dasharray="4 3"/>'),
             f'<line x1="{pad}" y1="{h - pad}" x2="{w - pad}" y2="{h - pad}" stroke="#333"/>',
             f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{h - pad}" stroke="#333"/>',
             f'<text x="{w / 2}" y="{h - 12}" text-anchor="middle">Mask IoU with target</text>',
             (f'<text x="14" y="{h / 2}" text-anchor="middle" transform="rotate(-90 14 {h / 2})">'
              'Max landmark error (cm)</text>')]
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        parts.append(f'<text x="{x(v):.1f}" y="{h - pad + 16}" text-anchor="middle">{v:g}</text>')
    for v in (0, 0.03, 0.06, 0.09, 0.12):
        parts.append(f'<text x="{pad - 6}" y="{y(v) + 4:.1f}" text-anchor="end">{v * 100:g}</text>')
    for r in rows:
        err = emax if r[err_key] is None else r[err_key]
        ok = r["label"] == "success"
        parts.append(f'<circle cx="{x(r[iou_key]):.1f}" cy="{y(err):.1f}" r="5" '
                     f'fill="{"#1e7d3a" if ok else "#b42318"}" fill-opacity="0.8"/>')
    parts += [f'<circle cx="{w - 150}" cy="{pad}" r="5" fill="#1e7d3a"/>',
              f'<text x="{w - 140}" y="{pad + 4}">human: success</text>',
              f'<circle cx="{w - 150}" cy="{pad + 18}" r="5" fill="#b42318"/>',
              f'<text x="{w - 140}" y="{pad + 22}">human: fail</text>', "</svg>"]
    return "\n".join(parts)
