# `zupa.envs`: the garment environment

One env for the whole team. Every model, the eval harness, Gate 1 and the
perception pilots use this, so results are comparable. Owner: Shreya (298-59).

## Get an env

```python
from zupa.envs import make_env

env = make_env()                 # "grid" backend: runs on any laptop and in CI
env = make_env("softgym")        # FleX backend: Linux + NVIDIA GPU, softgym/pyflex installed

obs = env.reset(procedure_id="fold_towel_half", level="L0", seed=0)
obs = env.step(action)           # zupa.interfaces.schema.Action
obs = env.inject(perturbation)   # zupa.interfaces.schema.Perturbation
```

This is exactly the API `zupa.eval.harness.run_trial` calls. Don't construct
backends directly; if you need something the env doesn't do, open a Linear
issue against 298-59 rather than starting a second env.

## What you get in `Obs`

| Field | Contents |
|---|---|
| `rgb`, `depth`, `cam_K`, `cam_T` | All three `CAMERA_IDS`, 480×640. `cam_T` is camera→world, OpenCV axes. |
| `garment_mask` | `uint8` 0/1 from `cam_top` (`REFERENCE_CAM`) |
| `landmarks` | World-frame `xyz` (metres, z up, table at z=0), `uv` in `cam_top`, honest `visible` (hidden under a fold → `False`) |
| `t` | Seconds since reset, 0.1 s per action |

## Rules every policy must follow

- **Same scene for the same `(procedure_id, level, seed)`**, across runs and
  machines. That is what makes matched trials fair.
- **Two hands.** Every `Action` drives both grippers: `d_pos`, `d_rot`, `gripper`
  are the left hand and `right_d_pos`, `right_d_rot`, `right_gripper` the right
  (14 numbers, left then right). An idle hand gets a zero delta and keeps its
  gripper value. `bimanual(d_pos, gripper)` builds an `Action` from `(2, 3)` / `(2,)`
  arrays and `hands(action)` splits one back.
- **The grippers start at `GRIPPER_HOME`**: left `(-0.15, 0, 0.12)`, right
  `(0.15, 0, 0.12)`. `Obs` has no gripper pose, so a policy that dead-reckons its
  positions must start from here (Model 3: `HierarchicalDSLPolicy(..., home=GRIPPER_HOME)`).
- **Actions are checked.** Every `d_pos`/`d_rot` must be shape `(3,)` and finite,
  and both grippers in `[0, 1]`; anything else raises. Each hand's translation is
  clipped to `MAX_D_POS` by norm. A gripper `>= 0.5` closes that hand.

## Demos and success templates

```python
from zupa.envs.scripted import PickPlacePolicy, RandomPolicy, record_demo, template_from_demo

demo = record_demo(env, "fold_towel_half", "L0", seed=0)   # 11-frame scripted demo
template = template_from_demo(demo)                       # target = demo's last frame
```

## Procedures and levels

All 7 dev procedures in `configs/splits.yaml` map to a garment (towel, napkin,
t-shirt, long-sleeve, pants). Levels: **L0** nominal pose · **L1** random
position and rotation · **L2/L3** also random size and stiffness. These level
settings are provisional until checked against the L0–L3 protocol.

## Backend status

| Backend | Runs on | Status |
|---|---|---|
| `grid` | anywhere | Working. Good for pipeline tests; not for reported numbers. Fabric bunching and L2 wrinkles flatten out. |
| `softgym` | Linux + NVIDIA GPU | Written, **not yet run**. Towel/napkin only until garment meshes are added. |

Try it: `python -m zupa.envs.demo --garment tshirt`
