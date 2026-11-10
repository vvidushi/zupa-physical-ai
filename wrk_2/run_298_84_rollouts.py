"""298-84 frozen SoftGym rollouts.

The simulator runs in Python 3.10. The saved LeRobot checkpoint runs in
Python 3.12. This file is both sides: ``--worker`` owns SoftGym, and the
default process owns the frozen model. No weight is updated.
"""
from __future__ import annotations

import json
import subprocess
import sys
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path("/workspace/zupa-physical-ai")
RUN = ROOT / "wrk_2/runpod/runpod_20261105_033057"
OUT = ROOT / "wrk_2/rollouts_298_84"
IPC = Path("/tmp/zupa84")
PROCEDURES = ("fold_napkin_triangle", "fold_towel_half")
ROLLOUT_SEED = 105
HELD_OUT_SEED = 205


_RESULT = None


def _reply(payload: dict) -> None:
    if _RESULT is None:
        raise RuntimeError("result channel is not open")
    _RESULT.write(json.dumps(payload) + "\n")
    _RESULT.flush()


def worker() -> None:
    global _RESULT
    import os
    saved = os.dup(1)
    os.dup2(2, 1)
    _RESULT = os.fdopen(saved, "w", buffering=1)
    sys.stdout = sys.stderr
    from PIL import Image

    from zupa.envs.cloth_env import ClothEnv
    from zupa.envs.scripted import PickPlacePolicy, record_demo, template_from_demo
    from zupa.envs.softgym_sim import SoftGymClothSim
    from zupa.eval.metrics import mask_iou, max_landmark_error, success
    from zupa.interfaces.schema import Action

    def action_to_vec(action):
        scale = np.array([0.05, 0.05, 0.05, 0.15, 0.15, 0.15, 1.0])
        vector = np.concatenate([np.asarray(action.d_pos, float), np.asarray(action.d_rot, float), [action.gripper]])
        return vector / scale

    class WorkerSoftGymSim(SoftGymClothSim):
        def __init__(self):
            super().__init__(env_kwargs={"picker_radius": 0.01})

        def load(self, mesh, rest, stiffness, gripper):
            if not mesh.is_rectangular:
                raise NotImplementedError("Only rectangular towel/napkin cloth is supported")
            ny, nx = mesh.grid_index.shape
            config = self._env.get_default_config()
            config["ClothSize"] = [nx, ny]
            config["ClothPos"] = [0.0, 0.05, 0.0]
            if "ClothStiff" in config:
                config["ClothStiff"] = [value * stiffness for value in config["ClothStiff"]]
            self._env.reset(config=config, initial_state=None)
            self._n = nx * ny
            self.set_positions(rest)
            self._env.action_tool.update_picker_boundary([-0.61, 0.0, -0.61], [0.61, 0.41, 0.61])
            self._pick = False
            self.move_gripper(gripper)

        def close(self):
            pass

    IPC.mkdir(parents=True, exist_ok=True)
    env = ClothEnv(WorkerSoftGymSim())
    demos = {}
    templates = {}
    frames: list = []
    last = None

    def save_rgb(obs, name: str) -> None:
        np.save(IPC / name, obs.rgb["cam_top"])

    for line in sys.stdin:
        command = json.loads(line)
        op = command["op"]
        if op == "record_demo":
            demo = record_demo(env, command["procedure"], "L0", seed=command["seed"])
            key = command["key"]
            demos[key] = demo
            templates[key] = template_from_demo(demo)
            np.save(IPC / f"{key}.npy", np.stack([frame.rgb["cam_top"] for frame in demo.frames]))
            _reply({"ok": True, "frames": len(demo.frames)})
        elif op == "reset":
            last = env.reset(command["procedure"], "L0", seed=command["seed"])
            frames = [last]
            save_rgb(last, "obs.npy")
            _reply({"ok": True, "t": last.t})
        elif op == "step":
            vector = np.asarray(command["action"], dtype=float)
            action = Action(d_pos=vector[:3], d_rot=vector[3:6], gripper=float(vector[6]))
            last = env.step(action)
            frames.append(last)
            save_rgb(last, "obs.npy")
            _reply({"ok": True, "t": last.t})
        elif op == "score":
            template = templates[command["template"]]
            gif = OUT / command["gif"]
            images = [Image.fromarray(frame.rgb["cam_top"]).resize((320, 240)) for frame in frames[::4]]
            if images:
                images[0].save(gif, save_all=True, append_images=images[1:], duration=160, loop=0)
            _reply({
                "ok": True,
                "success": bool(success(last, template)),
                "final_iou": float(mask_iou(last.garment_mask, template.mask)),
                "landmark_error_m": float(max_landmark_error(last, template)),
                "actions": len(frames) - 1,
            })
        elif op == "scripted":
            demo = demos[command["demo"]]
            obs = env.reset(command["procedure"], "L0", seed=command["seed"])
            expert = PickPlacePolicy()
            expert.reset(demo)
            rgbs = []
            actions = []
            times = []
            for _ in range(80):
                target = expert.act(obs)
                if target is None:
                    break
                rgbs.append(obs.rgb["cam_top"])
                actions.append(action_to_vec(target))
                times.append(obs.t)
                obs = env.step(target)
            np.savez(IPC / "heldout.npz", rgb=np.stack(rgbs), actions=np.stack(actions),
                     times=np.asarray(times, dtype=np.float32))
            _reply({"ok": True, "steps": len(actions)})
        elif op == "stop":
            _reply({"ok": True})
            return
        else:
            _reply({"ok": False, "error": f"unknown op {op}"})


class RemoteSim:
    def __init__(self):
        env = ROOT / "runs/act_prep/runpod_env.sh"
        self.proc = subprocess.Popen(
            ["bash", "-lc", f"source {env} && exec /opt/zupa-softgym/bin/python {ROOT / 'wrk_2/run_298_84_rollouts.py'} --worker"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )

    def call(self, payload: dict) -> dict:
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"simulator exited with code {self.proc.poll()}")
            if line.strip():
                break
        reply = json.loads(line)
        if not reply.get("ok", False):
            raise RuntimeError(reply)
        return reply

    def close(self) -> None:
        if self.proc.poll() is not None:
            return
        try:
            self.call({"op": "stop"})
        except Exception:
            self.proc.terminate()


def controller() -> None:
    import torch
    from importlib.metadata import version
    from types import SimpleNamespace

    from zupa.interfaces.constants import ACTION_CHUNK, DEMO_FRAMES
    from zupa.models.encoder import DemoEncoder
    from zupa.models.m1_act.train import vec_to_action

    if version("lerobot") != "0.6.1":
        raise RuntimeError("This checkpoint requires lerobot==0.6.1")
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from torch import nn

    class Head(nn.Module):
        def __init__(self, feat_dim: int):
            super().__init__()
            config = ACTConfig(
                input_features={
                    "observation.environment_state": PolicyFeature(
                        type=FeatureType.ENV, shape=((DEMO_FRAMES + 1) * feat_dim,)),
                    "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
                },
                output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))},
                chunk_size=ACTION_CHUNK, n_action_steps=ACTION_CHUNK,
                dim_model=128, n_heads=4, dim_feedforward=512,
                n_encoder_layers=2, n_decoder_layers=1, n_vae_encoder_layers=2,
                dropout=0.0, use_vae=False, pretrained_backbone_weights=None,
                device="cpu", push_to_hub=False,
            )
            self.policy = ACTPolicy(config)

    OUT.mkdir(parents=True, exist_ok=True)
    IPC.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = json.loads((RUN / "manifest.json").read_text())
    prep = manifest["feature_preprocessing"]
    mean = torch.tensor(prep["mean"], dtype=torch.float32, device=device)
    scale = torch.tensor(prep["scale"], dtype=torch.float32, device=device)
    encoder = DemoEncoder(pretrained=False, image_size=224).to(device)
    encoder.load_state_dict(torch.load(RUN / "encoder.pt", map_location=device, weights_only=True))
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    model = Head(encoder.dim).to(device)
    checkpoint = torch.load(RUN / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    before = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}

    def tokens_from_rgb(rgb: np.ndarray) -> torch.Tensor:
        frames = [SimpleNamespace(rgb={"cam_top": frame}) for frame in rgb]
        with torch.no_grad():
            return (encoder.encode_frames(frames) - mean) / scale

    def predict(demo_tokens: torch.Tensor, rgb: np.ndarray, time_s: float, previous: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            obs = tokens_from_rgb(rgb[None])[0]
            demo = torch.nn.functional.normalize(demo_tokens, dim=-1).flatten()
            obs_n = torch.nn.functional.normalize(obs, dim=-1)
            state = torch.tensor([time_s, *previous.tolist()], dtype=torch.float32, device=device)
            batch = {
                "observation.environment_state": torch.cat([demo, obs_n]).unsqueeze(0),
                "observation.state": state.unsqueeze(0),
            }
            return model.policy.predict_action_chunk(batch)[0].detach().cpu().numpy()

    sim = RemoteSim()
    try:
        demos = {}
        for procedure in PROCEDURES:
            key = f"demo_{procedure}"
            sim.call({"op": "record_demo", "procedure": procedure, "seed": ROLLOUT_SEED + 1000, "key": key})
            demos[procedure] = tokens_from_rgb(np.load(IPC / f"{key}.npy"))
        rollouts = []
        for procedure in PROCEDURES:
            other = next(item for item in PROCEDURES if item != procedure)
            conditions = (
                ("correct", demos[procedure], procedure),
                ("wrong", demos[other], other),
                ("absent", torch.zeros_like(demos[procedure]), None),
            )
            for name, demo_tokens, demo_procedure in conditions:
                state = sim.call({"op": "reset", "procedure": procedure, "seed": ROLLOUT_SEED})
                previous = np.zeros(7, dtype=np.float32)
                queue: deque = deque()
                for _ in range(80):
                    if not queue:
                        chunk = predict(demo_tokens, np.load(IPC / "obs.npy"), state["t"], previous)
                        queue.extend(vec_to_action(vector) for vector in chunk[:ACTION_CHUNK])
                    action = queue.popleft()
                    vector = np.concatenate([action.d_pos, action.d_rot, [action.gripper]]).tolist()
                    state = sim.call({"op": "step", "action": vector})
                    previous = np.asarray(vector, dtype=np.float32)
                score = sim.call({"op": "score", "template": f"demo_{procedure}",
                                   "gif": f"{procedure}_{name}.gif"})
                row = {"procedure": procedure, "seed": ROLLOUT_SEED, "demo": name,
                       "demo_procedure": demo_procedure, **{k: score[k] for k in
                       ("success", "final_iou", "landmark_error_m", "actions")}}
                rollouts.append(row)
                print(json.dumps(row), flush=True)
        held_out = []
        for procedure in PROCEDURES:
            sim.call({"op": "scripted", "procedure": procedure, "seed": HELD_OUT_SEED,
                      "demo": f"demo_{procedure}"})
            data = np.load(IPC / "heldout.npz")
            demo_tokens = demos[procedure]
            errors = []
            previous = np.zeros(7, dtype=np.float32)
            queue = deque()
            for rgb, target, time_s in zip(data["rgb"], data["actions"], data["times"]):
                if not queue:
                    chunk = predict(demo_tokens, rgb, float(time_s), previous)
                    queue.extend(chunk[:ACTION_CHUNK])
                errors.append(np.abs(queue.popleft() - target))
                previous = target.astype(np.float32)
            stacked = np.stack(errors)
            held_out.append({"procedure": procedure, "seed": HELD_OUT_SEED,
                             "steps": int(len(errors)), "l1": float(stacked.mean()),
                             "weight_update": False})
            print(json.dumps(held_out[-1]), flush=True)
        unchanged = all(torch.equal(before[key], value.detach().cpu())
                        for key, value in model.state_dict().items())
        report = {
            "issue": "298-84", "backend": "softgym", "model": "lerobot",
            "checkpoint_epoch": checkpoint.get("epoch"), "weights_unchanged": unchanged,
            "training_curve": "wrk_2/runpod/runpod_20261105_033057/loss.png",
            "rollouts": rollouts, "held_out_forward": held_out,
        }
        (OUT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        summary = ["# 298-84 SoftGym rollouts", "", "Frozen checkpoint. No weight update.",
                   f"- Weights unchanged: {unchanged}", ""]
        for row in rollouts:
            summary.append(f"- {row['procedure']} {row['demo']}: success={row['success']} "
                           f"IoU={row['final_iou']:.3f} landmark={row['landmark_error_m']:.3f} m")
        summary.append("")
        for row in held_out:
            summary.append(f"- held-out {row['procedure']} seed {row['seed']}: L1={row['l1']:.4f}")
        (OUT / "summary.md").write_text("\n".join(summary) + "\n")
        print(json.dumps(report, indent=2), flush=True)
    finally:
        sim.close()


if __name__ == "__main__":
    if "--worker" in sys.argv:
        worker()
    else:
        controller()
