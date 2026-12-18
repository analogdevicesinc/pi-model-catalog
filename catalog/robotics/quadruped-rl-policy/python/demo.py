"""Quadruped RL policy -- MuJoCo Ant locomotion controller laptop demo.

The model is the deterministic actor of an RL-trained (PPO) policy for the
MuJoCo Ant quadruped: a 112-dim proprioceptive observation (joint angles,
velocities, contact forces, plus a time-remaining feature) maps to 8 joint
torque commands in [-1, 1]. The actor reads the raw observation: the upstream
agent's VecNormalize observation scaling is not included, so its commands are
not the upstream agent's control law. The bundled ``input/observations.npy`` is
a 64-step closed-loop MuJoCo rollout of this actor.

Pipeline: observations [64, 112] -> int8 ONNX actor -> actions [64, 8] ->
per-joint saturation and command-size summary, plus an optional plot.

Usage:
    python demo.py                          # bundled 64-step rollout
    python demo.py ../input/observations.npy --out-dir /tmp/quad
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent

INT8_ONNX = MODEL_DIR / "weights" / "quadruped-rl-policy_int8.onnx"
INPUT_DIR = MODEL_DIR / "input"
DEFAULT_INPUT = INPUT_DIR / "observations.npy"

OBS_DIM = 112
ACT_DIM = 8
# MuJoCo Ant actuator order: hip + ankle for each of the four legs.
JOINT_NAMES = [
    "hip_1", "ankle_1", "hip_2", "ankle_2",
    "hip_3", "ankle_3", "hip_4", "ankle_4",
]
SATURATION = 0.99  # |command| at/above this counts as an actuator saturating

_SESSION: ort.InferenceSession | None = None


def _session() -> ort.InferenceSession:
    global _SESSION
    if _SESSION is None:
        if not INT8_ONNX.exists():
            raise FileNotFoundError(f"weights missing at {INT8_ONNX} (run: git lfs pull)")
        _SESSION = ort.InferenceSession(str(INT8_ONNX), providers=["CPUExecutionProvider"])
    return _SESSION


def _load_observations(path: Path) -> np.ndarray:
    obs = np.load(path).astype(np.float32)
    if obs.ndim == 1:
        obs = obs[None, :]
    if obs.ndim != 2 or obs.shape[1] != OBS_DIM:
        raise ValueError(f"expected observations of shape [N, {OBS_DIM}], got {obs.shape}")
    return obs


def predict(obs: np.ndarray) -> np.ndarray:
    """[N, 112] observations -> [N, 8] joint commands from the int8 actor."""
    return _session().run(["action"], {"observation": obs})[0].astype(np.float32)


def infer(input_path=None, out_dir=None) -> dict:
    """Run the actor over one rollout; with ``out_dir``, also write the joint-command plot.

    Returns `input` (path), `observations` ([N, 112]), `actions` ([N, 8] joint
    commands) and `actions_png` (the plot's path, or None).
    """
    input_path = Path(input_path) if input_path is not None else DEFAULT_INPUT
    obs = _load_observations(input_path)
    actions = predict(obs)
    png = None
    if out_dir is not None:
        try:
            png = _plot_actions(actions, Path(out_dir))
        except Exception:  # visualization is best-effort, never fail the demo
            pass
    return {"input": str(input_path), "observations": obs, "actions": actions,
            "actions_png": png}


def summarize(raw: dict) -> dict:
    """The short answer: first command, command size and saturation per joint."""
    actions = raw["actions"]
    peak_abs = np.max(np.abs(actions), axis=0)          # per-joint peak demand
    per_step_norm = np.linalg.norm(actions, axis=1)      # aggressiveness per step
    saturated = np.abs(actions) >= SATURATION
    out: dict = {
        "input": raw["input"],
        "obs_dim": OBS_DIM,
        "act_dim": ACT_DIM,
        "n_steps": int(raw["observations"].shape[0]),
        "joint_names": JOINT_NAMES,
        "action_norm_mean": round(float(per_step_norm.mean()), 4),
        "action_norm_max": round(float(per_step_norm.max()), 4),
        "saturation_fraction": round(float(saturated.mean()), 4),
        "per_joint_peak_abs": [round(float(v), 4) for v in peak_abs],
        # The first-step command, the concrete first control output.
        "action": [round(float(a), 4) for a in actions[0]],
    }
    if raw["actions_png"] is not None:
        out["actions_png"] = raw["actions_png"]
    return out


def run(input_path=None, out_dir=None) -> dict:
    """Run the actor over one rollout and return the short answer."""
    return summarize(infer(input_path, out_dir))


def _plot_actions(actions: np.ndarray, out_dir: Path) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    steps = np.arange(actions.shape[0])
    fig, ax = plt.subplots(figsize=(8, 4))
    for j in range(ACT_DIM):
        ax.plot(steps, actions[:, j], linewidth=1.2, label=JOINT_NAMES[j])
    ax.axhline(1.0, color="0.6", linestyle="--", linewidth=0.8)
    ax.axhline(-1.0, color="0.6", linestyle="--", linewidth=0.8)
    ax.set_xlabel("rollout step")
    ax.set_ylabel("joint torque command")
    ax.set_ylim(-1.15, 1.15)
    ax.set_title("Ant policy: 8 joint commands over the rollout")
    ax.legend(ncol=4, fontsize=7, loc="lower center")
    fig.tight_layout()
    dst = out_dir / "joint_actions.png"
    fig.savefig(dst, dpi=110)
    plt.close(fig)
    return str(dst)


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    ap.add_argument("input", nargs="?", default=None, help="observations .npy [N, 112]")
    ap.add_argument("--out-dir", default=None, help="write the joint-command plot here")
    args = ap.parse_args()
    r = run(Path(args.input) if args.input else None, out_dir=args.out_dir)
    print(f"input:        {Path(r['input']).name} ({r['n_steps']} steps)")
    print(f"first action: {r['action']}")
    print(f"action_norm:  mean={r['action_norm_mean']} max={r['action_norm_max']}")
    print(f"saturation:   {r['saturation_fraction']:.1%} of joint commands at limit")
    if "actions_png" in r:
        print(f"plot:         {r['actions_png']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
