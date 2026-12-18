# Copyright © 2026 Analog Devices, Inc.
"""Diffusion Policy -- action-chunk denoising demo.

Conditions the policy on a joint-position history from a real bimanual
teleoperation recording and runs the 20-step DDPM reverse process, from
Gaussian noise to a 16-step joint-command chunk.

Usage:
    python demo.py                        # coffee_left.npz
    python demo.py screwdriver_left.npz   # bundled scenario (bare names resolve to ../input)
    python demo.py /path/to/traj.npz      # any npz with a (>=8, 14) 'state' array in radians
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent
sys.path.insert(0, str(HERE))
from model import (ACT_DIM, ACT_HORIZON, NUM_STEPS, OBS_DIM, OBS_HORIZON,  # noqa: E402
                   STATE_DIM, DDPMScheduler, DiffusionPolicyUNet, JointNormalizer)

WEIGHTS = MODEL_DIR / "weights" / "diffusion_policy.pth"
DEFAULT_SCENARIO = "coffee_left.npz"

NUM_DENOISE_STEPS = NUM_STEPS
# Fixes the DDPM draw so the demo reproduces run to run.
DEMO_SEED = 0


def _checkpoint() -> dict:
    if not WEIGHTS.exists():
        raise FileNotFoundError(f"weights missing at {WEIGHTS}")
    return torch.load(WEIGHTS, map_location="cpu", weights_only=True)


def load_model() -> DiffusionPolicyUNet:
    ckpt = _checkpoint()
    model = DiffusionPolicyUNet(
        obs_dim=ckpt.get("obs_dim", OBS_DIM),
        act_dim=ckpt.get("act_dim", ACT_DIM),
        obs_horizon=ckpt.get("obs_horizon", OBS_HORIZON),
        act_horizon=ckpt.get("act_horizon", ACT_HORIZON),
    )
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def load_policy() -> tuple[DiffusionPolicyUNet, JointNormalizer, DDPMScheduler]:
    """The model plus the units it speaks and the schedule it was trained on."""
    ckpt = _checkpoint()
    model = load_model()
    norm = JointNormalizer.from_checkpoint(ckpt)
    sched = DDPMScheduler(num_steps=ckpt.get("num_denoise_steps", NUM_STEPS))
    return model, norm, sched


def _resolve(input_path: Path | str | None) -> Path:
    p = Path(DEFAULT_SCENARIO if input_path is None else input_path)
    if not p.exists() and p.parent == Path("."):
        p = MODEL_DIR / "input" / p.name
    if not p.exists():
        bundled = ", ".join(f.name for f in sorted((MODEL_DIR / "input").glob("*.npz")))
        raise FileNotFoundError(
            f"scenario file not found: {input_path} (bundled scenarios: {bundled})")
    return p


def _read_scenario(input_path: Path | str | None) -> dict:
    """Read a scenario: a joint-position history and, where present, what came next.

    A scenario stores `state`, at least OBS_HORIZON samples of the 14-dim
    bimanual joint-position vector in radians, oldest first, with the arm the
    policy commands in dims 0:7. The bundled ones also store `action_future`,
    the 16 joint commands the operator sent after that history.
    """
    p = _resolve(input_path)
    with np.load(str(p), allow_pickle=True) as bundle:
        if "state" not in bundle.files:
            raise ValueError(
                f"{p.name} has no 'state' array (keys: {bundle.files})")
        state = np.asarray(bundle["state"], dtype=np.float32)

        def get(k: str) -> str:
            return str(bundle[k].item()) if k in bundle.files else ""

        rec = {
            "path": p, "scenario": p.stem, "state": state,
            "description": get("description"), "task": get("task"),
            "arm": get("arm"), "source": get("source"),
            "episode": int(bundle["episode"]) if "episode" in bundle.files else -1,
            "frame": int(bundle["frame"]) if "frame" in bundle.files else -1,
            "action_future": (np.asarray(bundle["action_future"], dtype=np.float32)
                              if "action_future" in bundle.files else None),
        }
    if state.ndim != 2 or state.shape[0] < OBS_HORIZON or state.shape[1] != STATE_DIM:
        raise ValueError(
            f"{p.name}: expected a state array shaped (T>={OBS_HORIZON}, {STATE_DIM}) "
            f"in radians, got {state.shape}")
    rec["history"] = torch.from_numpy(state[-OBS_HORIZON:]).unsqueeze(0)
    return rec


def _load_scenario(input_path: Path | str | None) -> tuple[torch.Tensor, str, str]:
    """The (1, 8, 20) conditioning tensor for a scenario, its name and its text."""
    rec = _read_scenario(input_path)
    _model, norm, _sched = load_policy()
    problems = norm.check(rec["history"])
    if problems:
        raise ValueError(f"{rec['path'].name} is not a joint-position history: "
                         + "; ".join(problems))
    return norm.encode(rec["history"]), rec["scenario"], rec["description"]


@torch.inference_mode()
def infer(input_path: Path | str | None = None) -> dict:
    """Denoise one action chunk conditioned on a scenario's joint history.

    Returns `scenario` (the record `_read_scenario` builds: path, name, text
    fields, `state`, `history` and `action_future`, the operator's next 16
    commands or None), `num_steps`, `intermediates` (the normalized chunk after
    each reverse step, noise first) and `trajectory` (the final chunk in
    radians, (16, 7)).
    """
    model, norm, scheduler = load_policy()
    rec = _read_scenario(input_path)
    hist = rec["history"]

    problems = norm.check(hist)
    if problems:
        raise ValueError(f"{rec['path'].name} is not a joint-position history: "
                         + "; ".join(problems))

    obs = norm.encode(hist)
    # The reverse process is stochastic; a fixed seed makes the chunk
    # reproducible. It is one sample from the policy's distribution.
    generator = torch.Generator(device="cpu").manual_seed(DEMO_SEED)
    intermediates = scheduler.denoise_loop(
        model, obs, (1, ACT_HORIZON, ACT_DIM), generator=generator)
    return {
        "scenario": rec,
        "num_steps": scheduler.num_steps,
        "intermediates": [s.squeeze(0).numpy() for s in intermediates],
        "trajectory": norm.decode(intermediates[-1], hist).squeeze(0).numpy(),
    }


def summarize(raw: dict) -> dict:
    """The short answer: the chunk, its denoising trace and how it converged."""
    rec, traj = raw["scenario"], raw["trajectory"]
    hist = rec["history"]
    step_norms = [float(torch.from_numpy(s).norm()) for s in raw["intermediates"]]
    initial_norm, final_norm = step_norms[0], step_norms[-1]
    convergence_pct = ((initial_norm - final_norm) / max(initial_norm, 1e-6) * 100.0
                       if initial_norm > 0 else 0.0)
    smoothness = float(np.mean(np.abs(np.diff(traj, axis=0))))
    return {
        "scenario": rec["scenario"],
        "description": rec["description"],
        "task": rec["task"],
        "arm": rec["arm"],
        "source": rec["source"],
        "num_steps": raw["num_steps"],
        "final_trajectory": traj.tolist(),
        "step_norms": step_norms,
        "intermediates": raw["intermediates"],
        "observation": hist.squeeze(0).numpy().tolist(),
        "reference_pose": hist[0, -1, :ACT_DIM].numpy().tolist(),
        "trajectory_smoothness": round(smoothness, 5),
        "final_step_norm": round(final_norm, 4),
        "convergence_pct": round(convergence_pct, 2),
    }


def run(input_path: Path | None = None) -> dict:
    """One denoised action chunk for a scenario as a dict."""
    return summarize(infer(input_path))


def run_diffusion(input_path: Path | str | None = None) -> dict:
    """The same answer as `run`."""
    return run(input_path)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("input", nargs="?", default=None,
                   help="bundled scenario .npz (bare names resolve to ../input); "
                        f"default: {DEFAULT_SCENARIO}")
    args = p.parse_args()
    r = run_diffusion(args.input)
    traj = np.array(r["final_trajectory"])
    print(f"scenario:   {r['scenario']}")
    if r["description"]:
        print(f"            {r['description']}")
    print(f"denoising:  {r['num_steps']} steps, chunk norm {r['step_norms'][0]:.2f} -> "
          f"{r['step_norms'][-1]:.2f}")
    print(f"chunk:      ({ACT_HORIZON}, {ACT_DIM}) joint commands in radians, first 4:")
    for t in range(4):
        print(f"  t={t:2d}: [{', '.join(f'{v:+.3f}' for v in traj[t])}]")
    print(f"mean step-to-step change: {r['trajectory_smoothness']:.4f} rad")
    return 0


if __name__ == "__main__":
    sys.exit(main())
