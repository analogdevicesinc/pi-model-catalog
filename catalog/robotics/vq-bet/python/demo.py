# Copyright © 2026 Analog Devices, Inc.
"""VQ-BeT -- Vector-Quantized Behavior Transformer demo.

Shows the two-stage pipeline on one bundled demonstration: (1) the VQ-VAE
encodes the recorded actions into discrete codebook tokens, (2) the
transformer predicts those tokens from the observation history, (3) the
VQ-VAE decoder reconstructs continuous actions. Prints the codebook tokens,
their utilization, and the predicted actions beside the recorded ones.

Usage:
    python demo.py                    # bundled pick_block.npz
    python demo.py push_block.npz     # bare names resolve to ../input
    python demo.py /path/to/traj.npz  # any npz with 'obs' (T>=8, 20) and
                                      # 'action_target' (T, 7)

A missing or incompatible file raises with a clear message.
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
from model import VQBeT  # noqa: E402

WEIGHTS = MODEL_DIR / "weights" / "vq_bet_synth.pth"
DEFAULT_INPUT = MODEL_DIR / "input" / "pick_block.npz"

OBS_DIM = 20
ACT_DIM = 7
SEQ_LEN = 8


def load_model() -> VQBeT:
    if not WEIGHTS.exists():
        raise FileNotFoundError(f"weights missing at {WEIGHTS}")
    ckpt = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    model = VQBeT(
        obs_dim=ckpt.get("obs_dim", OBS_DIM),
        act_dim=ckpt.get("act_dim", ACT_DIM),
        num_codes=ckpt.get("num_codes", 128),
    )
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def load_scenario(input_path: Path | str | None
                  ) -> tuple[torch.Tensor, torch.Tensor, str, str]:
    """Load (obs, action_target, scenario_name, description) from an .npz.

    Bare filenames resolve against ``input/``. The file must carry an
    ``obs`` array shaped (T >= SEQ_LEN, OBS_DIM) and an ``action_target``
    array shaped (T, ACT_DIM). The whole demonstration is returned, and the
    policy consumes it as consecutive SEQ_LEN-step windows, which is the shape
    it was trained on. Missing or mis-shaped files raise.
    """
    p = Path(input_path) if input_path is not None else DEFAULT_INPUT
    if not p.exists() and p.parent == Path("."):
        p = MODEL_DIR / "input" / p.name
    if not p.exists():
        bundled = ", ".join(
            f.name for f in sorted((MODEL_DIR / "input").glob("*.npz")))
        raise FileNotFoundError(
            f"scenario file not found: {input_path} (bundled scenarios: {bundled})")
    with np.load(str(p), allow_pickle=True) as bundle:
        for key in ("obs", "action_target"):
            if key not in bundle.files:
                raise ValueError(f"{p.name} has no '{key}' array (keys: {bundle.files})")
        obs = np.asarray(bundle["obs"], dtype=np.float32)
        act = np.asarray(bundle["action_target"], dtype=np.float32)
        desc = (str(bundle["description"].item())
                if "description" in bundle.files else "")
    if obs.ndim != 2 or obs.shape[0] < SEQ_LEN or obs.shape[1] != OBS_DIM:
        raise ValueError(
            f"{p.name}: expected obs shaped (T>={SEQ_LEN}, {OBS_DIM}), got {obs.shape}")
    if act.shape != (obs.shape[0], ACT_DIM):
        raise ValueError(
            f"{p.name}: expected action_target shaped {(obs.shape[0], ACT_DIM)}, "
            f"got {act.shape}")
    # Whole SEQ_LEN-step windows over the demonstration.
    n_scored = (obs.shape[0] // SEQ_LEN) * SEQ_LEN
    return (torch.from_numpy(obs[:n_scored]),
            torch.from_numpy(act[:n_scored]),
            p.stem, desc)


@torch.inference_mode()
def infer(input_path: Path | str | None = None) -> dict:
    """Encode one demonstration's actions and predict them from its observations.

    Returns `scenario` and `description`, `obs` and `actions_gt` (the recorded
    (T, 20) observations and (T, 7) actions), `vq_recon` (the VQ-VAE
    reconstruction of the actions), `vq_indices` ((T, 2) codebook tokens) and
    `pred_actions` (the transformer's (T, 7) actions, one SEQ_LEN window at a
    time).
    """
    model = load_model()
    obs, actions_gt, scenario, desc = load_scenario(input_path)
    n_steps = int(actions_gt.shape[0])

    # Stage 1: encode the recorded actions through the VQ-VAE.
    recon_vq, indices, _ = model.vqvae(actions_gt)

    # Stage 2: the transformer predicts actions from the observation history,
    # one SEQ_LEN-step window at a time across the whole demonstration.
    pred_actions = torch.cat(
        [model(obs[s:s + SEQ_LEN].unsqueeze(0)).squeeze(0)
         for s in range(0, n_steps, SEQ_LEN)],
        dim=0,
    )
    return {
        "scenario": scenario,
        "description": desc,
        "obs": obs,
        "actions_gt": actions_gt,
        "vq_recon": recon_vq,
        "vq_indices": indices,
        "pred_actions": pred_actions,
    }


def summarize(raw: dict) -> dict:
    """The answer as plain lists: tokens, their usage and the predicted actions."""
    all_idx1 = raw["vq_indices"][:, 0].tolist()
    all_idx2 = raw["vq_indices"][:, 1].tolist()
    return {
        "scenario": raw["scenario"],
        "description": raw["description"],
        "steps_scored": int(raw["actions_gt"].shape[0]),
        "window_steps": SEQ_LEN,
        "obs": raw["obs"].numpy().tolist(),
        "actions_gt": raw["actions_gt"].numpy().tolist(),
        "vq_recon": raw["vq_recon"].numpy().tolist(),
        "pred_actions": raw["pred_actions"].numpy().tolist(),
        "vq_indices_cb1": all_idx1,
        "vq_indices_cb2": all_idx2,
        "unique_codes_cb1": len(set(all_idx1)),
        "unique_codes_cb2": len(set(all_idx2)),
        "total_codes": 128,
    }


def run(input_path: Path | str | None = None) -> dict:
    """Run one demonstration through both stages and return the answer."""
    return summarize(infer(input_path))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("input", nargs="?", default=None,
                   help="bundled scenario .npz (bare names resolve to ../input); "
                        "default: pick_block.npz")
    args = p.parse_args()
    r = run(args.input)
    print("VQ-BeT -- Vector-Quantized Behavior Transformer Demo")
    print(f"  scenario: {r['scenario']}")
    if r["description"]:
        print(f"  {r['description']}")
    print()
    print("Stage 1: VQ-VAE encoding/decoding")
    print(f"  Codebook 1 indices:    {r['vq_indices_cb1']}")
    print(f"  Codebook 2 indices:    {r['vq_indices_cb2']}")
    print(f"  Unique codes used:     CB1={r['unique_codes_cb1']}/{r['total_codes']}, "
          f"CB2={r['unique_codes_cb2']}/{r['total_codes']}")
    print()
    print("Stage 2: Transformer prediction")
    print(f"  Steps scored:          {r['steps_scored']} "
          f"({r['steps_scored'] // r['window_steps']} windows of {r['window_steps']})")
    print()
    print("Recorded vs predicted actions (first 4 timesteps):")
    for t in range(min(4, SEQ_LEN)):
        gt_str = ", ".join(f"{v:+.3f}" for v in r["actions_gt"][t])
        pr_str = ", ".join(f"{v:+.3f}" for v in r["pred_actions"][t])
        print(f"  t={t}: GT=[{gt_str}]")
        print(f"       PR=[{pr_str}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
