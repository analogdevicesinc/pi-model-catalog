# Copyright © 2026 Analog Devices, Inc.
"""Score the policy on held-out ALOHA episodes, against the do-nothing baselines.

Reproduces the numbers in README.md. The evaluation reads the second half of
the episodes of each published task, which training never sees, enumerates one
window every `stride` frames, and compares the chunk the policy generates with
the 16 joint commands the operator actually sent.

    pip install -r requirements.txt pandas pyarrow huggingface_hub
    python evaluate.py                       # both arms of coffee, left of screwdriver
    python evaluate.py --draws 16            # also score the mean of 16 draws
    python evaluate.py --ridge               # add the linear baseline (downloads all 15 tasks)

Baselines, all on the same windows:
  hold last pose      repeat the last observed joint pose for all 16 steps, which
                      is what a position-commanded arm does if it is sent nothing
  mean displacement   the average chunk displacement of the training episodes
  constant velocity   extrapolate the last observed joint rate
  train-mean chunk    the mean absolute chunk of the training episodes
  all-zeros           command every joint to zero
  ridge               least squares from the same 160 conditioning features to the
                      same chunk, fitted on the same training episodes: what a
                      linear model gets from the same input (--ridge)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from demo import load_policy  # noqa: E402
from model import ACT_DIM, ACT_HORIZON, OBS_HORIZON, STATE_DIM  # noqa: E402
from aloha import (DEFAULT_DATA, TASKS, load_task, train_episodes,  # noqa: E402
                   window_starts)

SETS = [("aloha_static_coffee", "left", 23),
        ("aloha_static_coffee", "right", 23),
        ("aloha_static_screw_driver", "left", 11)]


def windows(slug: str, arm: str, stride: int, data_dir: Path):
    """Held-out-episode windows: history (N,8,14) commanded arm first, chunk (N,16,7)."""
    st, ac, ep = load_task(slug, data_dir)
    seen = set(int(e) for e in train_episodes(slug, ep))
    held = [int(e) for e in np.unique(ep) if int(e) not in seen]
    s = window_starts(ep, held, stride)
    cs = (np.arange(STATE_DIM) if arm == "left"
          else np.concatenate([np.arange(7, 14), np.arange(0, 7)]))
    ca = np.arange(0, 7) if arm == "left" else np.arange(7, 14)
    hist = st[s[:, None] + np.arange(OBS_HORIZON)[None, :]][:, :, cs]
    chunk = ac[s[:, None] + np.arange(OBS_HORIZON, OBS_HORIZON + ACT_HORIZON)[None, :]][:, :, ca]
    tr = window_starts(ep, sorted(seen), stride)
    train_chunk = ac[tr[:, None] + np.arange(OBS_HORIZON, OBS_HORIZON + ACT_HORIZON)[None, :]][:, :, ca]
    return (torch.from_numpy(hist.astype(np.float32)),
            torch.from_numpy(chunk.astype(np.float32)),
            torch.from_numpy(train_chunk.astype(np.float32)), len(held))


def fit_ridge(norm, data_dir: Path, lam: float = 100.0, stride: int = 8):
    """Least squares from the conditioning to the normalised chunk, on the
    training episodes of all 15 tasks. Both arms, as in training."""
    XtX = torch.zeros(161, 161, dtype=torch.float64)
    XtY = torch.zeros(161, ACT_HORIZON * ACT_DIM, dtype=torch.float64)
    n = 0
    for slug in TASKS:
        st, ac, ep = load_task(slug, data_dir)
        s = window_starts(ep, train_episodes(slug, ep), stride)
        for arm in ("left", "right"):
            cs = (np.arange(STATE_DIM) if arm == "left"
                  else np.concatenate([np.arange(7, 14), np.arange(0, 7)]))
            ca = np.arange(0, 7) if arm == "left" else np.arange(7, 14)
            hist = torch.from_numpy(
                st[s[:, None] + np.arange(OBS_HORIZON)[None, :]][:, :, cs].astype(np.float32))
            chunk = torch.from_numpy(
                ac[s[:, None] + np.arange(OBS_HORIZON, OBS_HORIZON + ACT_HORIZON)[None, :]]
                [:, :, ca].astype(np.float32))
            X = torch.cat([norm.encode(hist).reshape(len(hist), -1),
                           torch.ones(len(hist), 1)], 1).double()
            ref = hist[:, -1, :ACT_DIM]
            Y = (((chunk - ref[:, None, :]) - norm.delta_mean)
                 / norm.delta_std).reshape(len(hist), -1).double()
            XtX += X.T @ X
            XtY += X.T @ Y
            n += len(hist)
    W = torch.linalg.solve(XtX + lam * torch.eye(161, dtype=torch.float64), XtY)
    print("  ridge fitted on %d training windows" % n)

    def predict(hist):
        F = torch.cat([norm.encode(hist).reshape(len(hist), -1),
                       torch.ones(len(hist), 1)], 1).double()
        p = (F @ W).reshape(-1, ACT_HORIZON, ACT_DIM).float()
        return hist[:, -1:, :ACT_DIM] + (p * norm.delta_std + norm.delta_mean)
    return predict


def match(pred, truth, n_pairs=6000, seed=3) -> float:
    """Is the generated chunk closer to this window's future than to another
    window's future? 0.500 is the chance line."""
    rs = np.random.RandomState(seed)
    P = pred.reshape(len(pred), -1).numpy()
    T = truth.reshape(len(truth), -1).numpy()
    i, j = rs.randint(0, len(P), n_pairs), rs.randint(0, len(P), n_pairs)
    k = i != j
    i, j = i[k], j[k]
    return float((((P[i] - T[i]) ** 2).mean(1) < ((P[i] - T[j]) ** 2).mean(1)).mean())


@torch.inference_mode()
def generate(model, norm, sched, hist, seed=0, batch=4096):
    out = []
    for i in range(0, len(hist), batch):
        h = hist[i:i + batch]
        g = torch.Generator().manual_seed(seed + i)
        x = sched.denoise_loop(model, norm.encode(h), (len(h), ACT_HORIZON, ACT_DIM),
                               generator=g)[-1]
        out.append(norm.decode(x, h))
    return torch.cat(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--draws", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="cap windows per set")
    ap.add_argument("--ridge", action="store_true",
                    help="also fit and score the linear baseline")
    args = ap.parse_args(argv)

    model, norm, sched = load_policy()
    ridge = fit_ridge(norm, args.data) if args.ridge else None
    for slug, arm, stride in SETS:
        hist, truth, train_chunk, n_eps = windows(slug, arm, stride, args.data)
        if args.limit:
            hist, truth = hist[:args.limit], truth[:args.limit]
        ref = hist[:, -1, :ACT_DIM]
        rate = hist[:, -1, :ACT_DIM] - hist[:, -2, :ACT_DIM]
        steps = torch.arange(1, ACT_HORIZON + 1, dtype=torch.float32)
        cands = [("diffusion policy (1 draw)", generate(model, norm, sched, hist))]
        if args.draws > 1:
            d = torch.stack([generate(model, norm, sched, hist, seed=1000 * k)
                             for k in range(args.draws)])
            cands.append(("diffusion policy (%d-draw mean)" % args.draws, d.mean(0)))
        cands += [
            ("hold last pose", ref[:, None, :].expand(-1, ACT_HORIZON, -1)),
            ("mean displacement",
             (ref[:, None, :] + norm.delta_mean).expand(-1, ACT_HORIZON, -1)),
            ("constant velocity", ref[:, None, :] + steps[None, :, None] * rate[:, None, :]),
            ("train-mean chunk", train_chunk.reshape(-1, ACT_DIM).mean(0)[None, None, :]
             .expand(len(hist), ACT_HORIZON, -1)),
            ("all-zeros", torch.zeros_like(truth)),
        ]
        if ridge is not None:
            cands.insert(-2, ("ridge on the same features", ridge(hist)))
        hold = dict(cands)["hold last pose"]
        hold_w = ((hold - truth) ** 2).mean((1, 2))
        print("\n%s, %s arm: %d windows from %d held-out episodes"
              % (slug.replace("aloha_static_", ""), arm, len(hist), n_eps))
        print("  %-32s %10s %10s %8s %10s" % ("", "MSE rad^2", "RMS deg", "match", "beats hold"))
        for name, p in cands:
            mse = float(((p - truth) ** 2).mean())
            win = float((((p - truth) ** 2).mean((1, 2)) < hold_w).float().mean())
            print("  %-32s %10.5f %10.2f %8.3f %9.1f%%"
                  % (name, mse, np.degrees(np.sqrt(mse)), match(p, truth), 100 * win))
    return 0


if __name__ == "__main__":
    sys.exit(main())
