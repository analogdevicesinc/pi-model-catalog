# Copyright © 2026 Analog Devices, Inc.
"""The ALOHA static teleoperation sets: download, load, and the episode split.

Shared by `evaluate.py` and the training recipe, so both read the same
episodes and the same held-out half.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model import ACT_HORIZON, OBS_HORIZON  # noqa: E402

# The 15 static-ALOHA teleoperation sets, 516k frames of 50 Hz bimanual
# demonstration across 15 tasks.
TASKS = [
    "aloha_static_coffee", "aloha_static_screw_driver", "aloha_static_candy",
    "aloha_static_tape", "aloha_static_thread_velcro", "aloha_static_battery",
    "aloha_static_towel", "aloha_static_vinh_cup", "aloha_static_vinh_cup_left",
    "aloha_static_ziploc_slide", "aloha_static_coffee_new", "aloha_static_cups_open",
    "aloha_static_fork_pick_up", "aloha_static_pingpong_test", "aloha_static_pro_pencil",
]
# Tasks whose second half of episodes is held out for evaluation.
HELD_OUT = ("aloha_static_coffee", "aloha_static_screw_driver")
DEFAULT_DATA = Path.home() / ".cache/aloha_static"


def fetch(slug: str, data_dir: Path) -> Path:
    """The parquet file for one task, downloaded on first use."""
    target = data_dir / slug / "data/chunk-000/file-000.parquet"
    if not target.exists():
        from huggingface_hub import hf_hub_download
        hf_hub_download("lerobot/" + slug, "data/chunk-000/file-000.parquet",
                        repo_type="dataset", local_dir=str(data_dir / slug))
    return target


def load_task(slug: str, data_dir: Path):
    """(state (T,14), action (T,14), episode_index (T,)) for one task."""
    import pandas as pd
    df = pd.read_parquet(fetch(slug, data_dir),
                         columns=["episode_index", "observation.state", "action"])
    return (np.stack(df["observation.state"].values).astype(np.float32),
            np.stack(df["action"].values).astype(np.float32),
            df["episode_index"].values.astype(np.int64))


def train_episodes(slug: str, ep: np.ndarray) -> np.ndarray:
    """Episodes training may see. Half of an evaluated task, all of any other."""
    eps = np.unique(ep)
    return eps[:len(eps) // 2] if slug in HELD_OUT else eps


def window_starts(ep: np.ndarray, keep, stride: int = 1) -> np.ndarray:
    """Frame indices where a full 8-sample history + 16-step chunk fits inside
    one episode."""
    keep = {int(e) for e in keep}
    out = []
    for e in np.unique(ep):
        if int(e) not in keep:
            continue
        idx = np.flatnonzero(ep == e)
        for k in range(0, len(idx) - OBS_HORIZON - ACT_HORIZON, stride):
            out.append(idx[k])
    return np.asarray(out, dtype=np.int64)
