# Copyright © 2026 Analog Devices, Inc.
"""TinierHAR: IMU activity classifier laptop demo.

Reads a 6-column IMU CSV (ax,ay,az,gx,gy,gz) at 50 Hz and prints the
activity called over its 2.56 s windows (50% overlap).

Usage:
    python demo.py                        # use ../input/walking.csv
    python demo.py path/to/imu.csv

Weights are committed (~60 KB). No first-run download.
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent
sys.path.insert(0, str(HERE))
from model import TinierHAR  # noqa: E402

WEIGHTS = MODEL_DIR / "weights" / "tinierhar.pth"
DEFAULT_INPUT = MODEL_DIR / "input" / "walking.csv"

SAMPLE_RATE = 50
WINDOW = 128         # 2.56 s
HOP = 64             # 1.28 s
NUM_CHANNELS = 6


@dataclass(frozen=True)
class Prediction:
    start_sec: float
    end_sec: float
    label: str
    confidence: float


def load_csv(path: Path) -> np.ndarray:
    rows = []
    with path.open() as f:
        reader = csv.reader(f)
        for r in reader:
            if not r:
                continue
            try:
                values = [float(x) for x in r]
            except ValueError:
                continue   # skip header
            if len(values) != NUM_CHANNELS:
                raise ValueError(f"expected 6 columns, got {len(values)}: {r}")
            rows.append(values)
    arr = np.asarray(rows, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != NUM_CHANNELS:
        raise ValueError(f"expected 6-col CSV, got shape {arr.shape}")
    return arr


def standardise(win: np.ndarray) -> np.ndarray:
    """Per-channel, per-window zero-mean unit-variance over a (C, T) window, as in training."""
    mu = win.mean(axis=-1, keepdims=True)
    sd = win.std(axis=-1, keepdims=True) + 1e-6
    return ((win - mu) / sd).astype(np.float32)


def prepare_input(stream: np.ndarray) -> np.ndarray:
    """A `(samples, 6)` stream to every network input it holds, `(n, 6, 128)`.

    Window at the trained hop, transpose to channel-major, standardise each
    window. A stream shorter than one window is zero-padded to one, matching the
    firmware's zero-filled ring buffer, and yields a single window.
    """
    s = np.asarray(stream, dtype=np.float32)
    if s.ndim != 2 or s.shape[1] != NUM_CHANNELS:
        raise ValueError(
            f"expected a (samples, {NUM_CHANNELS}) stream, got shape {s.shape}"
        )
    if s.shape[0] < WINDOW:
        s = np.pad(s, [(0, WINDOW - s.shape[0]), (0, 0)])
    return np.stack([
        standardise(s[i : i + WINDOW].T)
        for i in range(0, s.shape[0] - WINDOW + 1, HOP)
    ])


def load_model() -> tuple[TinierHAR, list[str]]:
    if not WEIGHTS.exists():
        raise FileNotFoundError(
            f"weights missing at {WEIGHTS}. They should be committed; reclone the repo."
        )
    ckpt = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    state = ckpt["model"]
    # Class count from the checkpoint head, class names from its vocabulary.
    num_classes = int(state["head.weight"].shape[0])
    names = ckpt.get("classes") or ckpt.get("labels")
    if not names:
        raise KeyError(
            f"{WEIGHTS.name} carries no 'classes'/'labels' vocabulary; refusing to "
            "guess activity names. Save the vocabulary with the checkpoint."
        )
    if len(names) != num_classes:
        raise ValueError(
            f"{WEIGHTS.name} lists {len(names)} class names but its head has "
            f"{num_classes} outputs"
        )
    classes = [str(c).lower() for c in names]
    model = TinierHAR(in_channels=NUM_CHANNELS, num_classes=num_classes)
    model.load_state_dict(state)
    model.eval()
    return model, classes


@torch.inference_mode()
def predict(
    stream: np.ndarray,
) -> tuple[list[Prediction], list[tuple[float, float, np.ndarray]], list[str]]:
    """Return (per-window predictions, full per-window probs, classes)."""
    model, classes = load_model()
    preds: list[Prediction] = []
    rich: list[tuple[float, float, np.ndarray]] = []
    windows = prepare_input(stream)
    for k in range(windows.shape[0]):
        start = k * HOP
        x = torch.from_numpy(windows[k : k + 1])
        logits = model(x)
        probs = torch.softmax(logits, dim=1).squeeze(0).numpy()
        idx = int(probs.argmax())
        s_sec = round(start / SAMPLE_RATE, 2)
        e_sec = round((start + WINDOW) / SAMPLE_RATE, 2)
        preds.append(
            Prediction(
                start_sec=s_sec,
                end_sec=e_sec,
                label=classes[idx],
                confidence=float(round(probs[idx], 3)),
            )
        )
        rich.append((s_sec, e_sec, probs))
    return preds, rich, classes


def majority(labels: list[str]) -> str:
    """The most frequent window label; ties go to the alphabetically first."""
    return max(sorted(set(labels)), key=labels.count)


def infer(input_path: Path | None = None) -> dict:
    """Classify every 2.56 s window of one recording.

    Returns `input` (path), `sample_rate`, `n_samples`, `classes` (head order),
    `predictions` (one Prediction per window) and `window_probs` ((start_sec,
    end_sec, class probabilities) per window).
    """
    input_path = Path(input_path or DEFAULT_INPUT)
    stream = load_csv(input_path)
    preds, rich, classes = predict(stream)
    return {
        "input": str(input_path),
        "sample_rate": SAMPLE_RATE,
        "n_samples": int(stream.shape[0]),
        "classes": classes,
        "predictions": preds,
        "window_probs": rich,
    }


def summarize(raw: dict) -> dict:
    """The short answer: per-window labels and the majority activity."""
    preds = raw["predictions"]
    return {
        "input": raw["input"],
        "sample_rate": raw["sample_rate"],
        "duration_sec": round(raw["n_samples"] / raw["sample_rate"], 3),
        "windows": [(p.start_sec, p.end_sec, p.label, p.confidence) for p in preds],
        "prediction": majority([p.label for p in preds]),
    }


def run(input_path: Path | None = None) -> dict:
    """Classify one recording and return the short answer."""
    return summarize(infer(input_path))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("input", nargs="?", default=str(DEFAULT_INPUT))
    args = parser.parse_args()
    r = run(Path(args.input))
    agree = [w[3] for w in r["windows"] if w[2] == r["prediction"]]
    print(f"input:   {Path(r['input']).name} ({r['duration_sec']} s at {r['sample_rate']} Hz)")
    print(f"answer:  {r['prediction']} ({len(agree)} of {len(r['windows'])} windows, "
          f"mean p {sum(agree) / len(agree):.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
