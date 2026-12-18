# Copyright © 2026 Analog Devices, Inc.
"""Pitch-CNN: pitch estimation at 16 kHz.

Reads a mono audio clip and estimates the fundamental frequency every 10 ms
with CREPE-tiny (weights in `weights/pitch_cnn.pth`), then prints
the median over the voiced frames.

Usage:
    python demo.py                          # use ../input/pitch_tone.wav
    python demo.py path/to/audio.wav
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent
sys.path.insert(0, str(HERE))

from model import (  # noqa: E402
    HOP,
    SAMPLE_RATE,
    VOICED_THRESHOLD,
    WEIGHTS,
    WINDOW,
    estimate,
    load_model,
    preprocess,
    read_clip,
)

DEFAULT_INPUT = MODEL_DIR / "input" / "pitch_tone.wav"

__all__ = ["WEIGHTS", "load_model", "preprocess", "predict", "infer", "summarize", "run", "main"]


def predict(audio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (per-frame F0 in Hz, per-frame confidence)."""
    return estimate(np.asarray(audio, dtype=np.float32))


def infer(input_path: Path | None = None) -> dict:
    """Track the pitch of one clip.

    Returns `input` (path), `sample_rate`, `hop_samples` (frame step),
    `pitch_hz` and `confidence` (one value per frame) and `voiced_threshold`
    (the confidence a frame needs to count as voiced).
    """
    if input_path is None:
        input_path = DEFAULT_INPUT
    pitch_hz, confidence = predict(read_clip(Path(input_path)))
    return {
        "input": input_path,
        "sample_rate": SAMPLE_RATE,
        "hop_samples": HOP,
        "pitch_hz": pitch_hz,
        "confidence": confidence,
        "voiced_threshold": VOICED_THRESHOLD,
    }


def summarize(raw: dict) -> dict:
    """The short answer: median pitch over the voiced frames and the frame counts."""
    pitch_hz = raw["pitch_hz"]
    voiced = raw["confidence"] >= raw["voiced_threshold"]
    median_pitch = float(np.median(pitch_hz[voiced])) if voiced.any() else 0.0
    return {
        "input": str(raw["input"]),
        "sample_rate": raw["sample_rate"],
        "window_samples": WINDOW,
        "hop_samples": raw["hop_samples"],
        "voiced_threshold": raw["voiced_threshold"],
        "estimated_pitch_hz": round(median_pitch, 2),
        "voiced_frames": int(voiced.sum()),
        "n_frames": int(len(pitch_hz)),
    }


def run(input_path: Path | None = None) -> dict:
    """Track the pitch of one clip and return the short answer."""
    return summarize(infer(input_path))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("input", nargs="?", default=str(DEFAULT_INPUT))
    args = parser.parse_args()
    r = run(Path(args.input))
    print(f"input:            {Path(r['input']).name}")
    print(f"voiced frames:    {r['voiced_frames']} of {r['n_frames']} (10 ms hop)")
    print(f"estimated pitch:  {r['estimated_pitch_hz']:.2f} Hz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
