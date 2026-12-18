# Copyright © 2026 Analog Devices, Inc.
"""L2CS-Gaze: gaze-angle regressor laptop demo.

Loads a face crop (or full face image) and prints estimated pitch and yaw in
degrees. Model is a compact L2CS-shaped regressor (~65K params) trained on
synthetic gaze-direction cues; see README.md for why this is not the
upstream L2CSNet-Gaze360 checkpoint.

The bundled samples are renders from the trainer's own generator whose true
angles are in their filenames, so the printed numbers can be checked.

Usage:
    python demo.py                     # ../input/synth_gaze_p+00_y-45.png
    python demo.py ../input/synth_gaze_p+00_y+45.png
    python demo.py path/to/face.jpg

Weights are committed. No first-run download.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent
sys.path.insert(0, str(HERE))
from model import L2CSGaze  # noqa: E402

WEIGHTS = MODEL_DIR / "weights" / "l2cs_gaze_synth.pth"
# A 224x224 render whose true angles are in its filename.
DEFAULT_INPUT = MODEL_DIR / "input" / "synth_gaze_p+00_y-45.png"
IMG_SIZE = 224


def preprocess(img_path: Path) -> torch.Tensor:
    try:
        img = Image.open(img_path)
    except Exception as exc:
        # input/ also holds a JSON label sidecar; say so rather than raise a
        # bare UnidentifiedImageError.
        raise ValueError(
            f"{img_path.name} is not an image. This demo takes one face frame:\n"
            f"  python demo.py ../input/synth_gaze_p+00_y-45.png"
        ) from exc
    img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = arr.transpose(2, 0, 1)  # CHW
    mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)
    arr = (arr - mean) / std
    return torch.from_numpy(arr.astype(np.float32)).unsqueeze(0)


def load_model() -> L2CSGaze:
    if not WEIGHTS.exists():
        raise FileNotFoundError(
            f"weights missing at {WEIGHTS}. Run `git lfs pull`"
        )
    ckpt = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    model = L2CSGaze()
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


@torch.inference_mode()
def infer(input_path: Path | None = None) -> dict:
    """Estimate gaze on one face frame.

    Returns `input` (path) and `pitch_deg`, `yaw_deg` (the regressor's two
    outputs, unrounded, in degrees).
    """
    if input_path is None:
        input_path = DEFAULT_INPUT
    x = preprocess(input_path)
    y = load_model()(x).squeeze(0).numpy()
    return {"input": str(input_path), "pitch_deg": float(y[0]), "yaw_deg": float(y[1])}


def summarize(raw: dict) -> dict:
    """The short answer: pitch and yaw in degrees."""
    return {
        "input": raw["input"],
        "pitch_deg": round(raw["pitch_deg"], 3),
        "yaw_deg": round(raw["yaw_deg"], 3),
    }


def run(input_path: Path | None = None) -> dict:
    """Estimate gaze on one face frame and return pitch and yaw in degrees."""
    return summarize(infer(input_path))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("input", nargs="?", default=str(DEFAULT_INPUT))
    args = parser.parse_args()
    try:
        r = run(Path(args.input))
    except ValueError as exc:
        # Keep the command line's one-line error; run() itself stays library
        # safe by raising rather than exiting.
        raise SystemExit(str(exc)) from exc
    print(f"input:      {Path(r['input']).name}")
    print(f"pitch_deg:  {r['pitch_deg']:+.2f}")
    print(f"yaw_deg:    {r['yaw_deg']:+.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
