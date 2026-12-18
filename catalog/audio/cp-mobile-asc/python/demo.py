# Copyright © 2026 Analog Devices, Inc.
"""CP-Mobile ASC -- environmental sound classification, laptop demo.

Reads a WAV file, computes a 256-band log-mel spectrogram over its first
second, and prints the top-3 of 30 everyday sound classes (animals, nature,
water, human sounds, household, alarms and vehicles).

Usage:
    python demo.py                        # use ../input/dog.wav
    python demo.py path/to/audio.wav
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent
sys.path.insert(0, str(HERE))
from features import mel_spec  # noqa: E402
from model import CPMobileASC  # noqa: E402

DEFAULT_INPUT = MODEL_DIR / "input" / "dog.wav"

SAMPLE_RATE = 16000
N_MELS = 256
N_FFT = 2048
HOP_LENGTH = 160  # 10 ms hop
N_FRAMES = 100  # columns the model consumes
FMIN = 0.0
FMAX = 8000.0
LOG_EPS = 1e-10

WEIGHTS = MODEL_DIR / "weights" / "cp-mobile-asc.pt"


def load_labels() -> list[str]:
    """The class vocabulary, in head order, from the shipped checkpoint.

    The head is built this wide, so a label list that does not match the
    checkpoint's head fails the strict state-dict load in `predict`.
    """
    if not WEIGHTS.exists():
        raise FileNotFoundError(f"missing checkpoint: {WEIGHTS}")
    ckpt = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    labels = ckpt.get("labels") if isinstance(ckpt, dict) else None
    if not labels:
        raise KeyError(f"{WEIGHTS} has no 'labels' entry; cannot name the outputs")
    return [str(x) for x in labels]


CLASSES = load_labels()
NUM_CLASSES = len(CLASSES)  # 30 for the shipped checkpoint


def load_audio(path: Path) -> np.ndarray:
    """Load and resample to 16 kHz mono."""
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        raise RuntimeError(f"expected {SAMPLE_RATE} Hz WAV, got {sr}")
    return audio


def compute_mel(audio: np.ndarray) -> torch.Tensor:
    """256-band log-mel spectrogram, shape (1, 1, 256, 100), as arm/pre_post.c computes it.

    1 s of audio fills 88 of the 100 columns; the rest sit at the empty-energy
    floor log(eps), as on the device. Longer audio is cropped to 100 columns.
    """
    x = torch.from_numpy(audio)
    mel = mel_spec(
        x,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop=HOP_LENGTH,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
        eps=LOG_EPS,
    )  # (n_frames, n_mels)
    mel = mel.transpose(0, 1)  # (n_mels, n_frames)
    n = mel.shape[1]
    if n < N_FRAMES:
        pad = torch.full((N_MELS, N_FRAMES - n), float(np.log(LOG_EPS)))
        mel = torch.cat([mel, pad], dim=1)
    else:
        mel = mel[:, :N_FRAMES]
    return mel.unsqueeze(0).unsqueeze(0)  # (1, 1, n_mels, 100)


@torch.inference_mode()
def predict(mel: torch.Tensor) -> tuple[list[tuple[str, float]], np.ndarray]:
    """Run inference and return sorted pairs + raw probability vector."""
    model = CPMobileASC(num_classes=NUM_CLASSES)
    ckpt = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    sd = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(sd)
    model.eval()
    logits = model(mel)
    probs = torch.softmax(logits, dim=1).squeeze(0).numpy()
    ranked = sorted(
        [(CLASSES[i], float(probs[i])) for i in range(NUM_CLASSES)],
        key=lambda x: x[1],
        reverse=True,
    )
    return ranked, probs


def infer(input_path: Path | None = None) -> dict:
    """Classify one clip.

    Returns `input` (path), `sample_rate`, `n_samples`, `mel_shape`, `classes`
    (head order), `probs` (softmax over them) and `ranked` ((label, prob) pairs,
    most likely first).
    """
    input_path = Path(input_path or DEFAULT_INPUT)
    audio = load_audio(input_path)
    mel = compute_mel(audio)
    ranked, probs = predict(mel)
    return {
        "input": str(input_path),
        "sample_rate": SAMPLE_RATE,
        "n_samples": len(audio),
        "mel_shape": list(mel.shape),
        "classes": CLASSES,
        "probs": probs,
        "ranked": ranked,
    }


def summarize(raw: dict) -> dict:
    """The short answer: input, duration, feature shape and the top three classes."""
    return {
        "input": raw["input"],
        "sample_rate": raw["sample_rate"],
        "duration_sec": round(raw["n_samples"] / raw["sample_rate"], 3),
        "mel_shape": list(raw["mel_shape"]),
        "top3": raw["ranked"][:3],
    }


def run(input_path: Path | None = None) -> dict:
    """Classify one clip and return the short answer."""
    return summarize(infer(input_path))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("input", nargs="?", default=str(DEFAULT_INPUT))
    args = parser.parse_args()
    r = run(Path(args.input))
    print(f"input:        {Path(r['input']).name}")
    print(f"sample_rate:  {r['sample_rate']} Hz")
    print(f"duration:     {r['duration_sec']} s")
    print(f"mel shape:    {r['mel_shape']}")
    print("top-3 sounds:")
    for label, conf in r["top3"]:
        print(f"  {label:24s} {conf:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
