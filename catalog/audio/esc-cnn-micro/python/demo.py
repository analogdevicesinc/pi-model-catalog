# Copyright © 2026 Analog Devices, Inc.
"""ESC-CNN-Micro -- environmental sound classifier, laptop demo.

Reads a WAV file, computes a 30-band log-mel spectrogram, and prints the
top-3 predicted classes from the 30 everyday sound classes the head carries.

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
from model import ESCCNN  # noqa: E402

DEFAULT_INPUT = MODEL_DIR / "input" / "dog.wav"

WEIGHTS = MODEL_DIR / "weights" / "esc_cnn_micro.pt"

# Log-mel front end shared with the firmware (Slaney mel, periodic Hann, no
# centering). 1 s gives 38 frames, padded to the model's 40.
SAMPLE_RATE = 16000
N_MELS = 30
N_FFT = 1024
HOP_LENGTH = 400  # 25 ms hop -> 38 frames for 1 s, padded to 40
FMIN = 0.0
FMAX = 8000.0     # sr / 2
LOG_EPS = 1e-8
N_FRAMES = 40
NUM_CLASSES = 30


def load_labels() -> list[str]:
    """The class vocabulary, in head order, from the shipped checkpoint.

    weights_only=False: the checkpoint also stores a numpy scalar.
    """
    if not WEIGHTS.exists():
        raise FileNotFoundError(f"missing checkpoint: {WEIGHTS}")
    ckpt = torch.load(str(WEIGHTS), map_location="cpu", weights_only=False)
    labels = ckpt.get("labels") if isinstance(ckpt, dict) else None
    if not labels:
        raise KeyError(f"{WEIGHTS} has no 'labels' entry; cannot name the outputs")
    if len(labels) != NUM_CLASSES:
        raise ValueError(
            f"{WEIGHTS} has {len(labels)} labels, model head has {NUM_CLASSES}"
        )
    return [str(x) for x in labels]


CLASSES = load_labels()


def load_audio(path: Path) -> np.ndarray:
    """Load and validate 16 kHz mono. Trim or pad to 1 s."""
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        raise RuntimeError(f"expected {SAMPLE_RATE} Hz WAV, got {sr}")
    target = SAMPLE_RATE
    if len(audio) < target:
        audio = np.pad(audio, (0, target - len(audio)))
    elif len(audio) > target:
        audio = audio[:target]
    return audio


def compute_mel(audio: np.ndarray) -> torch.Tensor:
    """Compute a 30-band log-mel spectrogram, return (1, 1, 30, 40)."""
    waveform = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
    log_mel = mel_spec(
        waveform,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop=HOP_LENGTH,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
        eps=LOG_EPS,
    )
    # (T, n_mels) -> (n_mels, T) so the layout is mel-major (1, 1, 30, T).
    log_mel = log_mel.transpose(0, 1)
    log_mel = log_mel.unsqueeze(0).unsqueeze(0)  # (1, 1, n_mels, T)
    # Trim or pad to N_FRAMES along the time axis.
    if log_mel.shape[3] > N_FRAMES:
        log_mel = log_mel[:, :, :, :N_FRAMES]
    elif log_mel.shape[3] < N_FRAMES:
        pad_n = N_FRAMES - log_mel.shape[3]
        log_mel = torch.nn.functional.pad(log_mel, (0, pad_n))
    return log_mel  # (1, 1, n_mels, N_FRAMES)


def _load_model() -> ESCCNN:
    model = ESCCNN(num_classes=NUM_CLASSES)
    ckpt = torch.load(str(WEIGHTS), map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        if "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
            state = ckpt["state_dict"]
        elif "model" in ckpt and isinstance(ckpt["model"], dict):
            state = ckpt["model"]
        else:
            state = ckpt
    else:
        state = ckpt
    model.load_state_dict(state)
    model.eval()
    return model


@torch.inference_mode()
def predict(mel: torch.Tensor) -> tuple[list[tuple[str, float]], np.ndarray]:
    """Run inference and return sorted pairs + raw probability vector."""
    model = _load_model()
    logits = model(mel)
    probs = torch.softmax(logits, dim=1).squeeze(0).numpy()
    ranked = sorted(
        [(CLASSES[i], float(probs[i])) for i in range(NUM_CLASSES)],
        key=lambda x: x[1],
        reverse=True,
    )
    return ranked, probs


def infer(input_path: Path | None = None) -> dict:
    """Classify the first second of one clip.

    Returns `input` (the wav path), `n_samples` (after trimming or padding to
    1 s), `mel` (the (1, 1, 30, 40) log-mel the network read), `ranked`
    ((label, probability) pairs, highest first), `probs` (the softmax in head
    order) and `classes` (the head order).
    """
    if input_path is None:
        input_path = DEFAULT_INPUT
    audio = load_audio(input_path)
    mel = compute_mel(audio)
    ranked, probs = predict(mel)
    return {
        "input": input_path,
        "n_samples": len(audio),
        "mel": mel,
        "ranked": ranked,
        "probs": probs,
        "classes": CLASSES,
    }


def summarize(raw: dict) -> dict:
    """The short answer: clip facts, the mel shape and the top three classes."""
    return {
        "input": str(raw["input"]),
        "sample_rate": SAMPLE_RATE,
        "duration_sec": round(raw["n_samples"] / SAMPLE_RATE, 3),
        "mel_shape": list(raw["mel"].shape),
        "top3": raw["ranked"][:3],
    }


def run(input_path: Path | None = None) -> dict:
    """The top three classes for one clip as a JSON-ready dict."""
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
    print("top-3 sound classes:")
    for label, conf in r["top3"]:
        print(f"  {label:24s} {conf:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
