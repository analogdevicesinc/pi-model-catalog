"""MatchboxNet -- keyword spotting, laptop demo.

Reads a 1 s WAV file, computes a 64-band mel spectrogram, and prints the
top-3 keyword predictions.

Usage:
    python demo.py                        # use ../input/real_yes.wav
    python demo.py path/to/audio.wav

Weights are trained on Google Speech Commands v2 (12-class subset, 64-band
mel front end): test accuracy 0.9599 on the official test split, measured
through the front end below. Demo-grade, not production-validated.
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
from model import MatchboxNet  # noqa: E402

DEFAULT_INPUT = MODEL_DIR / "input" / "real_yes.wav"

WEIGHTS = MODEL_DIR / "weights" / "matchboxnet_3x1x64.pt"

SAMPLE_RATE = 16000
# 64-band log-mel front end, the same one the firmware computes.
N_MELS = 64
# n_fft is a power of two for the device FFT.
N_FFT = 512
HOP_LENGTH = 320  # 20 ms hop
FMIN = 0.0
FMAX = 8000.0
LOG_EPS = 1e-10
# Model input width; 1 s yields 49 real frames, the rest is the log(eps) floor.
N_FRAMES = 128


def load_vocabulary() -> list[str]:
    ckpt = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    names = ckpt.get("classes") if isinstance(ckpt, dict) else None
    if not names:
        raise RuntimeError(f"{WEIGHTS.name} carries no 'classes' key")
    return [str(n) for n in names]


CLASSES = load_vocabulary()
NUM_CLASSES = len(CLASSES)


def load_audio(path: Path) -> np.ndarray:
    """Load and validate 16 kHz mono."""
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        raise RuntimeError(f"expected {SAMPLE_RATE} Hz WAV, got {sr}")
    # Pad or trim to 1 second.
    target = SAMPLE_RATE
    if len(audio) < target:
        audio = np.pad(audio, (0, target - len(audio)))
    else:
        audio = audio[:target]
    return audio


def compute_mel(audio: np.ndarray) -> torch.Tensor:
    """64-band log-mel spectrogram, shape (1, N_MELS, N_FRAMES), padded with log(eps)
    as arm/pre_post.c pre-fills its buffer."""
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
    mel = mel.transpose(0, 1).unsqueeze(0)  # (1, n_mels, T)
    n_real = mel.shape[2]
    if n_real < N_FRAMES:
        floor_val = float(np.log(LOG_EPS))
        mel = torch.nn.functional.pad(
            mel, (0, N_FRAMES - n_real), mode="constant", value=floor_val)
    return mel[:, :, :N_FRAMES]


@torch.inference_mode()
def predict(mel: torch.Tensor) -> tuple[list[tuple[str, float]], np.ndarray]:
    """Return (ranked (label, confidence) pairs, full probability vector)."""
    model = MatchboxNet(n_mels=N_MELS, num_classes=NUM_CLASSES)
    if not WEIGHTS.exists():
        raise FileNotFoundError(f"missing checkpoint: {WEIGHTS}")
    ckpt = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    sd = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    head_out = int(sd["head.weight"].shape[0])
    if head_out != NUM_CLASSES:
        raise RuntimeError(
            f"{WEIGHTS.name} has a {head_out}-way head but carries "
            f"{NUM_CLASSES} class names")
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
    """Classify one 1 s clip.

    Returns `input` (path), `audio` (the 1 s of samples scored), `mel` (the
    model input), `ranked` ((label, probability) pairs, best first) and `probs`
    (one probability per class, in `CLASSES` order).
    """
    if input_path is None:
        input_path = DEFAULT_INPUT
    audio = load_audio(input_path)
    mel = compute_mel(audio)
    ranked, probs = predict(mel)
    return {"input": str(input_path), "audio": audio, "mel": mel,
            "ranked": ranked, "probs": probs, "classes": list(CLASSES)}


def summarize(raw: dict) -> dict:
    """The short answer: the top keyword, its confidence and the top 3."""
    ranked = raw["ranked"]
    pred_label, pred_conf = ranked[0]
    return {
        "input": raw["input"],
        "sample_rate": SAMPLE_RATE,
        "duration_sec": round(len(raw["audio"]) / SAMPLE_RATE, 3),
        "mel_shape": list(raw["mel"].shape),
        "classes": raw["classes"],
        "prediction": pred_label,
        "confidence": float(round(pred_conf, 4)),
        "top3": ranked[:3],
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
    print("top-3 keywords:")
    for label, conf in r["top3"]:
        print(f"  {label:16s} {conf:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
