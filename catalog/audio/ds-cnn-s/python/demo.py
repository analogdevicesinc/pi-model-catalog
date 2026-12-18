"""DS-CNN Small -- keyword spotting, laptop demo.

Reads a 1 s WAV file, computes a 40-band log-mel spectrogram, and prints
the top-3 keyword predictions.

Usage:
    python demo.py                        # use ../input/real_yes.wav
    python demo.py path/to/audio.wav

Trained on the 12-class Speech Commands v2 subset; the accuracy on the
official test split, measured through the front end below, is in
../performance.yaml. Retrain for a different wake-word vocabulary before
production.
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
from model import DSCNNSmall  # noqa: E402

DEFAULT_INPUT = MODEL_DIR / "input" / "real_yes.wav"
WEIGHTS = MODEL_DIR / "weights" / "ds_cnn_s.pt"

# Log-mel front end shared with the firmware: (16000-512)//320+1 = 49 frames.
SAMPLE_RATE = 16000
N_MELS = 40
N_FFT = 512
HOP_LENGTH = 320  # 20 ms hop -> 49 frames for 1 s
FMIN = 0.0
FMAX = 8000.0     # sr / 2
LOG_EPS = 1e-8
NUM_CLASSES = 12


def load_labels() -> list[str]:
    """The class vocabulary, in head order, from the checkpoint."""
    if not WEIGHTS.exists():
        raise FileNotFoundError(f"missing checkpoint: {WEIGHTS}")
    ckpt = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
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
    """Load and validate 16 kHz mono."""
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        raise RuntimeError(f"expected {SAMPLE_RATE} Hz WAV, got {sr}")
    target = SAMPLE_RATE
    if len(audio) < target:
        audio = np.pad(audio, (0, target - len(audio)))
    else:
        audio = audio[:target]
    return audio


def compute_mel(audio: np.ndarray) -> torch.Tensor:
    """Compute a 40-band log-mel spectrogram, return (1, 1, 49, 40)."""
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
    log_mel = log_mel.unsqueeze(0).unsqueeze(0)  # (1, 1, T, n_mels)
    if log_mel.shape[2] > 49:
        log_mel = log_mel[:, :, :49, :]
    elif log_mel.shape[2] < 49:
        pad_n = 49 - log_mel.shape[2]
        log_mel = torch.nn.functional.pad(log_mel, (0, 0, 0, pad_n))
    return log_mel


@torch.inference_mode()
def predict(mel: torch.Tensor) -> tuple[list[tuple[str, float]], np.ndarray]:
    """Classify one log-mel input.

    Returns `(ranked, probs)`: (label, confidence) pairs, most likely first, and
    the softmax over the classes in head order.
    """
    model = DSCNNSmall(num_classes=NUM_CLASSES)
    if not WEIGHTS.exists():
        raise FileNotFoundError(f"missing checkpoint: {WEIGHTS}")
    ckpt = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state)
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

    Returns `input` (path), `sample_rate`, `audio` (the 1 s float32 waveform the
    model heard), `mel` (the (1, 1, 49, 40) log-mel input), `classes` (labels in
    head order), `probs` (softmax per class, head order) and `ranked`
    ((label, prob) pairs, most likely first).
    """
    if input_path is None:
        input_path = DEFAULT_INPUT
    audio = load_audio(input_path)
    mel = compute_mel(audio)
    ranked, probs = predict(mel)
    return {
        "input": input_path,
        "sample_rate": SAMPLE_RATE,
        "audio": audio,
        "mel": mel,
        "classes": list(CLASSES),
        "probs": probs,
        "ranked": ranked,
    }


def summarize(raw: dict) -> dict:
    """The short answer: top-1 keyword, its confidence and the top 3."""
    pred_label, pred_conf = raw["ranked"][0]
    return {
        "input": str(raw["input"]),
        "sample_rate": raw["sample_rate"],
        "duration_sec": round(len(raw["audio"]) / raw["sample_rate"], 3),
        "mel_shape": list(raw["mel"].shape),
        "classes": list(raw["classes"]),
        "prediction": pred_label,
        "confidence": float(round(pred_conf, 4)),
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
    print("top-3 keywords:")
    for label, conf in r["top3"]:
        print(f"  {label:16s} {conf:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
