"""EfficientAT MN04 -- 527-class AudioSet tagger, laptop demo.

Reads a WAV file, computes a 128-band mel spectrogram, and prints the
top-5 AudioSet tags with confidence scores. Loads the real upstream
``mn04_as_mAP_432.pt`` checkpoint (mAP 0.432 on AudioSet eval).

Usage:
    python demo.py                        # use ../input/event_dog.wav
    python demo.py path/to/audio.wav
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent
sys.path.insert(0, str(HERE))
import features  # noqa: E402
from model import EfficientATMN04  # noqa: E402

DEFAULT_INPUT = MODEL_DIR / "input" / "event_dog.wav"

WEIGHTS = MODEL_DIR / "weights" / "mn04_as_mAP_432.pt"
LABELS = MODEL_DIR / "weights" / "audioset_labels.csv"

SAMPLE_RATE = features.SAMPLE_RATE  # EfficientAT internal rate.
N_MELS = features.N_MELS
N_FFT = features.N_FFT
WIN_LENGTH = features.WIN_LENGTH
HOP_LENGTH = features.HOP_LENGTH  # 10 ms at 32 kHz
FMIN = features.FMIN
FMAX = features.FMAX
NUM_CLASSES = 527
LOG_EPS = features.LOG_EPS
# Upstream "fast normalization" of the log-mel, (x + 4.5) / 5: the checkpoint
# was trained on normalised features.
MEL_NORM_OFFSET = features.MEL_OFFSET
MEL_NORM_SCALE = features.MEL_SCALE


def _load_labels() -> list[str]:
    if not LABELS.exists():
        return [f"class_{i}" for i in range(NUM_CLASSES)]
    out: list[str] = [""] * NUM_CLASSES
    with LABELS.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            idx = int(row["index"])
            if 0 <= idx < NUM_CLASSES:
                out[idx] = row["display_name"]
    return out


def load_audio(path: Path) -> np.ndarray:
    """Load audio as 32 kHz mono float32 (band-limited resampling when the file is at another rate)."""
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    return features.resample(audio, sr, SAMPLE_RATE)


def compute_mel(audio: np.ndarray) -> torch.Tensor:
    """128-band normalised log-mel spectrogram, shape (1, 1, 128, T), as arm/pre_post.c computes it.

    T = 1 + (len(audio) - 1) // 320: 200 frames for a 2 s window."""
    mel = features.logmel(torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)))
    return mel.unsqueeze(0).unsqueeze(0)  # (1, 1, n_mels, T)


@torch.inference_mode()
def predict(mel: torch.Tensor, top_k: int = 5) -> tuple[list[tuple[str, float]], np.ndarray, list[str]]:
    """Run inference and return top-k pairs + raw scores + label list."""
    labels = _load_labels()
    model = EfficientATMN04(num_classes=NUM_CLASSES, width_mult=0.4)
    if not WEIGHTS.exists():
        raise FileNotFoundError(f"missing checkpoint: {WEIGHTS}")
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    out = model(mel)
    logits = out[0] if isinstance(out, tuple) else out
    scores = torch.sigmoid(logits).squeeze(0).numpy()
    top_indices = scores.argsort()[::-1][:top_k]
    pairs = [
        (labels[int(i)] or f"class_{int(i)}", float(scores[i]))
        for i in top_indices
    ]
    return pairs, scores, labels


def infer(input_path: Path | None = None) -> dict:
    """Tag one clip.

    Returns `input` (path), `sample_rate`, `audio` (the 32 kHz float32 waveform),
    `mel` (the (1, 1, 128, T) network input), `labels` (AudioSet names in head
    order), `scores` (sigmoid per class, head order) and `top5` ((label, score)
    pairs, highest first).
    """
    if input_path is None:
        input_path = DEFAULT_INPUT
    audio = load_audio(input_path)
    mel = compute_mel(audio)
    tags, scores, labels = predict(mel, top_k=5)
    return {
        "input": input_path,
        "sample_rate": SAMPLE_RATE,
        "audio": audio,
        "mel": mel,
        "labels": labels,
        "scores": scores,
        "top5": tags,
    }


def summarize(raw: dict) -> dict:
    """The short answer: clip length, mel shape and the top-5 tags."""
    return {
        "input": str(raw["input"]),
        "sample_rate": raw["sample_rate"],
        "duration_sec": round(len(raw["audio"]) / raw["sample_rate"], 3),
        "mel_shape": list(raw["mel"].shape),
        "top5": raw["top5"],
    }


def run(input_path: Path | None = None) -> dict:
    """Tag one clip and return the short answer."""
    return summarize(infer(input_path))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("input", nargs="?", default=str(DEFAULT_INPUT))
    args = parser.parse_args()
    r = run(Path(args.input))
    print(f"input:        {Path(r['input']).name}")
    print(f"sample_rate:  {r['sample_rate']} Hz (internal)")
    print(f"duration:     {r['duration_sec']} s")
    print(f"mel shape:    {r['mel_shape']}")
    print("top-5 AudioSet tags:")
    for label, conf in r["top5"]:
        print(f"  {label:40s} {conf:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
