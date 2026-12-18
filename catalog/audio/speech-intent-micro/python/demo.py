"""Speech-Intent-Micro: on-device intent recognition demo.

Reads a 1.6 s WAV, extracts 13-coefficient MFCCs, and fills three command
slots from one pass: an action, an object and a location. Each slot is a
closed set of Google Speech Commands v2 words, thirteen words in total, so
the model chooses one of four, one of five and one of four rather than
transcribing what was said.

A closed set has no way to say "nothing was said", so the model only runs once
`speech_gate` finds speech in the window; otherwise the demo prints "no
command detected", as the firmware does at the same threshold.

Usage:
    python demo.py                        # use ../input/command.wav
    python demo.py path/to/audio.wav
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent
sys.path.insert(0, str(HERE))
import speech_gate  # noqa: E402
from features import log_mel_power  # noqa: E402
from model import SpeechIntentMicro  # noqa: E402

WEIGHTS = MODEL_DIR / "weights" / "speech_intent_micro.pt"
DEFAULT_INPUT = MODEL_DIR / "input" / "command.wav"

# MFCC front end: orthonormal DCT-II of the natural-log Slaney mel spectrogram
# (power-of-two n_fft, no centering), the same feature arm/ computes. The audio
# is cropped or zero-padded to MFCC_WINDOW samples, N_FRAMES frames.
SAMPLE_RATE = 16000
N_FFT = 512
HOP = 512
N_MELS = 40
N_MFCC = 13
N_FRAMES = 50
FMIN = 0.0
FMAX = 8000.0
LOG_EPS = 1e-10
MFCC_WINDOW = N_FFT + (N_FRAMES - 1) * HOP

ACTION_LABELS = ["on", "off", "up", "down"]
OBJECT_LABELS = ["bed", "bird", "cat", "dog", "house"]
LOCATION_LABELS = ["left", "right", "forward", "backward"]

# The whole vocabulary, in slot order: thirteen Speech Commands v2 words.
SLOTS = ("action", "object", "location")
VOCABULARY = {
    "action": ACTION_LABELS,
    "object": OBJECT_LABELS,
    "location": LOCATION_LABELS,
}
VOCABULARY_SOURCE = "Google Speech Commands v2 single-word recordings"

def _ortho_dct2(n_out: int, n_in: int) -> np.ndarray:
    """Orthonormal DCT-II matrix (n_out, n_in)."""
    k = np.arange(n_out)[:, None]
    n = np.arange(n_in)[None, :]
    d = np.cos(np.pi * (2 * n + 1) * k / (2 * n_in)) * np.sqrt(2.0 / n_in)
    d[0, :] *= 1.0 / np.sqrt(2.0)
    return d.astype(np.float32)


_DCT = _ortho_dct2(N_MFCC, N_MELS)


def load_audio(path: Path) -> np.ndarray:
    """Load a WAV file and return float32 samples."""
    import soundfile as sf
    audio, sr = sf.read(str(path), dtype="float32")
    if audio.ndim > 1:
        audio = audio[:, 0]
    if sr != SAMPLE_RATE:
        ratio = SAMPLE_RATE / sr
        n_out = int(len(audio) * ratio)
        indices = np.linspace(0, len(audio) - 1, n_out)
        audio = np.interp(indices, np.arange(len(audio)), audio).astype(
            np.float32
        )
    return audio


def extract_mfcc(audio: np.ndarray) -> np.ndarray:
    """Compute 13-coefficient MFCCs: orthonormal DCT-II of the log mel spectrogram.

    Returns ``(N_MFCC, N_FRAMES)``, the model's ``(1, 1, 13, 50)`` input layout.
    """
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    if len(audio) >= MFCC_WINDOW:
        w = audio[:MFCC_WINDOW]
    else:
        w = np.concatenate(
            [audio, np.zeros(MFCC_WINDOW - len(audio), dtype=np.float32)]
        )
    lm = log_mel_power(torch.from_numpy(w), sr=SAMPLE_RATE, n_fft=N_FFT, hop=HOP,
                       n_mels=N_MELS, fmin=FMIN, fmax=FMAX,
                       eps=LOG_EPS).numpy().astype(np.float32)   # (N_FRAMES, N_MELS)
    mfcc = lm @ _DCT.T                          # (N_FRAMES, N_MFCC)
    return mfcc.T.astype(np.float32)            # (N_MFCC, N_FRAMES)


def load_model() -> SpeechIntentMicro:
    if not WEIGHTS.exists():
        raise FileNotFoundError(
            f"weights not found: {WEIGHTS}"
        )
    ckpt = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    state = ckpt["model"] if "model" in ckpt else ckpt
    model = SpeechIntentMicro(
        n_mfcc=N_MFCC,
        n_frames=N_FRAMES,
        n_actions=len(ACTION_LABELS),
        n_objects=len(OBJECT_LABELS),
        n_locations=len(LOCATION_LABELS),
    )
    model.load_state_dict(state)
    model.eval()
    return model


@torch.inference_mode()
def predict(mfcc: np.ndarray) -> dict:
    """One forward pass. The chosen word and its probability for each slot.

    ``probs`` carries the three full distributions, keyed by slot name, so a
    caller that wants the runner-up or the spread does not run the model twice.
    """
    model = load_model()
    x = torch.from_numpy(mfcc.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    probs = {
        slot: torch.softmax(head, dim=1).squeeze(0).numpy()
        for slot, head in zip(SLOTS, model(x))
    }
    out: dict = {"probs": probs}
    for slot in SLOTS:
        idx = int(probs[slot].argmax())
        out[slot] = VOCABULARY[slot][idx]
        out[f"{slot}_confidence"] = round(float(probs[slot][idx]), 4)
    return out


def infer(input_path: Path | None = None) -> dict:
    """Gate a clip for speech and, when it passes, read the command.

    Returns `input` (path), `vocabulary` (the words of each slot),
    `modulation` (the gate's syllable-rate modulation), `detected` (gate
    decision), and when detected `mfcc` (the model input) and `prediction`
    (per slot the word, its probability and `probs`, the three full
    distributions); both are None otherwise.
    """
    if input_path is None:
        input_path = DEFAULT_INPUT
    audio = load_audio(input_path)

    # Speech-presence gate ahead of the model, as in arm/pre_post.c.
    modulation = speech_gate.modulation(audio)
    detected = modulation >= speech_gate.THRESHOLD
    mfcc = prediction = None
    if detected:
        mfcc = extract_mfcc(audio)
        prediction = predict(mfcc)
    return {"input": str(input_path), "vocabulary": VOCABULARY, "modulation": modulation,
            "detected": detected, "mfcc": mfcc, "prediction": prediction}


def summarize(raw: dict) -> dict:
    """The gate decision and, when speech was found, the three slots and the triple."""
    result: dict = {
        "detected": raw["detected"],
        "speech_modulation": round(float(raw["modulation"]), 4),
        "speech_threshold": speech_gate.THRESHOLD,
        "input": raw["input"],
        "sample_rate": SAMPLE_RATE,
        "window_sec": round(MFCC_WINDOW / SAMPLE_RATE, 2),
        "mfcc_shape": [N_MFCC, N_FRAMES],
        "vocabulary": {slot: list(VOCABULARY[slot]) for slot in SLOTS},
        "vocabulary_size": sum(len(v) for v in VOCABULARY.values()),
        "vocabulary_source": VOCABULARY_SOURCE,
    }
    if raw["detected"]:
        result.update({k: v for k, v in raw["prediction"].items() if k != "probs"})
        result["mfcc_shape"] = list(raw["mfcc"].shape)
        result["predicted_triple"] = " ".join(result[slot] for slot in SLOTS)
        result["event"] = result["predicted_triple"]
    return result


def run(input_path: Path | None = None) -> dict:
    """Read the command in one clip and return the short answer."""
    return summarize(infer(input_path))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("input", nargs="?", default=str(DEFAULT_INPUT))
    args = parser.parse_args()
    r = run(Path(args.input))
    print(f"input:    {Path(r['input']).name}")
    print(f"speech:   {'present' if r['detected'] else 'absent'} "
          f"(modulation {r['speech_modulation']:.2f}, threshold {r['speech_threshold']:.2f})")
    if not r["detected"]:
        print("decision: no command detected")
        return 0
    for slot in SLOTS:
        print(f"{slot + ':':<10}{r[slot]} (p={r[f'{slot}_confidence']:.3f})")
    print(f"command:  {r['predicted_triple']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
