"""NSNet2: noise suppression at 16 kHz.

Loads a noisy WAV, runs the GRU spectral-mask model on STFT magnitudes
(n_fft 512, hop 160, periodic Hann, 257 bins), applies the mask to the
complex spectrum and writes the overlap-add reconstruction.

Usage:
    python demo.py                       # uses input/noisy_cafe.wav
    python demo.py path/to/noisy.wav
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
from model import NSNet2  # noqa: E402
from stft import istft, stft  # noqa: E402

WEIGHTS = MODEL_DIR / "weights" / "nsnet2.pt"
DEFAULT_INPUT = MODEL_DIR / "input" / "noisy_cafe.wav"
DEFAULT_OUT_DIR = HERE

SAMPLE_RATE = 16000
N_FFT = 512
HOP = 160                            # 10 ms
N_BINS = N_FFT // 2 + 1              # 257
MIN_GAIN = 10.0 ** (-80.0 / 20.0)    # -80 dB mask floor


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2) + 1e-12))


def _load_model() -> NSNet2:
    if not WEIGHTS.exists():
        raise FileNotFoundError(f"weights missing at {WEIGHTS}")
    ckpt = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model = NSNet2()
    model.load_state_dict(state)
    model.eval()
    return model


def load_audio(path: Path) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        raise RuntimeError(f"expected {SAMPLE_RATE} Hz, got {sr}")
    return audio


@torch.inference_mode()
def enhance(audio: np.ndarray, model: NSNet2) -> tuple[np.ndarray, np.ndarray]:
    """Noisy mono -> (enhanced mono, per-frame per-bin mask)."""
    x = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
    X = stft(x, n_fft=N_FFT, hop=HOP)            # (frames, 257) complex
    mask, _, _ = model(X.abs().unsqueeze(0))     # (1, frames, 257)
    mask = mask.squeeze(0).clamp(min=MIN_GAIN, max=1.0)
    enhanced_full = istft(X * mask, n_fft=N_FFT, hop=HOP).numpy().astype(np.float32)
    enhanced = np.zeros(len(audio), dtype=np.float32)
    m = min(len(audio), enhanced_full.size)
    enhanced[:m] = enhanced_full[:m]
    return enhanced, mask.numpy()


def infer(input_path: Path | None = None, out_dir: Path | None = None) -> dict:
    """Suppress noise in one clip and write ``enhanced.wav`` into ``out_dir``.

    Returns `input` and `output` (paths), `sample_rate`, `noisy` and `enhanced`
    (float32 waveforms of the same length) and `gains` (frames x 257, the mask
    applied).
    """
    input_path = Path(input_path or DEFAULT_INPUT)
    out_dir = Path(out_dir or DEFAULT_OUT_DIR)
    audio = load_audio(input_path)
    enhanced, gains = enhance(audio, _load_model())
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "enhanced.wav"
    sf.write(str(out_path), enhanced, SAMPLE_RATE, subtype="PCM_16")
    return {
        "input": str(input_path),
        "output": str(out_path),
        "sample_rate": SAMPLE_RATE,
        "noisy": audio,
        "enhanced": enhanced,
        "gains": gains,
    }


def summarize(raw: dict) -> dict:
    """The short answer: paths, duration, RMS, level drop and mean mask gain."""
    input_rms = rms(raw["noisy"])
    output_rms = rms(raw["enhanced"])
    return {
        "input": raw["input"],
        "output": raw["output"],
        "sample_rate": raw["sample_rate"],
        "duration_sec": round(len(raw["noisy"]) / raw["sample_rate"], 3),
        "input_rms": round(input_rms, 6),
        "output_rms": round(output_rms, 6),
        "noise_reduction_db": round(float(
            20.0 * np.log10((input_rms + 1e-12) / (output_rms + 1e-12))), 2),
        "avg_mask_gain": round(float(np.mean(raw["gains"])), 4),
        "n_bins": N_BINS,
    }


def run(input_path: Path | None = None, out_dir: Path | None = None) -> dict:
    """Suppress noise in one clip, write the wav and return the short answer."""
    return summarize(infer(input_path, out_dir))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("input", nargs="?", default=str(DEFAULT_INPUT))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    args = parser.parse_args()
    r = run(Path(args.input), Path(args.out_dir))
    print(f"input:          {Path(r['input']).name} ({r['duration_sec']} s)")
    print(f"RMS:            {r['input_rms']:.4f} in, {r['output_rms']:.4f} out")
    print(f"avg mask gain:  {r['avg_mask_gain']:.4f}")
    print(f"written:        {Path(r['output']).name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
