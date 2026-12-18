"""FastEnhancer-S: denoise 16 kHz speech.

Runs the network in `model.py` over the committed checkpoint
`weights/fastenhancer_s.pt`, with the 512-sample window, 256-sample hop and
overlap-add the device runs. Nothing is downloaded.

Usage:
    python demo.py                              # bundled input/noisy_p232_013.wav
    python demo.py path/to/noisy.wav            # any wav, resampled to 16 kHz
    python demo.py noisy.wav --out out_dir      # also write enhanced.wav
    python demo.py --stream                     # run hop by hop, as the device does
"""
from __future__ import annotations

import argparse
import functools
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent
sys.path.insert(0, str(HERE))
from model import (HOP, N_FFT, SAMPLE_RATE, FastEnhancerStream, count_params,  # noqa: E402
                   enhance, load_model)

WEIGHTS = MODEL_DIR / "weights" / "fastenhancer_s.pt"
DEFAULT_INPUT = MODEL_DIR / "input" / "noisy_p232_013.wav"


@functools.lru_cache(maxsize=1)
def get_model():
    return load_model(WEIGHTS)


def load_audio(path: Path) -> np.ndarray:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != SAMPLE_RATE:
        from math import gcd

        from scipy.signal import resample_poly
        g = gcd(SAMPLE_RATE, sr)
        mono = resample_poly(mono, SAMPLE_RATE // g, sr // g)
    return np.ascontiguousarray(mono, dtype=np.float32)


def rms_dbfs(x: np.ndarray) -> float:
    return float(20.0 * np.log10(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-12)))


def infer(input_path: Path | str | None = None, out_dir: Path | str | None = None,
          stream: bool = False) -> dict:
    """Enhance ``input_path``.

    Writes ``enhanced.wav`` into ``out_dir`` when one is given and nothing
    otherwise. ``stream=True`` runs the hop-by-hop loop instead of the whole-clip
    call; the two produce the same samples.

    Returns `input` and `output` (paths, `output` None when nothing was
    written), `sample_rate`, `noisy` and `enhanced` (float32 waveforms) and
    `params` (the network's parameter count).
    """
    input_path = Path(input_path) if input_path else DEFAULT_INPUT
    audio = load_audio(input_path)
    net = get_model()
    enhanced = FastEnhancerStream(net).process(audio) if stream else enhance(net, audio)

    out_path = None
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "enhanced.wav"
        sf.write(str(out_path), np.clip(enhanced, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")
    return {
        "input": str(input_path),
        "output": str(out_path) if out_path else None,
        "sample_rate": SAMPLE_RATE,
        "noisy": audio,
        "enhanced": enhanced,
        "params": count_params(net),
    }


def summarize(raw: dict) -> dict:
    """The short answer: paths, framing, delay and input/output RMS."""
    return {
        "input": raw["input"],
        "output": raw["output"],
        "sample_rate": raw["sample_rate"],
        "duration_sec": round(len(raw["noisy"]) / raw["sample_rate"], 3),
        "n_fft": N_FFT,
        "hop_samples": HOP,
        "algorithmic_delay_ms": 1000.0 * HOP / raw["sample_rate"],
        "params": raw["params"],
        "input_rms_dbfs": round(rms_dbfs(raw["noisy"]), 2),
        "output_rms_dbfs": round(rms_dbfs(raw["enhanced"]), 2),
    }


def run(input_path: Path | str | None = None, out_dir: Path | str | None = None,
        stream: bool = False) -> dict:
    """Enhance ``input_path`` and return the short answer."""
    return summarize(infer(input_path, out_dir, stream))


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("input", nargs="?", default=str(DEFAULT_INPUT))
    parser.add_argument("--out", default=None,
                        help="directory to keep enhanced.wav (default: not written)")
    parser.add_argument("--stream", action="store_true",
                        help="process hop by hop through the streaming loop")
    args = parser.parse_args()

    r = run(Path(args.input), args.out, stream=args.stream)
    print(f"input:            {Path(r['input']).name}")
    print(f"output:           {Path(r['output']).name if r['output'] else '(not written; pass --out DIR)'}")
    print(f"duration:         {r['duration_sec']} s at {r['sample_rate']} Hz")
    print(f"hop:              {r['hop_samples']} samples, output delayed "
          f"{r['algorithmic_delay_ms']:.0f} ms")
    print(f"input RMS:        {r['input_rms_dbfs']} dBFS")
    print(f"output RMS:       {r['output_rms_dbfs']} dBFS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
