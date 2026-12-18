"""GTCRN: speech enhancement laptop demo (hybrid DSP+ML).

Reads a noisy 16 kHz mono WAV, runs the published GTCRN checkpoint
(STFT in DSP, mask prediction in ML, iSTFT in DSP), and writes the
enhanced WAV.

Usage:
    python demo.py                                 # input/noisy_cafe.wav -> ./enhanced.wav
    python demo.py path/to/noisy.wav --out clean.wav

The three bundled mixtures are one utterance under three backgrounds; the
clean track they were built from is `input/speech.clean.wav`.

Weights are committed under weights/ at the model root (~580 KB, MIT). No
download required for the laptop demo.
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
from model import GTCRN  # noqa: E402

WEIGHTS = MODEL_DIR / "weights" / "model_trained_on_dns3.tar"
DEFAULT_INPUT = MODEL_DIR / "input" / "noisy_cafe.wav"
DEFAULT_OUTPUT = HERE / "enhanced.wav"

SAMPLE_RATE = 16000
N_FFT = 512
HOP = 256
WIN = torch.hann_window(N_FFT).pow(0.5)


def load_audio(path: Path) -> np.ndarray:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if data.shape[1] > 1:
        data = data.mean(axis=1, keepdims=True)
    mono = data[:, 0]
    if sr != SAMPLE_RATE:
        from scipy.signal import resample_poly
        mono = resample_poly(mono, SAMPLE_RATE, sr).astype(np.float32)
    return mono


def load_model() -> GTCRN:
    if not WEIGHTS.exists():
        raise FileNotFoundError(f"weights missing at {WEIGHTS}")
    model = GTCRN().eval()
    ckpt = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model"])
    return model


@torch.inference_mode()
def enhance(audio: np.ndarray) -> np.ndarray:
    model = load_model()
    audio_t = torch.from_numpy(audio)
    spec = torch.stft(audio_t, N_FFT, HOP, N_FFT, WIN, return_complex=True)
    spec_re = torch.view_as_real(spec)
    out_re = model(spec_re[None])[0]
    out_complex = torch.view_as_complex(out_re.contiguous())
    enhanced = torch.istft(out_complex, N_FFT, HOP, N_FFT, WIN, length=audio.shape[0])
    return enhanced.cpu().numpy().astype(np.float32)


def rms_dbfs(x: np.ndarray) -> float:
    rms = float(np.sqrt((x ** 2).mean() + 1e-12))
    return 20.0 * float(np.log10(rms + 1e-12))


def infer(input_path: Path | None = None, output_path: Path | None = None) -> dict:
    """Enhance one clip and write the result as a 16-bit WAV.

    Returns `input` and `output` (paths), `sample_rate`, and `noisy` and
    `enhanced` (float32 waveforms of the same length).
    """
    if input_path is None:
        input_path = DEFAULT_INPUT
    if output_path is None:
        output_path = DEFAULT_OUTPUT
    audio = load_audio(input_path)
    enhanced = enhance(audio)
    sf.write(str(output_path), enhanced, SAMPLE_RATE, subtype="PCM_16")
    return {
        "input": input_path,
        "output": output_path,
        "sample_rate": SAMPLE_RATE,
        "noisy": audio,
        "enhanced": enhanced,
    }


def summarize(raw: dict) -> dict:
    """The short answer: paths, duration and input/output level."""
    audio, enhanced = raw["noisy"], raw["enhanced"]
    return {
        "input": str(raw["input"]),
        "output": str(raw["output"]),
        "sample_rate": raw["sample_rate"],
        "duration_sec": round(len(audio) / SAMPLE_RATE, 3),
        "input_rms_dbfs": round(rms_dbfs(audio), 2),
        "output_rms_dbfs": round(rms_dbfs(enhanced), 2),
        "rms_reduction_db": round(rms_dbfs(audio) - rms_dbfs(enhanced), 2),
    }


def run(input_path: Path | None = None, output_path: Path | None = None) -> dict:
    """Enhance one clip, write the WAV and return the short answer."""
    return summarize(infer(input_path, output_path))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("input", nargs="?", default=str(DEFAULT_INPUT))
    parser.add_argument("--out", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    r = run(Path(args.input), Path(args.out))
    print(f"input:        {Path(r['input']).name}")
    print(f"duration:     {r['duration_sec']}s")
    print(f"input RMS:    {r['input_rms_dbfs']} dBFS")
    print(f"output RMS:   {r['output_rms_dbfs']} dBFS")
    print(f"reduction:    {r['rms_reduction_db']} dB")
    print(f"written:      {Path(r['output']).name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
