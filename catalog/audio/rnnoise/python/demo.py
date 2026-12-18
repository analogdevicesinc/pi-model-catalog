# Copyright © 2026 Analog Devices, Inc.
"""RNNoise: denoise a 48 kHz wav.

`rnnoise_dsp.py` is the feature front end and overlap-add synthesis,
`model.py` the network, `weights/rnnoise.pt` the weights. If `clean_*.wav`
sits beside a `noisy_*.wav` input, the demo also reports SI-SDR against it.

Usage:
    python demo.py                            # bundled input/noisy_48k.wav
    python demo.py path/to/noisy.wav
    python demo.py noisy.wav --out out_dir    # also keep enhanced.wav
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
from model import RNNoise, RNNoiseStream  # noqa: E402
from rnnoise_dsp import FRAME, NB_BANDS, RNNoiseDSP  # noqa: E402

WEIGHTS = MODEL_DIR / "weights" / "rnnoise.pt"
DEFAULT_INPUT = MODEL_DIR / "input" / "noisy_48k.wav"

SAMPLE_RATE = 48000
#: The front end works on int16-range samples.
PCM_SCALE = 32767.0
#: The output trails the input by two frames (960-sample window hopped by 480,
#: plus one frame for the pitch-delayed spectrum).
ALGORITHMIC_DELAY = 2 * FRAME


def load_torch_model() -> RNNoise:
    """Construct the network and load the published state dict."""
    if not WEIGHTS.exists():
        raise FileNotFoundError(f"weights not found: {WEIGHTS}")
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    model = RNNoise()
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def denoise(audio: np.ndarray, model: RNNoise) -> dict:
    """Denoise a mono 48 kHz float array in [-1, 1].

    Returns the enhanced audio, the per-frame band gains, the VAD probability
    and which frames the front end classified as silent.
    """
    dsp = RNNoiseDSP()
    stream = RNNoiseStream(model)
    x = np.asarray(audio, dtype=np.float64) * PCM_SCALE
    n_frames = len(x) // FRAME
    out = np.zeros(n_frames * FRAME)
    gains = np.zeros((n_frames, NB_BANDS))
    vad = np.zeros(n_frames)
    silent = np.zeros(n_frames, dtype=bool)
    for i in range(n_frames):
        frame = dsp.highpass(x[i * FRAME:(i + 1) * FRAME])
        feat, spectra, is_silent = dsp.features(frame)
        silent[i] = is_silent
        if not is_silent:
            g, v = stream.step(feat.astype(np.float32))
            gains[i] = g
            vad[i] = v
            dsp.apply_gains(g, spectra[2])
        out[i * FRAME:(i + 1) * FRAME] = dsp.synthesise()
        dsp.hold(spectra)
    return {
        "audio": (out / PCM_SCALE).astype(np.float32),
        "gains": gains,
        "vad": vad,
        "silent": silent,
    }


def _rms_dbfs(x: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2) + 1e-12))
    return float(20.0 * np.log10(rms + 1e-12))


def _si_sdr(est: np.ndarray, ref: np.ndarray) -> float:
    """Scale-invariant SDR in dB. Callers align the two first."""
    est = np.asarray(est, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    est = est - est.mean()
    ref = ref - ref.mean()
    alpha = float(np.dot(est, ref) / (np.dot(ref, ref) + 1e-12))
    target = alpha * ref
    noise = est - target
    return float(10.0 * np.log10((target ** 2).sum()
                                 / ((noise ** 2).sum() + 1e-12) + 1e-12))


def find_reference(input_path: Path) -> Path | None:
    """``noisy_<x>.wav`` -> ``clean_<x>.wav`` beside it, if present."""
    name = input_path.name
    if "noisy" not in name:
        return None
    candidate = input_path.with_name(name.replace("noisy", "clean"))
    return candidate if candidate.exists() else None


def infer(input_path: Path | None = None, out_dir: Path | None = None,
          ref_path: Path | None = None) -> dict:
    """Denoise ``input_path`` (48 kHz wav). Pass ``out_dir`` to keep ``enhanced.wav``.

    Returns `input`, `output` and `reference` (paths, None when absent),
    `sample_rate`, `noisy` and `enhanced` (float32 waveforms), `clean` (the
    reference waveform or None), `gains` (frames x bands), `vad` (per-frame
    speech probability), `silent` (frames the front end skipped) and `params`.
    """
    input_path = Path(input_path) if input_path is not None else DEFAULT_INPUT
    audio, sr = sf.read(str(input_path), dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        raise RuntimeError(f"expected {SAMPLE_RATE} Hz, got {sr}")

    model = load_torch_model()
    r = denoise(audio, model)
    enhanced = r["audio"]

    out_path = None
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "enhanced.wav"
        sf.write(str(out_path), enhanced, SAMPLE_RATE)

    clean = None
    if ref_path is None:
        ref_path = find_reference(input_path)
    if ref_path is not None and Path(ref_path).exists():
        clean, ref_sr = sf.read(str(ref_path), dtype="float32", always_2d=False)
        if clean.ndim == 2:
            clean = clean.mean(axis=1)
        if ref_sr != SAMPLE_RATE:
            raise RuntimeError(f"reference must be {SAMPLE_RATE} Hz, got {ref_sr}")
    else:
        ref_path = None

    return {
        "input": str(input_path),
        "output": str(out_path) if out_path else None,
        "reference": str(ref_path) if ref_path is not None else None,
        "sample_rate": SAMPLE_RATE,
        "noisy": audio,
        "enhanced": enhanced,
        "clean": clean,
        "gains": r["gains"],
        "vad": r["vad"],
        "silent": r["silent"],
        "params": model.count_params(),
    }


def summarize(raw: dict) -> dict:
    """Paths, level drop, SI-SDR against the reference when there is one, gain stats."""
    audio, enhanced = raw["noisy"], raw["enhanced"]
    n = len(enhanced)
    in_dbfs = _rms_dbfs(audio[:n])
    out_dbfs = _rms_dbfs(enhanced)

    # SI-SDR against the clean speech behind the mixture, beside the input's own.
    scored: dict = {}
    ref = raw["clean"]
    if ref is not None:
        d = ALGORITHMIC_DELAY
        m = min(len(enhanced) - d, len(ref), len(audio))
        if m > 0:
            si_in = _si_sdr(audio[:m], ref[:m])
            si_out = _si_sdr(enhanced[d:d + m], ref[:m])
            scored = {
                "reference": raw["reference"],
                "si_sdr_in_db": round(si_in, 2),
                "si_sdr_out_db": round(si_out, 2),
                "si_sdri_db": round(si_out - si_in, 2),
                "delay_compensated_samples": d,
            }

    return {
        "input": raw["input"],
        "output": raw["output"],
        "sample_rate": SAMPLE_RATE,
        **scored,
        "duration_sec": round(n / SAMPLE_RATE, 3),
        "input_rms_dbfs": round(in_dbfs, 2),
        "output_rms_dbfs": round(out_dbfs, 2),
        "noise_reduction_db": round(in_dbfs - out_dbfs, 2),
        "avg_speech_prob": round(float(raw["vad"].mean()), 4),
        "frame_ms": 10.0,
        "n_frames": n // FRAME,
        "n_bands": NB_BANDS,
        "params": raw["params"],
        "mean_band_gain": round(float(raw["gains"].mean()), 4),
        "silent_frames": int(raw["silent"].sum()),
    }


def run(input_path: Path | None = None, out_dir: Path | None = None,
        ref_path: Path | None = None) -> dict:
    """Denoise ``input_path`` (48 kHz wav). Pass ``out_dir`` to keep ``enhanced.wav``."""
    return summarize(infer(input_path, out_dir, ref_path))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("input", nargs="?", default=str(DEFAULT_INPUT))
    parser.add_argument("--out", default=None,
                        help="directory to keep enhanced.wav (default: metrics only)")
    parser.add_argument("--ref", default=None,
                        help="clean speech behind the mixture, to score SI-SDR "
                             "against (default: clean_*.wav beside the input)")
    args = parser.parse_args()

    r = run(Path(args.input), Path(args.out) if args.out else None,
            Path(args.ref) if args.ref else None)
    out_name = Path(r["output"]).name if r["output"] else \
        "(not written; pass --out DIR to keep enhanced.wav)"
    print(f"input:            {Path(r['input']).name}")
    print(f"output:           {out_name}")
    print(f"level drop:       {r['noise_reduction_db']} dB")
    if "si_sdri_db" in r:
        print(f"SI-SDR:           {r['si_sdr_in_db']} dB in, {r['si_sdr_out_db']} dB out"
              f" ({r['si_sdri_db']:+.2f} dB, against {Path(r['reference']).name})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
