# Copyright © 2026 Analog Devices, Inc.
"""DeepANC -- feedforward active noise cancellation, laptop demo.

Reads a reference-mic noise WAV, runs the DeepANC net in streaming blocks
(16 samples = 1 ms at 16 kHz), predicts the anti-noise waveform, and
reports the attenuation at the earcanal under a simulated primary
acoustic path.

The anti-noise is placed where the firmware can actually put it. A block
loop reads a hop, runs the net, then writes the hop, so the anti-noise
computed from reference sample t is driven into the earcanal at t + 16.
The residual is scored against that placement, which is why this is a
prediction problem: the primary path's own bulk delay is 5 samples, so
the controller is 11 samples short and has to forecast the rest.

Usage:
    python demo.py                          # input/noise_ref_16k.wav
    python demo.py path/to/ref.wav
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent
sys.path.insert(0, str(HERE))
from model import DeepANC  # noqa: E402

WEIGHTS = MODEL_DIR / "weights" / "deepanc.pt"
DEFAULT_INPUT = MODEL_DIR / "input" / "noise_ref_16k.wav"

SAMPLE_RATE = 16000
BLOCK = 16  # 1 ms @ 16 kHz -- matches the firmware hop.
# A block's anti-noise reaches the earcanal one hop after the reference
# samples it was computed from, as on the firmware.
OUTPUT_DELAY = BLOCK


def load_model() -> DeepANC:
    if not WEIGHTS.exists():
        raise FileNotFoundError(f"weights missing at {WEIGHTS}")
    ckpt = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    cfg = ckpt.get("config", {})
    model = DeepANC(
        hidden=cfg.get("hidden", 160),
        conv_ch=cfg.get("conv_ch", 32),
    )
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def _primary_path_ir() -> np.ndarray:
    """Canonical primary path used for the on-laptop attenuation estimate.

    Real hearables calibrate this per-device. The demo uses a fixed
    16-tap FIR with a 5-sample bulk delay and gentle low-pass colouring
    so results are reproducible.
    """
    ir = np.zeros(16, dtype=np.float32)
    ir[5] = 1.0
    ir[6] = 0.35
    ir[7] = -0.15
    ir[9] = 0.12
    ir[12] = -0.08
    # 3 kHz LPF per RBJ biquad.
    fc = 3000.0
    q = 0.707
    w0 = 2 * math.pi * fc / SAMPLE_RATE
    cw = math.cos(w0)
    alpha = math.sin(w0) / (2 * q)
    b0 = (1 - cw) / 2
    b1 = 1 - cw
    b2 = (1 - cw) / 2
    a0 = 1 + alpha
    a1 = -2 * cw
    a2 = 1 - alpha
    b = np.array([b0, b1, b2]) / a0
    a = np.array([1.0, a1 / a0, a2 / a0])
    y = np.zeros_like(ir)
    x1 = x2 = y1 = y2 = 0.0
    for i, v in enumerate(ir):
        yi = b[0] * v + b[1] * x1 + b[2] * x2 - a[1] * y1 - a[2] * y2
        x2, x1 = x1, v
        y2, y1 = y1, yi
        y[i] = yi
    return y.astype(np.float32)


@torch.inference_mode()
def predict_stream(model: DeepANC, ref: np.ndarray, block: int = BLOCK) -> np.ndarray:
    """Run the net in small causal blocks, threading state across hops."""
    n = len(ref)
    out = np.zeros(n, dtype=np.float32)
    conv_state = torch.zeros(1, 1, 2)
    h = torch.zeros(1, 1, model.hidden)
    for start in range(0, n, block):
        end = min(start + block, n)
        x = torch.from_numpy(ref[start:end]).view(1, 1, -1)
        # If the tail is short, pad to keep the block size uniform for the exporter.
        if x.shape[-1] < block:
            pad = block - x.shape[-1]
            x = torch.cat([x, torch.zeros(1, 1, pad)], dim=-1)
            y, conv_state, h = model(x, conv_state, h)
            out[start:end] = y.view(-1).numpy()[: end - start]
        else:
            y, conv_state, h = model(x, conv_state, h)
            out[start:end] = y.view(-1).numpy()
    return out


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2) + 1e-12))


def load_reference(path: Path) -> np.ndarray:
    ref, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if ref.ndim == 2:
        ref = ref.mean(axis=1)
    if sr != SAMPLE_RATE:
        raise RuntimeError(f"expected {SAMPLE_RATE} Hz WAV, got {sr}")
    return ref


def simulate(ref: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Primary signal at the earcanal, residual after cancellation, and the anti-noise."""
    anti_noise = predict_stream(load_model(), ref.astype(np.float32))
    primary = np.convolve(ref, _primary_path_ir(), mode="full")[: len(ref)].astype(np.float32)
    emitted = np.concatenate(
        [np.zeros(OUTPUT_DELAY, dtype=np.float32), anti_noise[: len(primary) - OUTPUT_DELAY]]
    )
    return primary, primary - emitted, anti_noise


def infer(input_path: Path | None = None) -> dict:
    """Cancel one reference-mic clip under the simulated primary path.

    Returns `input` (path), `reference` (the mic samples), `primary` (the noise
    at the earcanal), `anti_noise` (the network output) and `residual` (what is
    left once the anti-noise is emitted one hop late).
    """
    if input_path is None:
        input_path = DEFAULT_INPUT
    ref = load_reference(Path(input_path))
    primary, residual, anti_noise = simulate(ref)
    return {
        "input": str(input_path),
        "reference": ref,
        "primary": primary,
        "anti_noise": anti_noise,
        "residual": residual,
    }


def summarize(raw: dict) -> dict:
    """The short answer: framing, RMS before and after, attenuation in dB."""
    primary, residual, anti_noise = raw["primary"], raw["residual"], raw["anti_noise"]
    primary_rms = rms(primary)
    residual_rms = rms(residual)
    attenuation_db = 20.0 * math.log10(primary_rms / (residual_rms + 1e-12))
    aligned = primary - anti_noise[: len(primary)]
    aligned_db = 20.0 * math.log10(primary_rms / (rms(aligned) + 1e-12))

    return {
        "input": raw["input"],
        "sample_rate": SAMPLE_RATE,
        "duration_sec": round(len(raw["reference"]) / SAMPLE_RATE, 3),
        "block_samples": BLOCK,
        "block_ms": round(BLOCK * 1000.0 / SAMPLE_RATE, 3),
        "output_delay_samples": OUTPUT_DELAY,
        "output_delay_ms": round(OUTPUT_DELAY * 1000.0 / SAMPLE_RATE, 3),
        "primary_rms": round(primary_rms, 4),
        "residual_rms": round(residual_rms, 4),
        "attenuation_db": round(attenuation_db, 2),
        # Upper bound with no hop delay; a block loop cannot reach it.
        "attenuation_db_zero_delay_bound": round(aligned_db, 2),
    }


def run(input_path: Path | None = None) -> dict:
    """Cancel one clip and return the short answer."""
    return summarize(infer(input_path))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("input", nargs="?", default=str(DEFAULT_INPUT))
    args = parser.parse_args()
    r = run(Path(args.input))
    print(f"input:            {Path(r['input']).name}")
    print(f"sample_rate:      {r['sample_rate']} Hz")
    print(f"duration:         {r['duration_sec']} s")
    print(f"block size:       {r['block_samples']} samples ({r['block_ms']} ms)")
    print(f"output delay:     {r['output_delay_samples']} samples ({r['output_delay_ms']} ms)")
    print(f"primary RMS:      {r['primary_rms']}")
    print(f"residual RMS:     {r['residual_rms']}")
    print(f"attenuation:      {r['attenuation_db']} dB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
