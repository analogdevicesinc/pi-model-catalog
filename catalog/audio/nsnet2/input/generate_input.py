"""Generate synthetic noisy speech input for NSNet2 demo.

Creates a 2 s clip at 16 kHz:
  - Speech: 300 Hz tone (fundamental) + 600 Hz + 900 Hz harmonics,
    amplitude-modulated at 4 Hz to simulate speech rhythm.
  - Noise: broadband white noise at -10 dB relative to speech.

Usage:
    python generate_input.py
"""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SR = 16000
DUR = 2.0


def main() -> None:
    n = int(SR * DUR)
    t = np.linspace(0, DUR, n, dtype=np.float32)

    # Synthetic speech-like signal (harmonic + AM envelope)
    envelope = 0.5 * (1 + np.sin(2 * np.pi * 4 * t))  # 4 Hz modulation
    speech = envelope * (
        0.4 * np.sin(2 * np.pi * 300 * t)
        + 0.2 * np.sin(2 * np.pi * 600 * t)
        + 0.1 * np.sin(2 * np.pi * 900 * t)
    )
    speech = speech.astype(np.float32)

    # Broadband noise at -10 dB relative to speech RMS
    rng = np.random.RandomState(42)
    noise = rng.randn(n).astype(np.float32)
    speech_rms = np.sqrt(np.mean(speech ** 2))
    noise_rms = np.sqrt(np.mean(noise ** 2))
    snr_linear = 10 ** (-10 / 20)  # -10 dB
    noise = noise * (speech_rms * snr_linear / (noise_rms + 1e-9))

    audio = speech + noise
    audio = audio / (np.abs(audio).max() + 1e-6) * 0.8

    pcm = np.clip(audio * 32767, -32768, 32767).astype(np.int16)
    wav_path = HERE / "noisy_16k.wav"
    with wave.open(str(wav_path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    print(f"wrote {wav_path} ({n} samples, {DUR} s at {SR} Hz)")


if __name__ == "__main__":
    main()
