# Copyright © 2026 Analog Devices, Inc.
"""Generate the input samples for the RNNoise demo.

Creates ``noisy_48k.wav``: 2 s of real LibriSpeech speech (48 kHz) plus pink
noise at ~5 dB SNR. RNNoise is a speech denoiser; mixing real speech against
realistic ambient noise is the only way the suppression metric is meaningful.

Also writes ``clean_48k.wav``: the speech component of that same mixture,
after the identical peak-limiting factor. It is the ground truth the demo
scores against, which is what lets it report the SI-SDR of the denoised
output next to the SI-SDR of the untouched input instead of a bare level
drop. A level drop alone cannot tell a denoiser from a volume control.

Source for the speech component: ``speech_clean_48k.wav`` in this directory
(LibriSpeech dev-clean utterance ``1272-135031-0011``). LibriSpeech is distributed under
CC BY 4.0 and is built from public-domain LibriVox recordings; the attribution
is in the entry's LICENSE and in ``input/README.md``.

Usage:
    python generate_input.py
"""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import lfilter

HERE = Path(__file__).resolve().parent
SHARED_SPEECH_48K = HERE / "speech_clean_48k.wav"

SR = 48000
DUR = 2.0


def _pink_noise(n: int, seed: int = 42) -> np.ndarray:
    """Pink (1/f-ish) noise via a 4-tap IIR on white noise.

    Filter coefficients approximate 1/f to within ~0.5 dB across the
    audible band, close enough that the result reads as room/HVAC
    ambience to a listener.
    """
    rng = np.random.RandomState(seed)
    white = rng.randn(n).astype(np.float32)
    b = np.array([0.049922035, -0.095993537, 0.050612699, -0.004408786], dtype=np.float32)
    a = np.array([1, -2.494956002, 2.017265875, -0.522189400], dtype=np.float32)
    return lfilter(b, a, white).astype(np.float32)


def _build_noisy_speech() -> tuple[np.ndarray, np.ndarray]:
    """Real LibriSpeech speech + pink noise at 5 dB SNR, peak-limited.

    Returns ``(noisy, clean)``. Both get the same peak-limiting factor, so
    the clean return is the exact speech component of the noisy one and
    SI-SDR against it is well defined.
    """
    speech, sr = sf.read(str(SHARED_SPEECH_48K), dtype="float32")
    if sr != SR:
        raise RuntimeError(f"expected {SR} Hz speech, got {sr}")
    if speech.ndim == 2:
        speech = speech.mean(axis=1)
    n = int(SR * DUR)
    if len(speech) >= n:
        speech = speech[:n]
    else:
        speech = np.pad(speech, (0, n - len(speech)))
    pink = _pink_noise(n)
    sp_rms = float(np.sqrt(np.mean(speech ** 2) + 1e-12))
    pn_rms = float(np.sqrt(np.mean(pink ** 2) + 1e-12))
    target_pn_rms = sp_rms / (10 ** (5.0 / 20.0))  # 5 dB SNR
    pink *= target_pn_rms / max(pn_rms, 1e-12)
    audio = (speech + pink).astype(np.float32)
    peak = float(np.max(np.abs(audio)) + 1e-9)
    limit = 0.95 / peak if peak > 0.95 else 1.0
    audio *= limit
    return audio, (speech * limit).astype(np.float32)


def _write_pcm16(path: Path, audio: np.ndarray) -> None:
    pcm = np.clip(audio * 32767, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    print(f"wrote {path}")


def main() -> None:
    audio, clean = _build_noisy_speech()
    _write_pcm16(HERE / "noisy_48k.wav", audio)
    _write_pcm16(HERE / "clean_48k.wav", clean)


if __name__ == "__main__":
    main()
