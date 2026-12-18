"""Log Slaney mel spectrogram over a periodic-Hann STFT with no centering, as
the firmware computes it."""
from __future__ import annotations

import math

import numpy as np
import torch


def hann_periodic(n: int, *, dtype=torch.float32, device=None) -> torch.Tensor:
    k = torch.arange(n, dtype=dtype, device=device)
    return 0.5 - 0.5 * torch.cos(2.0 * math.pi * k / n)


def stft(x: torch.Tensor, n_fft: int = 512, hop: int = 160) -> torch.Tensor:
    """1-D real tensor -> complex (n_frames, n_fft // 2 + 1)."""
    window = hann_periodic(n_fft, dtype=x.dtype, device=x.device)
    X = torch.stft(x, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=window,
                   center=False, return_complex=True, normalized=False)
    return X.transpose(0, 1).contiguous()


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    """Slaney: linear below 1 kHz, log above (librosa's default)."""
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    mels = hz / f_sp
    log_region = hz >= min_log_hz
    mels[log_region] = min_log_mel + np.log(hz[log_region] / min_log_hz) / logstep
    return mels


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    freqs = f_sp * mel
    log_region = mel >= min_log_mel
    freqs[log_region] = min_log_hz * np.exp(logstep * (mel[log_region] - min_log_mel))
    return freqs


def mel_filterbank(sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float,
                   dtype=torch.float32) -> torch.Tensor:
    """(n_mels, n_fft // 2 + 1) Slaney-normalised triangles, as librosa norm='slaney'."""
    n_freq = n_fft // 2 + 1
    fft_bins = np.linspace(0.0, sr / 2.0, n_freq)
    mel_lo = _hz_to_mel(np.array([fmin], dtype=np.float64))[0]
    mel_hi = _hz_to_mel(np.array([fmax], dtype=np.float64))[0]
    hz_pts = _mel_to_hz(np.linspace(mel_lo, mel_hi, n_mels + 2))
    fb = np.zeros((n_mels, n_freq), dtype=np.float64)
    for m in range(n_mels):
        left, center, right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        lower = (fft_bins - left) / np.maximum(center - left, 1e-12)
        upper = (right - fft_bins) / np.maximum(right - center, 1e-12)
        fb[m] = np.maximum(0.0, np.minimum(lower, upper))
        fb[m] *= 2.0 / np.maximum(right - left, 1e-12)
    return torch.tensor(fb, dtype=dtype)


def log_mel_power(x: torch.Tensor, sr: int, n_fft: int, hop: int, n_mels: int,
            fmin: float, fmax: float, eps: float) -> torch.Tensor:
    """(n_frames, n_mels) natural-log mel power, log(mel + eps), of a 1-D waveform."""
    X = stft(x, n_fft=n_fft, hop=hop)
    power = (X.real * X.real + X.imag * X.imag)
    fb = mel_filterbank(sr, n_fft, n_mels, fmin, fmax, dtype=x.dtype)
    return torch.log(power @ fb.transpose(0, 1) + eps)
