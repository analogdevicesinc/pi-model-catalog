"""Log-mel front end of EfficientAT (upstream AugmentMelSTFT in eval mode), the
feature the checkpoint was trained on: pre-emphasis 0.97, a centred
(reflect-padded) STFT with an 800-sample symmetric Hann window inside a
1024-point FFT at a 320-sample hop, Kaldi mel triangles over 0 to 15 kHz,
natural log of mel + 1e-5, then (x + 4.5) / 5. The firmware computes the same
feature."""
from __future__ import annotations

import math

import numpy as np
import torch

SAMPLE_RATE = 32000
N_FFT = 1024
WIN_LENGTH = 800
HOP_LENGTH = 320
N_MELS = 128
FMIN = 0.0
FMAX = 15000.0      # upstream: sr // 2 - fmax_aug_range // 2 with fmax_aug_range 2000
PREEMPHASIS = 0.97
LOG_EPS = 1e-5
MEL_OFFSET = 4.5
MEL_SCALE = 5.0


def kaldi_mel_banks(n_mels: int = N_MELS, n_fft: int = N_FFT, sr: int = SAMPLE_RATE,
                    fmin: float = FMIN, fmax: float = FMAX) -> torch.Tensor:
    """(n_mels, n_fft // 2 + 1) float32 Kaldi mel triangles, as
    torchaudio.compliance.kaldi.get_mel_banks(n_mels, n_fft, sr, fmin, fmax,
    100.0, -500.0, 1.0) computes them, with the Nyquist column zero (upstream
    pads the 512-bin bank by one column)."""
    num_fft_bins = n_fft // 2
    fft_bin_width = sr / n_fft

    def mel_scale(f):
        return 1127.0 * torch.log(1.0 + f / 700.0)

    mel_low = 1127.0 * math.log(1.0 + fmin / 700.0)
    mel_high = 1127.0 * math.log(1.0 + fmax / 700.0)
    delta = (mel_high - mel_low) / (n_mels + 1)
    b = torch.arange(n_mels).unsqueeze(1)
    left = mel_low + b * delta
    center = mel_low + (b + 1.0) * delta
    right = mel_low + (b + 2.0) * delta
    mel = mel_scale(fft_bin_width * torch.arange(num_fft_bins)).unsqueeze(0)
    up = (mel - left) / (center - left)
    down = (right - mel) / (right - center)
    banks = torch.max(torch.zeros(1), torch.min(up, down))
    return torch.nn.functional.pad(banks, (0, 1), mode="constant", value=0.0).to(torch.float32)


def logmel(x: torch.Tensor) -> torch.Tensor:
    """(n_mels, 1 + (len(x) - 1) // hop) normalised log-mel of a 1-D float32
    32 kHz waveform."""
    y = x[1:] - PREEMPHASIS * x[:-1]
    window = torch.hann_window(WIN_LENGTH, periodic=False, dtype=torch.float32)
    X = torch.stft(y, N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH, window=window,
                   center=True, pad_mode="reflect", normalized=False, return_complex=True)
    power = X.real * X.real + X.imag * X.imag            # (513, frames)
    mel = kaldi_mel_banks() @ power
    return (torch.log(mel + LOG_EPS) + MEL_OFFSET) / MEL_SCALE


def resample(audio: np.ndarray, sr_in: int, sr_out: int = SAMPLE_RATE) -> np.ndarray:
    """Band-limited rational resampling: zero-stuff by L, Kaiser-windowed sinc
    low-pass at the lower Nyquist, keep every M-th sample (what
    scipy.signal.resample_poly does, without the dependency)."""
    if sr_in == sr_out:
        return audio.astype(np.float32)
    g = math.gcd(sr_in, sr_out)
    up, down = sr_out // g, sr_in // g
    half = 10 * max(up, down)
    t = np.arange(-half, half + 1, dtype=np.float64)
    cutoff = 1.0 / max(up, down)
    h = cutoff * np.sinc(cutoff * t) * np.kaiser(2 * half + 1, 5.0) * up
    x = np.asarray(audio, dtype=np.float64)
    n_out = int(math.ceil(len(x) * up / down))
    taps = (2 * half + 1) // up + 2
    y = np.empty(n_out, dtype=np.float64)
    for s in range(0, n_out, 65536):      # polyphase: y[n] = sum_i x[i] h[n*down - i*up + half]
        n = np.arange(s, min(s + 65536, n_out), dtype=np.int64)
        i = -((half - n * down) // up)[:, None] + np.arange(taps)[None, :]
        k = n[:, None] * down - i * up + half
        ok = (k >= 0) & (k <= 2 * half) & (i >= 0) & (i < len(x))
        y[s:s + len(n)] = np.where(ok, x[np.clip(i, 0, len(x) - 1)] * h[np.clip(k, 0, 2 * half)], 0.0).sum(1)
    return y.astype(np.float32)
