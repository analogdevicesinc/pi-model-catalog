"""STFT and overlap-add iSTFT with a periodic Hann window, no centering and no
padding, matching the firmware's ring-buffer framing."""
from __future__ import annotations

import math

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


def istft(X: torch.Tensor, n_fft: int = 512, hop: int = 160) -> torch.Tensor:
    """Overlap-add inverse with sum(w * y) / sum(w * w) normalisation. The
    ramp-in and ramp-out regions are normalised by the fully overlapped value,
    so they fade in and out instead of blowing up."""
    window = hann_periodic(n_fft, dtype=torch.float32, device=X.device)
    n_frames = X.shape[0]
    out_len = (n_frames - 1) * hop + n_fft
    frames = torch.fft.irfft(X, n=n_fft, dim=1)
    num = torch.zeros(out_len, dtype=frames.dtype, device=X.device)
    den = torch.zeros(out_len, dtype=frames.dtype, device=X.device)
    w2 = window * window
    for f in range(n_frames):
        base = f * hop
        num[base:base + n_fft] += window * frames[f]
        den[base:base + n_fft] += w2
    ramp = n_fft - hop
    if ramp > 0 and out_len > 2 * ramp:
        floor = den[ramp:out_len - ramp].min()
        den[:ramp] = den[:ramp].clamp(min=floor)
        den[out_len - ramp:] = den[out_len - ramp:].clamp(min=floor)
    return num / den.clamp(min=1e-11)
