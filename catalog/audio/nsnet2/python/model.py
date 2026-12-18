"""NSNet2 -- GRU-based STFT-domain noise suppressor.

Follows the DNS Challenge baseline architecture from Xia et al.,
"Weighted Speech Distortion Losses for Neural-Network-Based Real-Time
Speech Enhancement" (2020).

The STFT front-end is standardized on the shared, golden-tested
``audio_pipelines`` primitives: n_fft=512 (power of two, so the C radix-2
FFT links unchanged), hop=160 (10 ms @ 16 kHz), periodic Hann. That gives
n_fft//2 + 1 = 257 magnitude bins per frame -- the model width below.

Architecture (~1.9 M parameters; 1,856,257 total):
    GRU(257 -> 400)
    GRU(400 -> 400)
    Linear(400 -> 257) + Sigmoid   spectral mask
"""
from __future__ import annotations

import torch
import torch.nn as nn


class NSNet2(nn.Module):
    def __init__(
        self,
        n_bins: int = 257,
        hidden: int = 400,
        n_layers: int = 2,
    ) -> None:
        super().__init__()
        self.n_bins = n_bins
        self.hidden = hidden
        self.gru1 = nn.GRU(n_bins, hidden, batch_first=True)
        self.gru2 = nn.GRU(hidden, hidden, batch_first=True)
        self.fc_out = nn.Linear(hidden, n_bins)

    def forward(
        self,
        x: torch.Tensor,
        h1: torch.Tensor | None = None,
        h2: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass for one or more frames.

        Args:
            x:  (batch, frames, 257) STFT magnitude.
            h1: (1, batch, 400) GRU-1 hidden state (None on first call).
            h2: (1, batch, 400) GRU-2 hidden state.

        Returns:
            mask: (batch, frames, 257) spectral gains in [0, 1].
            h1, h2: updated hidden states.
        """
        z, h1 = self.gru1(x, h1)
        z, h2 = self.gru2(z, h2)
        mask = torch.sigmoid(self.fc_out(z))
        return mask, h1, h2

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
