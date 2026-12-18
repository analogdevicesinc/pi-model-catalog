"""MatchboxNet-3x2x64 -- 1D time-channel separable convolutions for KWS.

Follows Majumdar & Ginsburg (INTERSPEECH 2020). Three blocks, two
sub-blocks each, 64 channels. 1D depthwise-separable convolutions
with pointwise projections and residual connections across blocks.
~80 K parameters (79,756 for the 12-class head).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class _SubBlock(nn.Module):
    """One sub-block: depthwise 1D conv + pointwise 1D conv + BN + ReLU."""

    def __init__(self, channels: int, kernel: int = 11) -> None:
        super().__init__()
        pad = kernel // 2
        self.dw = nn.Conv1d(channels, channels, kernel, padding=pad,
                            groups=channels, bias=False)
        self.pw = nn.Conv1d(channels, channels, 1, bias=False)
        self.bn = nn.BatchNorm1d(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.pw(self.dw(x))))


class _Block(nn.Module):
    """One MatchboxNet block: N sub-blocks with a residual from input to output."""

    def __init__(self, in_ch: int, out_ch: int, n_sub: int = 2,
                 kernel: int = 11) -> None:
        super().__init__()
        # First sub-block handles channel change if needed.
        self.proj = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm1d(out_ch),
        ) if in_ch != out_ch else nn.Identity()

        subs: list[nn.Module] = []
        for i in range(n_sub):
            if i == 0 and in_ch != out_ch:
                # First sub-block: project channels.
                subs.append(nn.Sequential(
                    nn.Conv1d(in_ch, in_ch, kernel, padding=kernel // 2,
                              groups=in_ch, bias=False),
                    nn.Conv1d(in_ch, out_ch, 1, bias=False),
                    nn.BatchNorm1d(out_ch),
                    nn.ReLU(inplace=True),
                ))
            else:
                subs.append(_SubBlock(out_ch, kernel))
        self.subs = nn.Sequential(*subs)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.proj(x)
        out = self.subs(x)
        return self.act(out + residual)


class MatchboxNet(nn.Module):
    """MatchboxNet-3x2x64 for 12-class keyword spotting.

    Input: (batch, 64, T) log-mel spectrogram (64 bands, variable frames;
    T ~ 49 for a 1 s clip at a 20 ms hop). A global average pool over time
    makes the frame count flexible.
    Output: (batch, 12) class logits.
    """

    def __init__(self, n_mels: int = 64, num_classes: int = 12,
                 channels: int = 64, n_blocks: int = 3,
                 n_sub: int = 2, kernel: int = 11) -> None:
        super().__init__()
        self.prologue = nn.Sequential(
            nn.Conv1d(n_mels, channels, kernel_size=11, stride=2,
                      padding=5, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
        )
        blocks: list[nn.Module] = []
        for _ in range(n_blocks):
            blocks.append(_Block(channels, channels, n_sub=n_sub, kernel=kernel))
        self.blocks = nn.Sequential(*blocks)
        self.epilogue = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.prologue(x)
        x = self.blocks(x)
        x = self.epilogue(x)
        x = self.pool(x).squeeze(-1)
        return self.head(x)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
