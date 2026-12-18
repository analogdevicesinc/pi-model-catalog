# Copyright © 2026 Analog Devices, Inc.
"""DeepANC -- causal sample-level anti-noise predictor.

Reads the reference-mic sample stream and emits the anti-noise sample to
play through the earcanal speaker. Following Zhang & Wang
(https://arxiv.org/abs/2006.12098), the net is the controller of a
feedforward ANC loop. The graph is strictly causal, output[t] depends
only on reference[0..t], but the firmware around it reads a hop, executes
and then writes the hop, so what the earcanal hears at t was computed
from reference samples up to t - 16. The weights are trained against that
placement: the net forecasts the primary arrival one hop ahead rather
than filtering the reference it has already seen.

Architecture (roughly 93 K parameters):
    Conv1d(1 -> 32, k=3, causal padding)    short local context
    ReLU
    GRU(32 -> 160)                          recurrent memory
    Linear(160 -> 1)
    tanh                                    bounded output in [-1, 1]

All three stateful tensors (conv_state, GRU hidden, hop buffer) are
threaded explicitly through `forward()` so the firmware loop carries them
between hops without the exporter needing to see the recurrence as a
cycle.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DeepANC(nn.Module):
    def __init__(self, hidden: int = 160, conv_ch: int = 32) -> None:
        super().__init__()
        self.hidden = hidden
        self.conv_ch = conv_ch
        self.conv = nn.Conv1d(1, conv_ch, kernel_size=3, padding=0, bias=True)
        self.gru = nn.GRU(
            input_size=conv_ch,
            hidden_size=hidden,
            num_layers=1,
            batch_first=True,
        )
        self.out = nn.Linear(hidden, 1)

    def forward(
        self,
        x: torch.Tensor,
        conv_state: torch.Tensor,
        h: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Streaming forward for a block of B reference samples.

        Args:
            x:          (1, 1, B) reference-mic samples at 16 kHz.
            conv_state: (1, 1, 2) last two reference samples from the
                previous block (padded with zero on first call).
            h:          (1, 1, hidden) GRU hidden state.

        Returns:
            y:          (1, 1, B) anti-noise samples aligned with x.
            conv_state: (1, 1, 2) updated history.
            h:          (1, 1, hidden) updated hidden state.
        """
        padded = torch.cat([conv_state, x], dim=-1)
        c = F.relu(self.conv(padded))
        c = c.transpose(1, 2)
        z, h = self.gru(c, h)
        y = torch.tanh(self.out(z))
        y = y.transpose(1, 2)
        new_conv_state = padded[..., -2:]
        return y, new_conv_state, h

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
