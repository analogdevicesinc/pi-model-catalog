# Copyright © 2026 Analog Devices, Inc.
"""RNNoise v0.2 network: 65-dim features in, 32 band gains and a VAD flag out.

PyTorch port of the network in `xiph/rnnoise` at model version
0a8755f8e2d834eff6a54714ecc7d75f9932e845df35f8b59bc52a7cfe6e8b37. It mirrors the reference module
layer for layer, so the published state dict loads with `strict=True` and no
key remapping.

Architecture (2,884,769 parameters, about 11 MB in fp32):

    input     : 65-dim feature frames from `rnnoise_dsp.py`
    conv1     : Conv1d(65 -> 128, k=3, padding=valid)   tanh
    conv2     : Conv1d(128 -> 384, k=3, padding=valid)  tanh
    gru1      : GRU(384 -> 384)
    gru2      : GRU(384 -> 384)
    gru3      : GRU(384 -> 384)
    dense_out : Linear(1536 -> 32, sigmoid)   per-band gain
    vad_dense : Linear(1536 -> 1, sigmoid)    voice-activity probability

The dense heads read the 1536-dim concatenation of `conv2` with all three GRU
outputs.

Both Conv1d layers are kernel 3 with valid padding, so five feature frames is
the smallest block the stack accepts and it yields exactly one GRU step. That
block is the streaming unit: `step()` slides a five-frame window and carries the
three GRU states forward, which is what makes one call equal to one 10 ms hop of
the recurrent model. The states are explicit arguments and explicit returns for
the same reason the firmware needs them to be, since an exported graph cannot
hold a cycle.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

BLOCK_FRAMES = 5
FEAT_DIM = 65
N_BANDS = 32
GRU_SIZE = 384


class RNNoise(nn.Module):
    """Reference architecture; matches the published state dict layout exactly."""

    def __init__(
        self,
        input_dim: int = FEAT_DIM,
        output_dim: int = N_BANDS,
        cond_size: int = 128,
        gru_size: int = GRU_SIZE,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.cond_size = cond_size
        self.gru_size = gru_size

        self.conv1 = nn.Conv1d(input_dim, cond_size, kernel_size=3, padding="valid")
        self.conv2 = nn.Conv1d(cond_size, gru_size, kernel_size=3, padding="valid")
        self.gru1 = nn.GRU(gru_size, gru_size, batch_first=True)
        self.gru2 = nn.GRU(gru_size, gru_size, batch_first=True)
        self.gru3 = nn.GRU(gru_size, gru_size, batch_first=True)
        self.dense_out = nn.Linear(4 * gru_size, output_dim)
        self.vad_dense = nn.Linear(4 * gru_size, 1)

    def forward(
        self,
        features: torch.Tensor,
        h1: torch.Tensor | None = None,
        h2: torch.Tensor | None = None,
        h3: torch.Tensor | None = None,
    ):
        """Run one block of feature frames.

        Args:
            features: ``(batch, frames, 65)``, five frames for one hop.
            h1, h2, h3: ``(1, batch, 384)`` GRU states, or ``None`` to start a
                fresh stream.

        Returns:
            ``(gain, vad, h1, h2, h3)``. ``gain`` is ``(batch, out_frames, 32)``
            in [0, 1] and ``vad`` is ``(batch, out_frames, 1)``, where
            ``out_frames`` is ``frames - 4``. The three states are the values to
            pass back in on the next block.
        """
        batch = features.size(0)
        if h1 is None:
            h1 = torch.zeros((1, batch, self.gru_size), device=features.device)
        if h2 is None:
            h2 = torch.zeros((1, batch, self.gru_size), device=features.device)
        if h3 is None:
            h3 = torch.zeros((1, batch, self.gru_size), device=features.device)

        # Conv1d wants (batch, channels, time); the feature tensor is
        # (batch, time, channels).
        tmp = features.permute(0, 2, 1)
        tmp = torch.tanh(self.conv1(tmp))
        tmp = torch.tanh(self.conv2(tmp))
        tmp = tmp.permute(0, 2, 1)

        gru1_out, h1 = self.gru1(tmp, h1)
        gru2_out, h2 = self.gru2(gru1_out, h2)
        gru3_out, h3 = self.gru3(gru2_out, h3)

        out_cat = torch.cat([tmp, gru1_out, gru2_out, gru3_out], dim=-1)
        gain = torch.sigmoid(self.dense_out(out_cat))
        vad = torch.sigmoid(self.vad_dense(out_cat))
        return gain, vad, h1, h2, h3

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class RNNoiseStream:
    """One 10 ms hop at a time: slides the feature window, carries the states.

    The window starts zero-filled, so the first four hops of a stream see less
    context than later ones.
    """

    def __init__(self, model: RNNoise) -> None:
        self.model = model
        self.window = np.zeros((BLOCK_FRAMES, FEAT_DIM), dtype=np.float32)
        self.states = (
            torch.zeros(1, 1, model.gru_size),
            torch.zeros(1, 1, model.gru_size),
            torch.zeros(1, 1, model.gru_size),
        )

    def step(self, features: np.ndarray) -> tuple[np.ndarray, float]:
        """One feature frame in, ``(32 band gains, vad probability)`` out."""
        self.window[:-1] = self.window[1:]
        self.window[-1] = features
        with torch.no_grad():
            gain, vad, *states = self.model(
                torch.from_numpy(self.window[None]), *self.states)
        self.states = tuple(states)
        return gain[0, -1].numpy().astype(np.float64), float(vad[0, -1, 0])
