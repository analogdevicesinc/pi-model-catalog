"""PrNet -- per-satellite MLP for GNSS pseudorange bias correction.

Faithful re-implementation of the RouteR debiasing head from AILocAR/PrNet
(``MlpFeatureExtractor`` in ``Neural_Pseudorange_Correction/PrNet_parallel.py``):
a small MLP applied independently to every satellite's feature vector that
regresses the pseudorange measurement bias (multipath + residual atmospheric
delay) in metres. The correction is subtracted from the raw pseudorange before
the position solver runs.

Upstream RouteR ingests the full 16-D GSDC-2021 feature concatenation. This
catalog entry uses the 6-feature edge subset that a receiver can produce with
no map/heading side channels:

    [cn0_dbhz, elevation_deg, azimuth_deg, pr_residual_m, pr_rate_mps,
     sv_clock_bias_m]

Feature normalization (fixed mean/std) is baked into ``forward`` so the ONNX
graph consumes raw features and the demo/firmware do not carry a separate
scaling step.
"""
from __future__ import annotations

import torch
from torch import nn

INPUT_FEATURES = [
    "cn0_dbhz",
    "elevation_deg",
    "azimuth_deg",
    "pr_residual_m",
    "pr_rate_mps",
    "sv_clock_bias_m",
]
INPUT_DIM = len(INPUT_FEATURES)

# Fixed feature normalization (physical-range priors, not learned).
FEATURE_MEAN = [35.0, 45.0, 180.0, 0.0, 0.0, 0.0]
FEATURE_STD = [8.0, 20.0, 104.0, 3.0, 500.0, 25.0]


class MlpFeatureExtractor(nn.Module):
    """Per-satellite debiasing MLP (RouteR head).

    Input shape:  (batch, num_sat, input_size)
    Output shape: (batch, num_sat, 1)  -- pseudorange bias in metres.
    """

    def __init__(
        self,
        input_size: int = INPUT_DIM,
        num_hiddens: int = 128,
        num_layers: int = 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.register_buffer("feat_mean", torch.tensor(FEATURE_MEAN).view(1, 1, -1))
        self.register_buffer("feat_std", torch.tensor(FEATURE_STD).view(1, 1, -1))
        self.mlp_0 = nn.Sequential(
            nn.Linear(input_size, num_hiddens), nn.ReLU(), nn.Dropout(dropout)
        )
        self.mlp = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(num_hiddens, num_hiddens), nn.ReLU(), nn.Dropout(dropout)
                )
                for _ in range(num_layers - 1)
            ]
        )
        self.mlp_output = nn.Linear(num_hiddens, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.feat_mean) / self.feat_std
        h = self.mlp_0(x)
        for block in self.mlp:
            h = block(h)
        return self.mlp_output(h)


# Upstream keeps a thin PrNet wrapper around the debiasing head; mirror it so
# the checkpoint key names match the RouteR topology.
class PrNet(nn.Module):
    def __init__(self, debiasing_layer: MlpFeatureExtractor | None = None) -> None:
        super().__init__()
        self.debiasing_layer = debiasing_layer or MlpFeatureExtractor()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.debiasing_layer(x)
