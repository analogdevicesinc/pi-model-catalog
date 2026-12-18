# Copyright © 2026 Analog Devices, Inc.
"""VQ-BeT -- Vector-Quantized Behavior Transformer.

Lee et al., VQ-BeT (ICML 2024). Two-stage architecture: a Residual
VQ-VAE discretizes continuous actions into codebook indices, then a
GPT-style transformer predicts those indices from observations.

Stage 1 -- Residual VQ-VAE (~35K params):
    Encoder: Linear(7,128) + ReLU + Linear(128,64) -> codebook lookup
    Two codebooks, 128 entries x 64-dim each (residual quantization)
    Decoder: Linear(64,128) + ReLU + Linear(128,7)

Stage 2 -- Transformer (~568K params):
    4-layer GPT, hidden=128, 4 heads, MLP dim=256
    Input: observation tokens -> output: action code indices
    Autoregressive prediction of (codebook_1_idx, codebook_2_idx)
"""
from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class VQOutput(NamedTuple):
    quantized: torch.Tensor
    indices: torch.Tensor
    commitment_loss: torch.Tensor


class VectorQuantizer(nn.Module):
    """Single codebook with straight-through estimator."""

    def __init__(self, num_codes: int = 128, code_dim: int = 64) -> None:
        super().__init__()
        self.num_codes = num_codes
        self.code_dim = code_dim
        self.codebook = nn.Embedding(num_codes, code_dim)
        nn.init.uniform_(self.codebook.weight, -1.0 / num_codes, 1.0 / num_codes)

    def forward(self, z: torch.Tensor) -> VQOutput:
        """z: (batch, code_dim). Returns quantized, indices, commitment_loss."""
        # Compute distances to codebook entries
        dists = (
            z.pow(2).sum(dim=-1, keepdim=True)
            - 2 * z @ self.codebook.weight.T
            + self.codebook.weight.pow(2).sum(dim=-1)
        )
        indices = dists.argmin(dim=-1)  # (batch,)
        quantized = self.codebook(indices)  # (batch, code_dim)

        commitment_loss = F.mse_loss(z.detach(), quantized) + F.mse_loss(z, quantized.detach())

        # Straight-through estimator
        quantized_st = z + (quantized - z).detach()
        return VQOutput(quantized_st, indices, commitment_loss)

    def decode_indices(self, indices: torch.Tensor) -> torch.Tensor:
        return self.codebook(indices)


class ResidualVQVAE(nn.Module):
    """Two-level residual VQ-VAE for action discretization.

    Input: (batch, 7) continuous action
    Output: reconstructed action + two codebook indices

    Actions are standardised per dimension inside the module (constant
    buffers filled by the trainer). Without it the gripper channel, which
    swings over the full 0..1 range, dominates the reconstruction loss and
    the millimetre-scale Cartesian deltas never get their own codes. The
    module's interface stays in physical units either way.
    """

    def __init__(self, act_dim: int = 7, hidden: int = 128, code_dim: int = 64,
                 num_codes: int = 128) -> None:
        super().__init__()
        self.act_dim = act_dim
        self.encoder = nn.Sequential(
            nn.Linear(act_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, code_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(code_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, act_dim),
        )
        self.vq1 = VectorQuantizer(num_codes, code_dim)
        self.vq2 = VectorQuantizer(num_codes, code_dim)
        self.register_buffer("act_mean", torch.zeros(act_dim))
        self.register_buffer("act_std", torch.ones(act_dim))

    def set_action_scale(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.act_mean.copy_(mean.detach().to(self.act_mean.dtype))
        self.act_std.copy_(std.detach().clamp_min(1e-4).to(self.act_std.dtype))

    def encode(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode action to residual VQ indices."""
        z = self.encoder((action - self.act_mean) / self.act_std)
        vq1_out = self.vq1(z)
        residual = z - vq1_out.quantized
        vq2_out = self.vq2(residual)
        quantized = vq1_out.quantized + vq2_out.quantized
        loss = vq1_out.commitment_loss + vq2_out.commitment_loss
        return quantized, torch.stack([vq1_out.indices, vq2_out.indices], dim=-1), loss

    def decode(self, quantized: torch.Tensor) -> torch.Tensor:
        return self.decoder(quantized) * self.act_std + self.act_mean

    def decode_indices(self, indices: torch.Tensor) -> torch.Tensor:
        """indices: (batch, 2) -- codebook1 and codebook2 indices."""
        q1 = self.vq1.decode_indices(indices[:, 0])
        q2 = self.vq2.decode_indices(indices[:, 1])
        return self.decode(q1 + q2)

    def forward(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        quantized, indices, vq_loss = self.encode(action)
        recon = self.decode(quantized)
        return recon, indices, vq_loss


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int = 128, n_heads: int = 4) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        att = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        causal_mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        att = att.masked_fill(causal_mask, float("-inf"))
        att = F.softmax(att, dim=-1)
        out = (att @ v).transpose(1, 2).reshape(B, T, C)
        return self.proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int = 128, n_heads: int = 4, mlp_dim: int = 256) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class BehaviorTransformer(nn.Module):
    """GPT-style transformer that predicts VQ action tokens from observations.

    Input: observation sequence (batch, seq_len, obs_dim)
    Output: logits for codebook1 indices and codebook2 indices
    """

    def __init__(self, obs_dim: int = 20, d_model: int = 128, n_heads: int = 4,
                 n_layers: int = 4, mlp_dim: int = 256, num_codes: int = 128,
                 max_seq: int = 16) -> None:
        super().__init__()
        self.obs_proj = nn.Linear(obs_dim, d_model)
        self.pos_emb = nn.Embedding(max_seq, d_model)
        # Observation standardisation, filled by the trainer. The 20 state
        # channels span metres, radians and per-step deltas; feeding them
        # raw makes the projection's job needlessly hard.
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, mlp_dim) for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head_cb1 = nn.Linear(d_model, num_codes)
        self.head_cb2 = nn.Linear(d_model, num_codes)

    def set_obs_scale(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.obs_mean.copy_(mean.detach().to(self.obs_mean.dtype))
        self.obs_std.copy_(std.detach().clamp_min(1e-4).to(self.obs_std.dtype))

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = obs.shape
        pos = torch.arange(T, device=obs.device).unsqueeze(0)
        x = self.obs_proj((obs - self.obs_mean) / self.obs_std) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits_cb1 = self.head_cb1(x)  # (B, T, num_codes)
        logits_cb2 = self.head_cb2(x)
        return logits_cb1, logits_cb2


class VQBeT(nn.Module):
    """Full VQ-BeT: VQ-VAE + Behavior Transformer.

    Input: observation sequence (batch, seq_len, obs_dim)
    Output: continuous action sequence (batch, seq_len, act_dim)
    """

    def __init__(self, obs_dim: int = 20, act_dim: int = 7, num_codes: int = 128) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.vqvae = ResidualVQVAE(act_dim=act_dim, num_codes=num_codes)
        self.transformer = BehaviorTransformer(
            obs_dim=obs_dim, num_codes=num_codes,
        )

    def set_normalisation(self, obs_mean: torch.Tensor, obs_std: torch.Tensor,
                          act_mean: torch.Tensor, act_std: torch.Tensor) -> None:
        """Install the observation/action scaling measured on the training set."""
        self.transformer.set_obs_scale(obs_mean, obs_std)
        self.vqvae.set_action_scale(act_mean, act_std)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Predict actions from observations (inference mode)."""
        logits_cb1, logits_cb2 = self.transformer(obs)
        idx1 = logits_cb1.argmax(dim=-1)
        idx2 = logits_cb2.argmax(dim=-1)
        B, T = idx1.shape
        indices = torch.stack([idx1, idx2], dim=-1)  # (B, T, 2)
        # Decode each timestep
        actions = self.vqvae.decode_indices(indices.reshape(-1, 2))
        return actions.reshape(B, T, self.act_dim)
