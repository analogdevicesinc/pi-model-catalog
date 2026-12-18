# Copyright © 2026 Analog Devices, Inc.
"""Diffusion Policy -- 1D temporal UNet for action-chunk denoising.

Chi et al., "Diffusion Policy" (2023). Low-dimensional variant without a
vision encoder: a Conv1d UNet denoises a 16-step action chunk conditioned on
a joint-state history and a sinusoidal diffusion-timestep embedding.

Architecture (~1.1M params):
    Input: conditioning (8x20=160) + noisy action chunk (16x7=112) + timestep
    Timestep embedding: sinusoidal 128-dim, injected via FiLM
    UNet encoder: Conv1d 64->128->256
    UNet middle: Conv1d 256
    UNet decoder: Conv1d 256->128->64
    Output head: Conv1d 64->7, predicts the noise in the action chunk (16x7)

The network works in a normalised frame. `JointNormalizer` is the front end and
the output decoder: it turns a raw joint-position history in radians into the
160 conditioning numbers, and turns the denoised chunk back into joint commands
in radians. Its constants ship inside the checkpoint, so one checkpoint fully
determines the units on both sides.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

OBS_HORIZON = 8      # joint-state samples the policy conditions on
OBS_DIM = 20         # conditioning channels per sample (see JointNormalizer)
ACT_HORIZON = 16     # action-chunk length
ACT_DIM = 7          # joint commands per action step
STATE_DIM = 14       # raw bimanual joint-position vector
NUM_STEPS = 20       # diffusion steps, training and sampling


class SinusoidalTimestepEmbedding(nn.Module):
    """Map integer diffusion timestep to a 128-dim sinusoidal embedding."""

    def __init__(self, dim: int = 128) -> None:
        super().__init__()
        self.dim = dim
        half = dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half) / half)
        self.register_buffer("freqs", freqs)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """t: (batch,) integer or float timestep."""
        t = t.float().unsqueeze(-1)  # (B, 1)
        args = t * self.freqs  # (B, half)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # (B, dim)
        return self.mlp(emb)


class FiLMCondBlock(nn.Module):
    """Conv1d block with FiLM conditioning from the merged condition vector."""

    def __init__(self, in_ch: int, out_ch: int, kernel: int, cond_dim: int = 128) -> None:
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel, padding=kernel // 2)
        self.norm = nn.GroupNorm(8, out_ch)
        self.act = nn.SiLU()
        self.film_scale = nn.Linear(cond_dim, out_ch)
        self.film_shift = nn.Linear(cond_dim, out_ch)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv(x)
        h = self.norm(h)
        scale = self.film_scale(cond).unsqueeze(-1)
        shift = self.film_shift(cond).unsqueeze(-1)
        h = h * (1 + scale) + shift
        return self.act(h)


class DiffusionPolicyUNet(nn.Module):
    """1D temporal UNet for diffusion-based action denoising.

    Input:
        obs_history: (batch, 8, 20) -- conditioning, from JointNormalizer.encode
        noisy_action: (batch, 16, 7) -- noisy action chunk, normalised units
        timestep: (batch,) -- diffusion timestep index, 0..19

    Output:
        (batch, 16, 7) -- the noise the model reads in `noisy_action`
    """

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        act_dim: int = ACT_DIM,
        obs_horizon: int = OBS_HORIZON,
        act_horizon: int = ACT_HORIZON,
        cond_dim: int = 128,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.obs_horizon = obs_horizon
        self.act_horizon = act_horizon

        # Observation encoder -- flatten conditioning to a vector, project
        obs_flat = obs_horizon * obs_dim
        self.obs_encoder = nn.Sequential(
            nn.Linear(obs_flat, 256),
            nn.SiLU(),
            nn.Linear(256, cond_dim),
        )

        # Timestep embedding
        self.time_emb = SinusoidalTimestepEmbedding(cond_dim)

        # Condition combiner
        self.cond_combine = nn.Sequential(
            nn.Linear(cond_dim * 2, cond_dim),
            nn.SiLU(),
        )

        # Input projection: action channels to initial feature dim
        self.input_proj = nn.Conv1d(act_dim, 64, 1)

        # Encoder
        self.enc1 = FiLMCondBlock(64, 64, kernel=5, cond_dim=cond_dim)
        self.down1 = nn.Conv1d(64, 64, 3, stride=2, padding=1)
        self.enc2 = FiLMCondBlock(64, 128, kernel=3, cond_dim=cond_dim)
        self.down2 = nn.Conv1d(128, 128, 3, stride=2, padding=1)
        self.enc3 = FiLMCondBlock(128, 256, kernel=3, cond_dim=cond_dim)

        # Middle
        self.mid = FiLMCondBlock(256, 256, kernel=3, cond_dim=cond_dim)

        # Decoder (with skip connections)
        self.up2 = nn.ConvTranspose1d(256, 128, 4, stride=2, padding=1)
        self.dec2 = FiLMCondBlock(256, 128, kernel=3, cond_dim=cond_dim)  # 128 skip + 128 up
        self.up1 = nn.ConvTranspose1d(128, 64, 4, stride=2, padding=1)
        self.dec1 = FiLMCondBlock(128, 64, kernel=5, cond_dim=cond_dim)  # 64 skip + 64 up

        # Output projection
        self.out_proj = nn.Conv1d(64, act_dim, 1)

    def forward(
        self,
        obs_history: torch.Tensor,
        noisy_action: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        B = noisy_action.shape[0]

        # Build conditioning vector
        obs_flat = obs_history.reshape(B, -1)
        obs_cond = self.obs_encoder(obs_flat)
        time_cond = self.time_emb(timestep)
        cond = self.cond_combine(torch.cat([obs_cond, time_cond], dim=-1))

        # Action to (B, act_dim, act_horizon) for Conv1d
        x = noisy_action.transpose(1, 2)
        x = self.input_proj(x)

        # Encoder
        h1 = self.enc1(x, cond)
        h1d = self.down1(h1)
        h2 = self.enc2(h1d, cond)
        h2d = self.down2(h2)
        h3 = self.enc3(h2d, cond)

        # Middle
        m = self.mid(h3, cond)

        # Decoder with skip connections
        u2 = self.up2(m)
        # Match sizes for skip connection
        if u2.shape[-1] != h2.shape[-1]:
            u2 = u2[..., :h2.shape[-1]]
        d2 = self.dec2(torch.cat([u2, h2], dim=1), cond)
        u1 = self.up1(d2)
        if u1.shape[-1] != h1.shape[-1]:
            u1 = u1[..., :h1.shape[-1]]
        d1 = self.dec1(torch.cat([u1, h1], dim=1), cond)

        out = self.out_proj(d1)
        return out.transpose(1, 2)  # (B, act_horizon, act_dim)


# --------------------------------------------------------------------------- #
# front end and output decoder


NORM_KEYS = (
    "pose_mean", "pose_std", "rate_scale", "partner_mean", "partner_std",
    "delta_mean", "delta_std", "cmd_min", "cmd_max", "max_step",
    "state_min", "state_max", "max_state_step",
)


class JointNormalizer:
    """Front end and output decoder, in the units the robot speaks.

    The policy reads a joint-position history `hist` shaped (batch, 8, 14) in
    radians, oldest sample first: dims 0:7 are the arm the policy commands,
    dims 7:14 are the second arm of the bimanual rig. `encode` turns that into
    the (batch, 8, 20) conditioning tensor the UNet takes, one row per history
    sample:

        channels  0:7   arm joint positions, offset and scaled
        channels  7:14  arm joint rates, sample to sample, scaled
                        (row 0 has no predecessor and carries zeros)
        channels 14:20  the second arm's six arm joints, offset and scaled
                        (its gripper is the one channel the layout drops)

    `decode` runs the other way. The UNet emits a normalised displacement
    chunk; decode scales it, adds the last observed arm pose, and limits the
    result to the joint range and the per-step rate the demonstrations stay
    inside, so the chunk it returns is a commandable joint trajectory in
    radians. Every constant below is carried in the checkpoint.
    """

    def __init__(self, **stats: torch.Tensor) -> None:
        missing = [k for k in NORM_KEYS if k not in stats]
        if missing:
            raise ValueError(f"normalizer is missing {missing}")
        for k in NORM_KEYS:
            setattr(self, k, torch.as_tensor(stats[k], dtype=torch.float32))

    # -- checkpoint plumbing -------------------------------------------------

    @classmethod
    def from_checkpoint(cls, ckpt: dict) -> "JointNormalizer":
        norm = ckpt.get("norm")
        if not norm:
            raise ValueError("checkpoint carries no 'norm' block")
        return cls(**norm)

    def state_dict(self) -> dict:
        return {k: getattr(self, k).clone() for k in NORM_KEYS}

    # -- front end ---------------------------------------------------------- #

    def encode(self, hist: torch.Tensor) -> torch.Tensor:
        """(B, 8, 14) radians -> (B, 8, 20) conditioning."""
        if hist.ndim != 3 or hist.shape[1] != OBS_HORIZON or hist.shape[2] != STATE_DIM:
            raise ValueError(
                f"expected a joint history shaped (B, {OBS_HORIZON}, {STATE_DIM}), "
                f"got {tuple(hist.shape)}")
        h = hist.to(torch.float32)
        arm = h[:, :, :ACT_DIM]
        partner = h[:, :, ACT_DIM:ACT_DIM + 6]
        rate = torch.zeros_like(arm)
        rate[:, 1:, :] = arm[:, 1:, :] - arm[:, :-1, :]
        return torch.cat([
            (arm - self.pose_mean) / self.pose_std,
            rate / self.rate_scale,
            (partner - self.partner_mean) / self.partner_std,
        ], dim=-1)

    def reference_pose(self, hist: torch.Tensor) -> torch.Tensor:
        """The last observed arm pose, which the chunk is measured from."""
        return hist[:, -1, :ACT_DIM].to(torch.float32)

    # -- output decoder ----------------------------------------------------- #

    def decode(self, chunk: torch.Tensor, hist: torch.Tensor) -> torch.Tensor:
        """(B, 16, 7) normalised displacement -> joint commands in radians."""
        ref = self.reference_pose(hist)
        traj = ref.unsqueeze(1) + (chunk.to(torch.float32) * self.delta_std
                                   + self.delta_mean)
        return self.limit(traj, ref)

    def limit(self, traj: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        """Hold the chunk inside the joint range and the per-step rate limit."""
        out = torch.empty_like(traj)
        prev = ref
        for i in range(traj.shape[1]):
            step = torch.clamp(traj[:, i] - prev, -self.max_step, self.max_step)
            prev = torch.clamp(prev + step, self.cmd_min, self.cmd_max)
            out[:, i] = prev
        return out

    def clipped_fraction(self, traj: torch.Tensor, hist: torch.Tensor) -> float:
        """Share of chunk values the limiter moved. 0.0 means it never bound."""
        ref = self.reference_pose(hist)
        raw = ref.unsqueeze(1) + (traj.to(torch.float32) * self.delta_std
                                  + self.delta_mean)
        return float((self.limit(raw, ref) - raw).abs().gt(1e-6).float().mean())

    # -- input plausibility ------------------------------------------------- #

    def check(self, hist: torch.Tensor) -> list[str]:
        """Reasons this history is not a joint-position history, if any.

        A policy that accepts any array silently will command a real arm from a
        mis-wired sensor. These two limits are what the demonstrations obey: a
        joint-angle range and a sample-to-sample rate.
        """
        problems = []
        h = torch.as_tensor(hist, dtype=torch.float32)
        if not torch.isfinite(h).all():
            problems.append("history contains NaN or Inf")
            return problems
        lo = torch.cat([self.state_min, self.state_min[:6]]).to(h.device)
        hi = torch.cat([self.state_max, self.state_max[:6]]).to(h.device)
        below = (h[:, :, :STATE_DIM - 1] < lo).any()
        above = (h[:, :, :STATE_DIM - 1] > hi).any()
        if bool(below) or bool(above):
            problems.append(
                "joint angles outside the range the demonstrations span "
                f"({float(lo.min()):+.2f} to {float(hi.max()):+.2f} rad): "
                f"saw {float(h.min()):+.2f} to {float(h.max()):+.2f}")
        if h.shape[1] > 1:
            step = (h[:, 1:, :STATE_DIM] - h[:, :-1, :STATE_DIM]).abs().max()
            if float(step) > float(self.max_state_step.max()):
                problems.append(
                    "sample-to-sample joint change "
                    f"{float(step):.3f} rad exceeds the {float(self.max_state_step.max()):.3f} rad "
                    "a joint can move between samples")
        return problems


# --------------------------------------------------------------------------- #
# diffusion schedule and sampler


class DDPMScheduler:
    """Cosine-schedule DDPM, 20 steps, used for training and for sampling.

    The schedule terminates at near-zero signal: `alphas_cumprod[-1]` is about
    2e-4, so the noisiest input the model trains on is 0.016*x0 + 1.000*eps and
    the reverse process can start from N(0, I), which is where `denoise_loop`
    starts it. A schedule whose forward process stops short of noise cannot be
    reversed from noise, and the sampler would spend every step trying to walk
    back to a distribution it was never near.
    """

    def __init__(self, num_steps: int = NUM_STEPS, cosine_s: float = 0.008,
                 max_beta: float = 0.99):
        self.num_steps = num_steps
        i = torch.arange(num_steps + 1, dtype=torch.float64) / num_steps
        f = torch.cos((i + cosine_s) / (1.0 + cosine_s) * math.pi / 2.0) ** 2
        bar = f / f[0]
        betas = (1.0 - bar[1:] / bar[:-1]).clamp(0.0, max_beta)
        alphas = 1.0 - betas
        self.betas = betas.float()
        self.alphas = alphas.float()
        self.alphas_cumprod = torch.cumprod(alphas, dim=0).float()

    def add_noise(self, x0: torch.Tensor, noise: torch.Tensor,
                  t: torch.Tensor | int) -> torch.Tensor:
        """Forward process at timestep(s) t."""
        if not torch.is_tensor(t):
            t = torch.full((x0.shape[0],), int(t), dtype=torch.long)
        ab = self.alphas_cumprod.to(x0.device)[t.to(x0.device)]
        ab = ab.reshape(-1, *([1] * (x0.ndim - 1)))
        return ab.sqrt() * x0 + (1.0 - ab).sqrt() * noise

    @torch.inference_mode()
    def denoise_loop(
        self,
        model: DiffusionPolicyUNet,
        obs_history: torch.Tensor,
        shape: tuple,
        device: str = "cpu",
        generator: torch.Generator | None = None,
    ) -> list[torch.Tensor]:
        """Run the reverse process. Returns every intermediate, x_T first.

        This is a sampler: it starts from Gaussian noise and injects more at
        every step, so two calls give two different action chunks from the same
        observation. Pass a seeded `generator` to pin the draw.
        """
        x = torch.randn(shape, device=device, generator=generator)
        intermediates = [x.clone()]

        for t_idx in reversed(range(self.num_steps)):
            t = torch.full((shape[0],), t_idx, device=device, dtype=torch.long)
            pred_noise = model(obs_history, x, t)

            alpha = self.alphas[t_idx]
            alpha_bar = self.alphas_cumprod[t_idx]
            beta = self.betas[t_idx]

            # DDPM posterior mean
            x = (1 / alpha.sqrt()) * (x - (beta / (1 - alpha_bar).sqrt()) * pred_noise)

            if t_idx > 0:
                # randn_like takes no generator, so name the shape explicitly.
                noise = torch.randn(x.shape, device=x.device, dtype=x.dtype,
                                    generator=generator)
                x = x + beta.sqrt() * noise

            intermediates.append(x.clone())

        return intermediates
