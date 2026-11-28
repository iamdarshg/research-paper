"""Core generative apparatus for the identifiability-gap study.

Design rationale
----------------
The scientific question is whether *latent dimension relative to design-manifold
dimension* predicts free-running collapse. That requires a controllable knob, so
everything here is deliberately small, fast and explicit rather than fashionable:

  * a 3D convolutional VAE whose latent width k is the independent variable;
  * a KL weight beta that is the second independent variable (prior matching);
  * a latent denoising diffusion model (DDPM, cosine schedule, noise prediction)
    with a small MLP backbone, conditioned on a learned embedding;
  * deterministic seeded sampling so populations are reproducible.

Training is BCE on binary occupancy. All shapes are binary; no continuous values
are invented.

Conditioning: c = (rotor_count_class, scale_class). Both are *verifiable from the
generated voxel grid itself* using the calibrated descriptor suite, so conditional
response can be measured rather than asserted.
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- VAE
class Encoder(nn.Module):
    def __init__(self, res: int = 48, base: int = 16, latent: int = 32):
        super().__init__()
        c = base
        self.net = nn.Sequential(
            nn.Conv3d(1, c, 3, stride=2, padding=1),      # res/2
            nn.GroupNorm(4, c), nn.SiLU(),
            nn.Conv3d(c, c * 2, 3, stride=2, padding=1),  # res/4
            nn.GroupNorm(4, c * 2), nn.SiLU(),
            nn.Conv3d(c * 2, c * 4, 3, stride=2, padding=1),  # res/8
            nn.GroupNorm(4, c * 4), nn.SiLU(),
            nn.Conv3d(c * 4, c * 4, 3, stride=2, padding=1),  # res/16
            nn.GroupNorm(4, c * 4), nn.SiLU(),
        )
        flat = c * 4 * (res // 16) ** 3
        self.flat = flat
        self.fc = nn.Linear(flat, latent * 2)

    def forward(self, x):
        h = self.net(x).flatten(1)
        mu, logvar = self.fc(h).chunk(2, dim=-1)
        return mu, logvar


class Decoder(nn.Module):
    def __init__(self, res: int = 48, base: int = 16, latent: int = 32):
        super().__init__()
        c = base
        self.res = res
        self.ch = c * 4
        self.sp = res // 16
        self.fc = nn.Linear(latent, self.ch * self.sp ** 3)
        self.net = nn.Sequential(
            nn.ConvTranspose3d(self.ch, c * 4, 3, stride=2, padding=1, output_padding=1),
            nn.GroupNorm(4, c * 4), nn.SiLU(),
            nn.ConvTranspose3d(c * 4, c * 2, 3, stride=2, padding=1, output_padding=1),
            nn.GroupNorm(4, c * 2), nn.SiLU(),
            nn.ConvTranspose3d(c * 2, c, 3, stride=2, padding=1, output_padding=1),
            nn.GroupNorm(4, c), nn.SiLU(),
            nn.ConvTranspose3d(c, 1, 3, stride=2, padding=1, output_padding=1),
        )

    def forward(self, z):
        h = self.fc(z).view(-1, self.ch, self.sp, self.sp, self.sp)
        return self.net(h)


class VAE(nn.Module):
    def __init__(self, res=48, base=16, latent=32):
        super().__init__()
        self.enc = Encoder(res, base, latent)
        self.dec = Decoder(res, base, latent)
        self.latent = latent

    def forward(self, x):
        mu, logvar = self.enc(x)
        return mu, logvar

    def encode(self, x, sample=False):
        mu, logvar = self.enc(x)
        if sample:
            return mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        return mu

    def decode(self, z):
        return self.dec(z)  # logits


# --------------------------------------------------------------------- Diffusion
def cosine_alpha_bar(steps: int, device="cpu", s: float = 0.008):
    t = torch.linspace(0, 1, steps + 1, device=device)
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    ab = f / f[0]
    return ab.clamp(1e-8, 1.0)


class TimeEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        a = t.float()[:, None] * freqs[None]
        return torch.cat([a.sin(), a.cos()], dim=-1)


class Denoiser(nn.Module):
    """Small MLP denoiser over concatenated latent slots.

    The latent is treated as `slots` tokens of width `width` so the same backbone
    can serve any k = slots*width, keeping parameter count nearly constant across
    the latent-dimension sweep. That is essential: the sweep must vary latent
    capacity, not backbone capacity.
    """

    def __init__(self, latent: int, n_cond: int, hidden: int = 512, depth: int = 4):
        super().__init__()
        self.temb = TimeEmb(128)
        self.cemb = nn.Embedding(n_cond, 64)
        d = latent + 128 + 64
        layers = [nn.Linear(d, hidden), nn.SiLU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), nn.SiLU()]
        layers += [nn.Linear(hidden, latent)]
        self.net = nn.Sequential(*layers)

    def forward(self, z, t, c):
        h = torch.cat([z, self.temb(t), self.cemb(c)], dim=-1)
        return self.net(h)


class LatentDiffusion(nn.Module):
    def __init__(self, latent, n_cond, steps=200, hidden=512, depth=4):
        super().__init__()
        self.net = Denoiser(latent, n_cond, hidden, depth)
        self.steps = steps
        self.register_buffer("ab", cosine_alpha_bar(steps))

    def q_sample(self, z0, t, noise):
        a = self.ab[t][:, None]
        return a.sqrt() * z0 + (1 - a).sqrt() * noise

    def loss(self, z0, c):
        B = z0.shape[0]
        t = torch.randint(0, self.steps, (B,), device=z0.device)
        noise = torch.randn_like(z0)
        zt = self.q_sample(z0, t, noise)
        pred = self.net(zt, t.float() / self.steps, c)
        return F.mse_loss(pred, noise)

    @torch.no_grad()
    def sample(self, n, c, device="cuda", guide_w=1.0, null_c=None):
        """DDPM ancestral sampling with optional classifier-free guidance."""
        z = torch.randn(n, self.net.net[0].in_features - 128 - 64, device=device)
        for i in reversed(range(self.steps)):
            t = torch.full((n,), i, device=device, dtype=torch.long)
            tt = t.float() / self.steps
            if guide_w != 1.0 and null_c is not None:
                eps_u = self.net(z, tt, null_c)
                eps_c = self.net(z, tt, c)
                eps = eps_u + guide_w * (eps_c - eps_u)
            else:
                eps = self.net(z, tt, c)
            a = self.ab[i]
            a_prev = self.ab[i - 1] if i > 0 else torch.tensor(1.0, device=device)
            z0 = (z - (1 - a).sqrt() * eps) / a.sqrt()
            if i > 0:
                var = (1 - a_prev) / (1 - a) * (1 - a / a_prev)
                z = a_prev.sqrt() * z0 + (1 - a_prev).sqrt() * eps + var.clamp(min=1e-20).sqrt() * torch.randn_like(z)
            else:
                z = z0
        return z


# ------------------------------------------------------------------------ utils
def set_seed(s: int):
    import random
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def vae_loss(logits, x, mu, logvar, beta):
    bce = F.binary_cross_entropy_with_logits(logits, x, reduction="none").sum(dim=(1, 2, 3, 4))
    kld = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1)
    return bce.mean(), kld.mean(), (bce + beta * kld).mean()


def iou_batch(a: torch.Tensor, b: torch.Tensor, eps=1e-8):
    """IoU between rows of two binary float tensors (already flattened)."""
    a = a.float(); b = b.float()
    inter = a @ b.T
    sa = a.sum(1, keepdim=True)
    sb = b.sum(1, keepdim=True)
    return inter / (sa + sb.T - inter + eps)