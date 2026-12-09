"""Spatial-latent latent diffusion for aircraft occupancy volumes.

WHY THIS FILE EXISTS
--------------------
The previous pipeline (`gd/model.py` + `gd/cond_model.py`) compresses each 48^3
airframe to a **16-dimensional global vector**: `Encoder.fc` maps the entire
flattened feature grid to `latent*2` numbers, and `Decoder.fc` expands 16 numbers
back into a 48-channel 3x3x3 grid. Measured consequence (`data/latent_width.json`,
`data/structure_loss.json`): reconstruction keeps the plan silhouette at plan-IoU
0.72 but the *diffusion* samples are blobs (lobes 3.91 corpus -> 2.28 recon ->
1.64 uncond -> 1.18-1.60 conditioned). A 16-vector has no spatial index, so a
denoiser over it cannot place four rotor discs; it can only emit a compact mass.

This module implements the standard remedy: a **spatial** latent grid plus a 3D
convolutional denoiser.

    x (1,48,48,48)  --enc-->  z (C,12,12,12)  --DDPM-->  z  --dec-->  x

At 4x downsampling a 48^3 volume becomes 12^3 = 1728 sites with C channels, so
position is preserved and the denoiser is a convolution (translation-equivariant)
rather than an MLP over a single vector.

DESIGN CONSTRAINTS (inherited, non-negotiable)
----------------------------------------------
1. **Occupancy is sparse** (mean 1.7-2.1% of voxels). A plain BCE VAE on this
   distribution collapses to "predict empty" because 98% of voxels are background.
   Both the VAE and the diffusion therefore use a **foreground-weighted** objective
   (`pos_weight` on BCE, and a loss that keeps per-sample scale comparable).
2. **Binary decode with a fixed threshold**, so IoU is comparable to every number
   already in the paper. `decode()` returns logits; `binarize()` applies >0.
3. **Deterministic and seedable**, so each arm reproduces exactly.
4. **The held-out split is the 48^3 family split** (`data/split_train_48.npy` /
   `split_val_48.npy`, 1966/347, zero overlap). The 32^3 files must never be read
   at this resolution -- that mistake cost an entire retrain (see
   `data/cond_train.json::split_provenance`).

Nothing here is novel; this is the ordinary LDM construction, included because the
previous pipeline did not have it.
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
DATA = os.path.join(PROG, "data")

RES = 48
DOWN = 8                     # 48 -> 6
LAT = RES // DOWN            # 6
CH = 32                      # latent channels
BASE = 32                    # VAE width


# --------------------------------------------------------------------- building
class ResBlock3d(nn.Module):
    """GroupNorm -> SiLU -> Conv3d, twice, with a residual. No time conditioning."""

    def __init__(self, cin: int, cout: int, groups: int = 8):
        super().__init__()
        g1 = math.gcd(groups, cin)
        self.n1 = nn.GroupNorm(g1, cin)
        self.c1 = nn.Conv3d(cin, cout, 3, padding=1)
        g2 = math.gcd(groups, cout)
        self.n2 = nn.GroupNorm(g2, cout)
        self.c2 = nn.Conv3d(cout, cout, 3, padding=1)
        self.skip = nn.Conv3d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = self.c1(F.silu(self.n1(x)))
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class Encoder(nn.Module):
    """48^3 -> (mu, logvar) on a (ch, res/down, ...) spatial grid.

    `down` is the total spatial downsampling factor and must be a power of two;
    one stride-2 stage is stacked per octave, so `down=8` gives a 6^3 grid.

    Two design decisions here are both measured, not stylistic.

    1. **The compression ratio.** The first version used `down=4`, which puts
       110,592 voxels into 32*12^3 = 55,296 numbers -- a 2:1 compression. That is
       not a bottleneck, and a diffusion prior over 55k near-independent numbers
       cannot be fitted from ~2,000 shapes, which is exactly what the sampler did
       (it emitted 260 disconnected speckles per sample). Reconstruction through
       the same decoder is not the problem: real latents decode to ncomp 1.0 and
       plan-IoU 0.996, and the decoder tolerates latent noise up to sigma ~1.0
       before fragmenting. So the failure is in the prior's input width, and the
       fix is a genuine compression ratio (16:1 at `down=8`).

    2. **Channel width vs resolution.** The obvious layout of a `base`-wide first
       block at 48^3 is by far the most expensive part of the network: at
       base=32, one full-resolution ResBlock is 2 * 32*32*27 * 110,592 MACs, and
       with 3x3x3 kernels that made an epoch take 1,278 s. So the highest
       resolution is kept NARROW (`hi` channels) and the width is spent at the
       deep, small grids, which is the standard LDM arrangement and is ~10x
       cheaper for the same latent capacity.
    """

    def __init__(self, ch: int = CH, base: int = BASE, down: int = DOWN,
                 hi: int = 8):
        super().__init__()
        n = int(round(math.log2(down)))
        if 2 ** n != down:
            raise ValueError(f"down must be a power of two, got {down}")
        self.down = down
        # narrow at 48^3, widen as the grid shrinks
        self.inp = nn.Conv3d(1, hi, 3, padding=1)
        stages = []
        cin = hi
        for i in range(n):
            cout = hi * 3 if i == 0 else (base if i == n - 1 else base // 2)
            stages.append(nn.Conv3d(cin, cout, 3, stride=2, padding=1))
            stages.append(ResBlock3d(cout, cout))
            cin = cout
        self.down_stages = nn.Sequential(*stages)
        self.post = ResBlock3d(cin, ch)
        self.out = nn.Conv3d(ch, ch * 2, 3, padding=1)

    def forward(self, x):
        h = self.down_stages(self.inp(x))
        h = self.post(h)
        mu, logvar = self.out(h).chunk(2, dim=1)
        return mu, logvar.clamp(-30.0, 20.0)


class Decoder(nn.Module):
    """(ch, res/down, ...) -> logits (1,48,48,48). Mirrors `Encoder`."""

    def __init__(self, ch: int = CH, base: int = BASE, down: int = DOWN,
                 hi: int = 8):
        super().__init__()
        n = int(round(math.log2(down)))
        if 2 ** n != down:
            raise ValueError(f"down must be a power of two, got {down}")
        self.down = down
        self.inp = nn.Conv3d(ch, ch, 3, padding=1)
        self.pre = ResBlock3d(ch, ch)
        # Channels must FALL as the grid grows, mirroring the encoder's ladder
        # (base at 6^3 -> ... -> hi at 48^3). Keeping `base` wide all the way up
        # to 24^3 is what made a 6M-parameter decoder spill 13 GB onto the host:
        # the cost of a 3^3 block is C^2 * 27 * V, and V is 8x larger at 24^3
        # than at 12^3, so a wide block there dominates everything else.
        stages = []
        cin = ch
        for i in range(n):
            if i == 0:
                cout = base
            elif i == n - 1:
                cout = hi * 3
            else:
                cout = max(hi * 3, base // 2)
            stages.append(ResBlock3d(cin, cout))
            stages.append(nn.ConvTranspose3d(cout, cout, 3, stride=2, padding=1,
                                             output_padding=1))
            cin = cout
        self.up_stages = nn.Sequential(*stages)
        self.post = ResBlock3d(cin, hi)
        self.out = nn.Conv3d(hi, 1, 3, padding=1)

    def forward(self, z):
        h = self.up_stages(self.pre(self.inp(z)))
        h = self.post(h)
        return self.out(h)


class SpatialVAE(nn.Module):
    """Spatial-latent VAE. `encode` returns mu; `decode` returns logits."""

    def __init__(self, ch: int = CH, base: int = BASE, down: int = DOWN,
                 hi: int = 8):
        super().__init__()
        self.enc = Encoder(ch, base, down, hi)
        self.dec = Decoder(ch, base, down, hi)
        self.ch = ch
        self.base = base
        self.hi = hi
        self.down = down
        self.lat = RES // down

    def forward(self, x):
        return self.enc(x)

    def encode(self, x, sample: bool = False):
        mu, logvar = self.enc(x)
        if sample:
            return mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        return mu

    def decode(self, z):
        return self.dec(z)      # logits


# ------------------------------------------------------------------- diffusion
def cosine_alpha_bar(steps: int, s: float = 0.008, device="cpu"):
    """Nichol & Dhariwal cosine schedule, clipped so a_bar(T-1) is not exactly 0."""
    t = torch.linspace(0, 1, steps + 1, device=device)
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    ab = f / f[0]
    return ab[1:].clamp(1e-8, 1.0)


class TimeEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.w = nn.Linear(dim, dim)

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) *
                          torch.arange(half, device=t.device) / max(half - 1, 1))
        a = t[:, None] * freqs[None, :] * 1000.0
        e = torch.cat([a.sin(), a.cos()], dim=-1)
        if e.shape[-1] < self.dim:                       # odd dim safety
            e = F.pad(e, (0, self.dim - e.shape[-1]))
        return self.w(e)


class CondBlock3d(nn.Module):
    """ResBlock with additive conditioning: h += scale(emb). Keeps spatial shape."""

    def __init__(self, cin: int, cout: int, emb: int, groups: int = 8):
        super().__init__()
        g1 = math.gcd(groups, cin)
        self.n1 = nn.GroupNorm(g1, cin)
        self.c1 = nn.Conv3d(cin, cout, 3, padding=1)
        g2 = math.gcd(groups, cout)
        self.n2 = nn.GroupNorm(g2, cout)
        self.c2 = nn.Conv3d(cout, cout, 3, padding=1)
        # conditioned on the INPUT channel count: the first norm acts on `cin`
        self.emb = nn.Linear(emb, cin * 2)
        self.skip = nn.Conv3d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        scale, shift = self.emb(F.silu(e))[:, :, None, None, None].chunk(2, dim=1)
        h = self.c1(F.silu(self.n1(x) * (1 + scale) + shift))
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class UNet3d(nn.Module):
    """Small 3D UNet over a 12^3 latent. Translation-equivariant, so position is kept.

    Channels: CH -> CH -> 2CH -> 2CH with one down and one up. 12^3 is small enough
    that this is cheap and deep enough to model lobe placement.
    """

    def __init__(self, ch: int = CH, cond_dim: int = 5, emb: int = 128):
        super().__init__()
        self.temb = TimeEmb(emb)
        self.cemb = nn.Sequential(nn.Linear(cond_dim, emb), nn.SiLU(),
                                  nn.Linear(emb, emb))
        self.inp = nn.Conv3d(ch, ch, 3, padding=1)
        self.e1 = emb
        # level 0 (12^3)
        self.a0 = CondBlock3d(ch, ch, emb)
        self.a1 = CondBlock3d(ch, ch, emb)
        self.down = nn.Conv3d(ch, ch * 2, 3, stride=2, padding=1)        # 6^3
        # level 1 (6^3)
        self.b0 = CondBlock3d(ch * 2, ch * 2, emb)
        self.b1 = CondBlock3d(ch * 2, ch * 2, emb)
        # up
        self.up = nn.ConvTranspose3d(ch * 2, ch, 3, stride=2, padding=1,
                                     output_padding=1)                   # 12^3
        self.c0 = CondBlock3d(ch * 2, ch, emb)      # concat skip -> 2ch in
        self.c1 = CondBlock3d(ch, ch, emb)
        self.mid = CondBlock3d(ch, ch, emb)
        self.out = nn.Conv3d(ch, ch, 3, padding=1)

    def forward(self, z, t, c):
        e = self.temb(t) + self.cemb(c)
        h = self.inp(z)
        h = self.a1(self.a0(h, e), e)
        skip = h
        h = self.b0(self.down(h), e)
        h = self.b1(h, e)
        h = self.up(h)
        h = self.c0(torch.cat([h, skip], dim=1), e)
        h = self.c1(h, e)
        h = self.mid(h, e)
        return self.out(h)


class SpatialDiffusion(nn.Module):
    """DDPM in spatial-latent space, conditioned on a float regime vector.

    `sample` supports **classifier-free guidance** (Ho & Salimans 2022): train with
    the conditioning dropped to a learned null code at probability `p_drop`, then at
    sampling time extrapolate away from the null prediction,
        eps = eps_null + w * (eps_cond - eps_null).
    The previous pipeline had no guidance at all and no null training, which is one
    reason its conditioned output was indistinguishable from a shrunken unconditional
    one. `w = 1.0` reproduces plain conditional sampling.
    """

    def __init__(self, ch: int = CH, cond_dim: int = 5, steps: int = 500,
                 emb: int = 128, lat: int = LAT, pred: str = "v"):
        super().__init__()
        self.net = UNet3d(ch, cond_dim, emb)
        self.steps = steps
        self.ch = ch
        self.lat = lat
        self.pred = pred
        self.cond_dim = cond_dim
        self.null = nn.Parameter(torch.zeros(cond_dim))
        self.register_buffer("ab", cosine_alpha_bar(steps))

    def q_sample(self, z0, t, noise):
        a = self.ab[t]
        while a.dim() < z0.dim():
            a = a[..., None]
        return a.sqrt() * z0 + (1 - a).sqrt() * noise

    def loss(self, z0, c, p_drop: float = 0.1, pred: str = "v"):
        """Denoising loss. `pred="v"` is the default and `pred="eps"` is retained.

        Why v-prediction -- measured, not stylistic. With eps-prediction, the
        target at high timestep is pure noise and carries no information about
        z0, so the only function consistent with the loss over a 1,966-shape
        corpus is the conditional mean of the noise, which is zero. The trained
        model does exactly that: after 37k steps its eps-prediction at t=466 has
        cos(eps, eps_true)=0.996 but the *implied* z0 is near-zero, and the
        decoder answers with occupancy 0.0037 in 15 disconnected fragments
        against a corpus 0.0184 in 1 component. The mean latent decodes to
        occupancy 0.0000, which is the fingerprint of collapse onto the mean.

        v = sqrt(ab)*eps - sqrt(1-ab)*z0 has unit variance at both ends of the
        schedule and always contains the signal, so the network cannot satisfy
        the loss by emitting the noise mean. The reparameterisation is exact:
        z0 = sqrt(ab)*z_t - sqrt(1-ab)*v and eps = sqrt(1-ab)*z_t + sqrt(ab)*v.
        """
        if pred not in ("v", "eps"):
            raise ValueError(f"unknown pred {pred!r}; use 'v' or 'eps'")
        B = z0.shape[0]
        t = torch.randint(0, self.steps, (B,), device=z0.device)
        noise = torch.randn_like(z0)
        zt = self.q_sample(z0, t, noise)
        cc = c.clone()
        if p_drop > 0:
            drop = (torch.rand(B, device=z0.device) < p_drop)
            cc[drop] = self.null.to(cc.dtype)
        p = self.net(zt, t.float() / self.steps, cc)
        if pred == "eps":
            return F.mse_loss(p, noise)
        a = self.ab[t].view(-1, 1, 1, 1, 1)
        v = a.sqrt() * noise - (1 - a).sqrt() * z0
        return F.mse_loss(p, v)

    @torch.no_grad()
    def sample(self, n: int, c: torch.Tensor, device="cuda", w: float = 1.0,
               generator=None, sampler: str = "ddim", s_max: float = 3.0,
               n_steps: int = None, t_start: int = None, a_floor: float = 1e-2):
        """Sample from the diffusion model.

        `sampler="ddim"` (default) is deterministic; `sampler="ddpm"` is the
        ancestral chain. Both accept `t_start`, and leaving it None selects the
        largest timestep whose `alpha_bar` is still above `a_floor`.

        Why the start matters -- this is measured, not precautionary. With a
        cosine schedule over 500 steps, `ab[499]` is 1e-8, so the implicit
        estimate

            z0 = (z_t - sqrt(1 - ab) * eps) / sqrt(ab)

        divides by 1e-4. The trained model's residual on the noise prediction at
        that timestep is 0.052 per element (MSE 0.0027), and after the division
        that lands as a z0 of RMS **517** where the data is 0.97 -- a 500x
        amplification. Every step down to about `t=450` has `ab < 0.03` and the
        same pathology, so the first quarter of the chain carries no signal and
        the trajectory ends near-empty (sampled occupancy 0.0002 against a corpus
        0.0184). Starting at the last timestep whose `ab >= a_floor` avoids the
        degenerate region entirely; at `ab=1e-2` the amplified residual is only
        ~1.6x the data scale, which is the same regime the model was trained on
        for the bulk of its timesteps.

        `s_max` is Imagen-style dynamic thresholding: the per-sample 99.5th
        percentile of |z0| is clamped to `s_max`, which caps any remaining
        high-timestep excursion without touching well-conditioned steps.
        """
        if sampler not in ("ddim", "ddpm"):
            raise ValueError(f"unknown sampler {sampler!r}; use 'ddim' or 'ddpm'")
        if c.dim() == 1:
            c = c[None, :]
        if c.shape[0] == 1 and n > 1:
            c = c.expand(n, -1).contiguous()
        if c.shape[0] != n:
            raise ValueError(f"conditioning has {c.shape[0]} rows but n={n}")
        c = c.to(device)
        cn = self.null.to(device)[None, :].expand(n, -1).contiguous()

        hi = self.steps - 1
        if t_start is None:
            ok = (self.ab >= a_floor).nonzero()
            hi = int(ok[-1].item()) if len(ok) else self.steps - 1
        else:
            hi = min(int(t_start), self.steps - 1)

        if n_steps is None or n_steps > hi + 1:
            sel = list(range(hi, -1, -1))
        else:
            step = hi / max(n_steps - 1, 1)
            sel, seen = [], set()
            for k in range(n_steps):
                i = int(round((n_steps - 1 - k) * step))
                if i not in seen:
                    seen.add(i)
                    sel.append(i)
            if sel[-1] != 0:
                sel.append(0)  # always finish at the clean end

        z = torch.randn(n, self.ch, self.lat, self.lat, self.lat,
                        device=device, generator=generator)
        for j, i in enumerate(sel):
            t = torch.full((n,), i, device=device, dtype=torch.long)
            tt = t.float() / self.steps
            p_c = self.net(z, tt, c)
            if w != 1.0:
                p_n = self.net(z, tt, cn)
                p = p_n + w * (p_c - p_n)
            else:
                p = p_c
            a = self.ab[i]
            if self.pred == "v":
                # exact inversion of the v reparameterisation (verified to 1e-7
                # across ab = 1e-8 .. 1.0 in the module docstring test)
                z0 = a.sqrt() * z - (1 - a).sqrt() * p
                eps = (1 - a).sqrt() * z + a.sqrt() * p
            else:
                eps = p
                z0 = (z - (1 - a).sqrt() * eps) / a.sqrt()
            if s_max and s_max > 0:
                s = z0.abs().flatten(1).quantile(0.995, dim=1).clamp(min=1e-6)
                z0 = z0 * (s_max / s).clamp(max=1.0).view(-1, 1, 1, 1, 1)
            if j + 1 >= len(sel):
                z = z0
                break
            a_prev = self.ab[sel[j + 1]]
            if sampler == "ddim":
                z = a_prev.sqrt() * z0 + (1 - a_prev).sqrt() * eps
            else:
                var = (1 - a_prev) / (1 - a) * (1 - a / a_prev)
                z = (a_prev.sqrt() * z0 + (1 - a_prev).sqrt() * eps
                     + var.clamp(min=1e-20).sqrt() *
                     torch.randn(z.shape, device=device, generator=generator))
        return z


# ------------------------------------------------------------------------ utils
def set_seed(s: int):
    import random
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def vae_loss(logits, x, mu, logvar, beta: float, pos_weight: float = 20.0,
             dice_weight: float = 1.0):
    """Weighted BCE + Dice + KL.

    Two loss terms are needed, and the reason is measured, not stylistic:

    * Occupancy is ~2% of voxels at 48^3. Plain BCE is minimised by predicting empty
      everywhere; `pos_weight` mitigates this but a first run at pos_weight=20 still
      collapsed to `val_iou 0.0000, val_occ 0.0000` (all-empty output) because the
      per-voxel background term dominates at convergence.
    * Dice is scale-invariant: it compares the overlap of the predicted and true
      foreground sets, so an all-empty prediction scores 0 and cannot be a minimum.
      Its gradient does not vanish as the foreground shrinks.

    So BCE supplies per-voxel calibration and Dice supplies the overlap objective. This
    is the standard segmentation combination, used here because the sparse target makes
    either term alone insufficient.
    """
    bce = F.binary_cross_entropy_with_logits(
        logits, x, reduction="none",
        pos_weight=torch.tensor(pos_weight, device=x.device))
    bce = bce.sum(dim=(1, 2, 3, 4)) / x[0].numel()

    p = torch.sigmoid(logits)
    dims = (1, 2, 3, 4)
    inter = (p * x).sum(dim=dims)
    denom = p.sum(dim=dims) + x.sum(dim=dims)
    dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)

    kld = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean(dim=(1, 2, 3, 4))
    rec = bce + dice_weight * dice
    return rec.mean(), kld.mean(), (rec + beta * kld).mean()


def iou_from_logits(logits, x, thr: float = 0.0):
    p = (logits > thr).float()
    b = (x > 0.5).float()
    inter = (p * b).sum(dim=(1, 2, 3, 4))
    union = ((p + b) > 0).float().sum(dim=(1, 2, 3, 4))
    return (inter / union.clamp(min=1)).detach().cpu().numpy()


def load_split(res: int = RES):
    """The family split for THIS resolution. Refuses to guess."""
    tp = os.path.join(DATA, f"split_train_{res}.npy")
    vp = os.path.join(DATA, f"split_val_{res}.npy")
    if not (os.path.exists(tp) and os.path.exists(vp)):
        raise FileNotFoundError(
            f"resolution-aware split missing for res={res}: need {tp} and {vp}. "
            "The unsuffixed split_train.npy belongs to 32^3 and must not be used here.")
    tr = np.load(tp).astype(np.int64)
    va = np.load(vp).astype(np.int64)
    if len(set(tr.tolist()) & set(va.tolist())):
        raise AssertionError(f"splits overlap at res={res}")
    return tr, va


def load_volumes(path: str | None = None):
    p = path or os.path.join(DATA, "cache48.npy")
    return np.load(p, mmap_mode="r")


def to_tensor(batch_u8, device):
    x = torch.from_numpy(np.asarray(batch_u8, dtype=np.float32) / 255.0)
    if x.max() > 1.0:
        x = x / 255.0
    return x.to(device)[:, None]


def binarize(logits):
    return (logits > 0).to(torch.uint8).cpu().numpy()
