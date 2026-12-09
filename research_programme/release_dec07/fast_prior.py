"""Fast-iteration diffusion prior for the 48^3 multirotor corpus.

Why a new model instead of fixing the old one:

* The frozen UNet feeds `z` through a 6^3 bottleneck and never adds it back, which is
  wrong for a residual quantity.
* Training it costs ~30 s/epoch because it runs on 96 x 6^3 latents through the old
  driver with the whole corpus loaded through the gd package.
* Real designs are ONE connected, flat, six-armed body with a solid hub. The new model
  should be judged on producing that, not on reconstruction IoU.

Design, chosen for speed and for coherence:

* Denoise in the SAME 96 x 6^3 latent space as the existing VAE, so the pretrained
  decoder can be reused without retraining it (it is known good: real latents decode
  to 1.0 component, 2.1 % occupancy).
* A wider-but-shallow 3D UNet with an explicit residual head (adds `z` back to the
  prediction) so the network learns a correction, not the identity.
* Smaller batch + more steps per second; bf16 autocast on Ampere+ to roughly double
  throughput without changing numerics much.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TimeEmbed(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.proj = nn.Sequential(nn.Linear(dim, dim * 4), nn.SiLU(), nn.Linear(dim * 4, dim))

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / max(half - 1, 1))
        a = t[:, None] * freqs[None, :]
        return self.proj(torch.cat([a.sin(), a.cos()], dim=-1))


class Block(nn.Module):
    """GroupNorm -> SiLU -> Conv, twice, with a skip. Conditioning is additive."""

    def __init__(self, cin: int, cout: int, emb: int):
        super().__init__()
        self.n1 = nn.GroupNorm(math.gcd(8, cin), cin)
        self.c1 = nn.Conv3d(cin, cout, 3, padding=1)
        self.n2 = nn.GroupNorm(math.gcd(8, cout), cout)
        self.c2 = nn.Conv3d(cout, cout, 3, padding=1)
        # modulation is applied at the block input, i.e. on `cin` channels
        self.emb = nn.Linear(emb, cin * 2)
        self.skip = nn.Conv3d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        g, b = self.emb(F.silu(e))[:, :, None, None, None].chunk(2, dim=1)
        h = self.c1(F.silu(self.n1(x) * (1 + g) + b))
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class FastUNet(nn.Module):
    """6^3 latent UNet with a direct residual path. ~2-3M params, single GPU friendly."""

    def __init__(self, ch: int = 96, cond_dim: int = 5, emb: int = 256, pred: str = 'v'):
        super().__init__()
        self.ch, self.cond_dim, self.emb, self.pred = ch, cond_dim, emb, pred
        self.temb = TimeEmbed(emb)
        self.cemb = nn.Sequential(nn.Linear(cond_dim, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.inp = nn.Conv3d(ch, ch, 3, padding=1)
        self.e0 = Block(ch, ch, emb)
        self.down = nn.Conv3d(ch, ch * 2, 3, stride=2, padding=1)
        self.m0 = Block(ch * 2, ch * 2, emb)
        self.m1 = Block(ch * 2, ch * 2, emb)
        self.up = nn.ConvTranspose3d(ch * 2, ch, 3, stride=2, padding=1, output_padding=1)
        self.u0 = Block(ch * 2, ch, emb)
        self.u1 = Block(ch, ch, emb)
        self.out = nn.Conv3d(ch, ch, 3, padding=1)
        # Residual head: zero-initialised identity from the noisy latent to the prediction.
        self.res = nn.Conv3d(ch, ch, 1)
        nn.init.zeros_(self.res.weight)
        nn.init.zeros_(self.res.bias)

    def forward(self, z, t, c):
        e = self.temb(t) + self.cemb(c)
        h = self.e0(self.inp(z), e)
        skip = h
        h = self.m0(self.down(h), e)
        h = self.m1(h, e)
        h = self.u0(torch.cat([self.up(h), skip], dim=1), e)
        h = self.u1(h, e)
        return self.out(h) + self.res(z)


class Diffusion(nn.Module):
    """Cosine-schedule v-prediction diffusion with classifier-free guidance support."""

    def __init__(self, steps: int = 500, ch: int = 96, cond_dim: int = 5, emb: int = 256, lat: int = 6):
        super().__init__()
        self.net = FastUNet(ch=ch, cond_dim=cond_dim, emb=emb)
        self.steps, self.ch, self.lat, self.cond_dim = steps, ch, lat, cond_dim
        self.pred = 'v'
        self.null = nn.Parameter(torch.zeros(cond_dim))
        t = torch.linspace(0, 1, steps + 1)
        f = torch.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
        ab = (f / f[0])[1:].clamp(1e-8, 1.0)
        self.register_buffer('ab', ab)

    def q_sample(self, z0, t, noise):
        a = self.ab[t]
        while a.dim() < z0.dim():
            a = a[..., None]
        return a.sqrt() * z0 + (1 - a).sqrt() * noise

    def x0_consistency(self, p, zt, t, radius: int = 1):
        """Soft connectivity term on the implied clean volume, used during training only.

        Plain MSE over the v-target is minimised by the conditional mean over layouts;
        when the corpus contains several radial arrangements the mean renders as loose
        islands and closed rings. This term asks that the implied x0 be locally smooth
        where it is well above zero, which merges nearby islands without changing where
        mass sits. Deterministic: a fixed 3x3x3 mean filter, no random sampling.
        """
        a = self.ab[t].view(-1, 1, 1, 1, 1)
        x0 = a.sqrt() * zt - (1 - a).sqrt() * p
        k = 2 * radius + 1
        box = F.avg_pool3d(x0, k, stride=1, padding=radius)
        w = (x0 > 0.5).float()
        return (w * (x0 - box).abs()).sum() / w.sum().clamp(min=1.0)

    def loss(self, z0, c, p_drop: float = 0.15, unconditional: bool = False,
             conn_weight: float = 0.0):
        b = z0.shape[0]
        t = torch.randint(0, self.steps, (b,), device=z0.device)
        noise = torch.randn_like(z0)
        zt = self.q_sample(z0, t, noise)
        cc = c.clone()
        if unconditional:
            # Unconditional mode: the conditioning term carries no information, so the
            # null branch is always used. Used when the surrogate conditioning is too
            # weak to stabilise a generator in this latent space.
            cc[:] = self.null.to(cc.dtype)
        elif p_drop > 0:
            drop = torch.rand(b, device=z0.device) < p_drop
            cc[drop] = self.null.to(cc.dtype)
        p = self.net(zt, t.float() / self.steps, cc)
        a = self.ab[t].view(-1, 1, 1, 1, 1)
        v = a.sqrt() * noise - (1 - a).sqrt() * z0
        base = F.mse_loss(p, v)
        if conn_weight:
            base = base + conn_weight * self.x0_consistency(p, zt, t)
        return base

    @torch.no_grad()
    def sample(self, n, c, device='cuda', w: float = 1.0, generator=None, n_steps: int = 20,
               s_max: float = 6.0, a_floor: float = 0.01, t_start: int | None = None,
               temp: float = 1.0):
        c = c.to(device)
        if c.dim() == 1:
            c = c[None, :]
        if c.shape[0] == 1 and n > 1:
            c = c.expand(n, -1).contiguous()
        cn = self.null[None, :].expand(n, -1).contiguous()
        ok = (self.ab >= a_floor).nonzero()
        hi = int(ok[-1].item()) if len(ok) else self.steps - 1
        # `t_start` overrides the a_floor-derived start. At high t the initial noise
        # overwhelms the data signal (measured: noise_norm > signal_norm by t~250 on
        # this cosine schedule), so starting later is an explicit, testable choice.
        if t_start is not None:
            hi = min(int(t_start), self.steps - 1)
        step = hi / max(n_steps - 1, 1)
        sel, seen = [], set()
        for k in range(n_steps):
            i = int(round((n_steps - 1 - k) * step))
            if i not in seen:
                seen.add(i)
                sel.append(i)
        if sel[-1] != 0:
            sel.append(0)
        z = torch.randn(n, self.ch, self.lat, self.lat, self.lat, device=device, generator=generator)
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
            z0 = a.sqrt() * z - (1 - a).sqrt() * p
            eps = (1 - a).sqrt() * z + a.sqrt() * p
            if s_max and s_max > 0:
                s = z0.abs().flatten(1).quantile(0.995, dim=1).clamp(min=1e-6)
                z0 = z0 * (s_max / s).clamp(max=1.0).view(-1, 1, 1, 1, 1)
            if j + 1 >= len(sel):
                return z0
            a_prev = self.ab[sel[j + 1]]
            # temp < 1 shrinks the stochastic injection and pulls the trajectory
            # toward the model's conditional mean (low-temperature sampling).
            z = a_prev.sqrt() * z0 + (1 - a_prev).sqrt() * eps * temp
        return z