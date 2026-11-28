"""Tests for the identifiability-gap experimental harness (gd/stage_a.py).

These tests exist to catch the failure modes declared in the doublecheck spec BEFORE
GPU hours are spent: silent latent/whitened coordinate errors, pooling that breaks at
resolutions not divisible by the target, and a family split that leaks near-duplicates.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch

PROG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROG)
sys.path.insert(0, os.path.join(PROG, "gd"))

from gd import stage_a  # noqa: E402
from gd.model import VAE  # noqa: E402


def test_whitened_coordinate_roundtrip_is_exact():
    """raw z -> whitened -> raw must be the identity (up to float error).

    A sign/order error in the eigenvector matrix here would silently produce
    off-manifold garbage that could be misread as a scientific finding.
    """
    torch.manual_seed(0)
    n, k = 200, 6
    Z = torch.randn(n, k)
    m = Z.mean(0)
    Zc = Z - m
    C = (Zc.T @ Zc) / (n - 1)
    lam, U = torch.linalg.eigh(C.double())
    lam = lam.flip(0).clamp(min=0)
    U = U.flip(1).float()
    sigma = lam.sqrt().float()

    W = (Zc @ U) / sigma
    back = (W * sigma) @ U.T + m
    assert torch.allclose(back, Z, atol=1e-4), (back - Z).abs().max()

    # whitened coordinates must be unit variance per dimension by construction
    assert torch.allclose(W.std(0), torch.ones(k), atol=1e-2), W.std(0)


def test_truncated_coordinates_pin_discarded_directions_to_mean():
    """trunc=r means directions r.. are NOT sampled: reconstructing from the first r
    whitened coordinates must equal the projection of z onto the leading r directions."""
    torch.manual_seed(1)
    n, k, r = 300, 8, 3
    Z = torch.randn(n, k) @ torch.randn(k, k) + 5.0
    m = Z.mean(0)
    Zc = Z - m
    C = (Zc.T @ Zc) / (n - 1)
    lam, U = torch.linalg.eigh(C.double())
    lam = lam.flip(0).clamp(min=0)
    U = U.flip(1).float()
    sigma = lam.sqrt().float()

    W = (Zc @ U)[:, :r] / sigma[:r]
    full = torch.zeros(n, k)
    full[:, :r] = W * sigma[:r]
    z_trunc = m + full @ U.T
    expect = m + (Zc @ U[:, :r]) @ U[:, :r].T
    assert torch.allclose(z_trunc, expect, atol=1e-4)


def test_adaptive_pool_works_at_any_resolution():
    """populations at res not divisible by 12 must still be scorable."""
    for r in (16, 32, 48, 50):
        a = (np.random.default_rng(0).random((4, r * r * r)) > 0.99).astype(np.float32)
        t = torch.from_numpy(a).reshape(4, 1, r, r, r)
        p = torch.nn.functional.adaptive_max_pool3d(t, 12)
        assert p.shape == (4, 1, 12, 12, 12), (r, p.shape)


def test_sampler_shapes_and_mean_sampler_is_constant():
    """mean sampler emits the aggregate mean for every draw: the degenerate baseline
    that any real generative claim must beat."""
    k = 5
    m = torch.arange(k, dtype=torch.float32)
    z = stage_a.sample_latents("mean", 7, k, "cpu", mu=m)
    assert z.shape == (7, k)
    assert torch.allclose(z, m.repeat(7, 1))


def test_family_split_has_no_cross_split_duplicates():
    """A shape and its near-duplicate must land on the same side of the split."""
    torch.manual_seed(0)
    r = 16
    base = (np.random.default_rng(0).random((1, r, r, r)) > 0.995).astype(np.uint8)
    rows = [base.copy()]
    for i in range(40):
        v = (np.random.default_rng(i + 1).random((1, r, r, r)) > 0.99).astype(np.uint8)
        rows.append(v)
        # duplicate-with-jitter of an existing shape: must be split together
        if i % 4 == 0:
            j = v.copy()
            j[0, 0, 0, 0] = 1 - j[0, 0, 0, 0]
            rows.append(j)
    X = np.concatenate(rows, 0)
    tr, va, n_fam, assign = stage_a.family_split(X, seed=0)
    assert len(tr) + len(va) == len(X)
    assert len(va) > 0 and len(tr) > 0
    # the jittered duplicate pairs must share a family label
    for a in range(len(X)):
        for b in range(a + 1, len(X)):
            inter = int((X[a] & X[b]).sum())
            union = int((X[a] | X[b]).sum())
            if union and inter / union > 0.99:
                assert assign[a] == assign[b], f"near-duplicate {a},{b} split across families"


def test_diffusion_model_parameter_count_is_stable_across_latent_width():
    """The sweep must vary latent capacity, not backbone capacity."""
    counts = []
    for k in (2, 4, 8, 16, 32, 64):
        m = stage_a.LatentDiffusion(k, n_cond=2, steps=50, hidden=256, depth=3)
        counts.append(sum(p.numel() for p in m.parameters()))
    spread = (max(counts) - min(counts)) / max(counts)
    assert spread < 0.35, list(zip((2, 4, 8, 16, 32, 64), counts))


def test_vae_reconstructs_a_trivial_shape_after_brief_training():
    """Smoke test: the VAE decoder is wired correctly (shapes and gradient flow)."""
    torch.manual_seed(0)
    model = VAE(res=16, base=8, latent=8)
    x = torch.zeros(2, 1, 16, 16, 16)
    x[:, :, 4:12, 4:12, 4:12] = 1.0
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    first = None
    for _ in range(40):
        mu, lv = model.enc(x)
        z = mu + torch.randn_like(mu) * (0.5 * lv).exp()
        logits = model.dec(z)
        assert logits.shape == x.shape
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, x)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = float(loss) if first is None else first
    assert float(loss) < first, (first, float(loss))