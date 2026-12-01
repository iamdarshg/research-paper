"""The oracle must BE the mean-and-covariance Gaussian, not merely resemble one.

The matched-sampler ladder rests on one premise: the `gauss` arm is the strongest
prior expressible from the first two moments of the aggregate posterior. Every
sentence that ranks the DDPM arms against it is a sentence about *that* object.
If the sampler quietly used a diagonal covariance, or rescaled the eigenbasis, or
dropped the mean, the ladder would still produce a number -- it would simply be
the number for a different, weaker prior, and the paper's central comparison
would be measuring the wrong thing while still printing a plausible figure.

So this file does not check that the sampler runs. It checks the defining
property: that the empirical covariance of drawn latents equals the covariance
of the aggregate posterior, and that the empirical mean equals its mean. Those
are exactly the two moments the claim names, so anything that satisfies them is
the object the claim describes, and anything that fails them is not.

Sampling error is handled by drawing many more samples than dimensions and
comparing against a tolerance derived from the sampling distribution, not by
choosing a tolerance that happens to pass.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
if PROG not in sys.path:
    sys.path.insert(0, PROG)

from gd import stage_a  # noqa: E402


def _factor(Z: torch.Tensor):
    """The same construction `gd/connectivity.py::rebuild` uses, restated here.

    Restated rather than imported on purpose: if `rebuild` changed to something
    that is no longer a covariance square root, an import would keep passing.
    """
    m = Z.mean(0)
    Zc = Z - m
    C = (Zc.T @ Zc) / max(len(Zc) - 1, 1)
    lam, U = torch.linalg.eigh(C.double())
    lam = lam.flip(0).clamp(min=0)
    U = U.flip(1).float()
    sigma = lam.sqrt().float()
    eps = 1e-4 * float(sigma[0]) if float(sigma[0]) > 0 else 1e-6
    L = U @ torch.diag(torch.clamp(sigma, min=eps))
    return m, U, sigma, (m, L)


def _draw(m, L, n, seed=0):
    torch.manual_seed(seed)
    eps = torch.randn(n, L.shape[0])
    return m + eps @ L.T


def _posterior():
    """An anisotropic, correlated, non-centred Gaussian standing in for the posterior.

    Anisotropy matters: with an isotropic covariance a diagonal-only sampler would
    pass. Correlation matters: with a diagonal covariance an eigenbasis-ignoring
    sampler would pass. A non-zero mean matters: with a centred mock, dropping the
    mean would pass.
    """
    torch.manual_seed(11)
    k, n = 6, 20000
    A = torch.randn(k, k)
    C = A @ A.T + 0.5 * torch.eye(k)          # symmetric positive definite, correlated
    lam, U = torch.linalg.eigh(C.double())
    lam = lam.flip(0).clamp(min=0)
    U = U.flip(1).float()
    sigma = lam.sqrt().float()
    L = U @ torch.diag(sigma)
    m = torch.tensor([1.5, -2.0, 0.25, 0.0, 3.0, -0.75])
    Z = m + torch.randn(n, k) @ L.T
    return Z, m, L, C.float()


def test_the_drawn_covariance_is_the_posterior_covariance():
    """The defining property: L L^T == C, and the sampled second moment matches."""
    Z, m, L, C = _posterior()
    n = 200000
    S = _draw(m, L, n)
    Sc = S - S.mean(0)
    emp = (Sc.T @ Sc) / (len(Sc) - 1)

    # Sampling error on a covariance entry is ~ sqrt((C_ii C_jj + C_ij^2)/(n-1)).
    se = torch.sqrt((torch.diag(C).reshape(-1, 1) * torch.diag(C).reshape(1, -1)
                     + C ** 2) / (n - 1))
    z = (emp - C).abs() / se
    assert float(z.max()) < 6.0, (
        f"a covariance entry is {float(z.max()):.1f} sampling errors from the "
        f"posterior covariance; the gauss arm is not the second-moment prior"
    )
    # And the structural identity that makes it one, to numerical precision.
    assert torch.allclose(L @ L.T, C, atol=1e-3 * float(C.abs().max())), \
        "L L^T is not the posterior covariance, so the sampler cannot be the oracle"


def test_the_drawn_mean_is_the_posterior_mean():
    """Dropping or rescaling the mean is invisible in a centred test; catch it here."""
    Z, m, L, C = _posterior()
    n = 200000
    S = _draw(m, L, n)
    se = torch.sqrt(torch.diag(C) / n)
    z = (S.mean(0) - m).abs() / se
    assert float(z.max()) < 6.0, (
        f"a coordinate mean is {float(z.max()):.1f} sampling errors off; the arm "
        f"is not centred on the aggregate posterior mean"
    )


def test_a_diagonal_covariance_would_fail_this_test():
    """The control. Without it, a test that always passed would look like evidence."""
    Z, m, L, C = _posterior()
    n = 200000
    Ld = torch.diag(torch.sqrt(torch.diag(C)))   # correct marginal variances, no correlation
    S = _draw(m, Ld, n)
    Sc = S - S.mean(0)
    emp = (Sc.T @ Sc) / (len(Sc) - 1)
    se = torch.sqrt((torch.diag(C).reshape(-1, 1) * torch.diag(C).reshape(1, -1)
                     + C ** 2) / (n - 1))
    z = (emp - C).abs() / se
    assert float(z.max()) > 6.0, (
        "a diagonal-covariance sampler passed the second-moment test, so the test "
        "cannot distinguish the oracle from a strictly weaker prior"
    )


def test_a_rescaled_eigenbasis_would_fail_this_test():
    """Second control: right eigenvectors, wrong spectrum."""
    Z, m, L, C = _posterior()
    n = 200000
    lam, U = torch.linalg.eigh(C.double())
    lam = lam.flip(0).clamp(min=0)
    U = U.flip(1).float()
    Lbad = U @ torch.diag(0.9 * lam.sqrt().float())
    S = _draw(m, Lbad, n)
    Sc = S - S.mean(0)
    emp = (Sc.T @ Sc) / (len(Sc) - 1)
    se = torch.sqrt((torch.diag(C).reshape(-1, 1) * torch.diag(C).reshape(1, -1)
                     + C ** 2) / (n - 1))
    z = (emp - C).abs() / se
    assert float(z.max()) > 6.0, (
        "a sampler with a 10%-deflated spectrum passed, so the test does not pin "
        "the variance along each eigendirection"
    )


def test_the_shipped_sampler_agrees_with_the_definition():
    """Exercise the real `stage_a.sample_latents`, not a restatement of it.

    This is the arm the manuscript actually reports, so it is the one that has to
    satisfy the property.
    """
    Z, m, L, C = _posterior()
    k = m.shape[0]
    mu = m.reshape(1, -1).repeat(4, 1)
    out = stage_a.sample_latents(
        "gauss", 200000, k, torch.device("cpu"), mu=mu, gauss_stats=(m, L), seed=3,
    )
    Sc = out - out.mean(0)
    emp = (Sc.T @ Sc) / (len(Sc) - 1)
    se = torch.sqrt((torch.diag(C).reshape(-1, 1) * torch.diag(C).reshape(1, -1)
                     + C ** 2) / (len(out) - 1))
    assert float(((emp - C).abs() / se).max()) < 6.0, \
        "gd/stage_a.sample_latents('gauss') does not reproduce the posterior covariance"


def test_the_shipped_sampler_is_seeded_and_reproducible():
    """A reported arm must be a function of its seed alone."""
    Z, m, L, C = _posterior()
    k = m.shape[0]
    mu = m.reshape(1, -1).repeat(2, 1)
    a = stage_a.sample_latents("gauss", 8, k, torch.device("cpu"),
                               mu=mu, gauss_stats=(m, L), seed=7)
    b = stage_a.sample_latents("gauss", 8, k, torch.device("cpu"),
                               mu=mu, gauss_stats=(m, L), seed=7)
    c = stage_a.sample_latents("gauss", 8, k, torch.device("cpu"),
                               mu=mu, gauss_stats=(m, L), seed=8)
    assert torch.equal(a, b), "the same seed produced different samples"
    assert not torch.equal(a, c), "different seeds produced identical samples"
