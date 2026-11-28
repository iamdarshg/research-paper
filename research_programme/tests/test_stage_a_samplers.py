"""Second-round tests: the latent->raw coordinate contract of each sampler.

These were added after a manual re-read found that the 'raw' sampler returned
diffusion output in CENTRED coordinates without restoring the aggregate mean. That
class of bug is invisible to shape tests and would have silently shifted every
raw-latent population by -mu, corrupting the central comparison.
"""
from __future__ import annotations

import os
import sys

import torch

PROG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROG)
sys.path.insert(0, os.path.join(PROG, "gd"))

from gd import stage_a  # noqa: E402


class StubDiffusion:
    """Minimal stand-in: returns a fixed tensor in the space the model was trained on."""

    def __init__(self, dim, value):
        self.dim = dim
        self.value = value
        inner = torch.nn.Linear(dim + 128 + 64, 1)
        self.net = type("N", (), {"net": torch.nn.Sequential(inner)})()

    def sample(self, n, c, device="cpu"):
        return torch.full((n, self.dim), float(self.value))


def test_raw_sampler_restores_aggregate_mean():
    """Diffusion output lives in centred space; the sampler must add mu back."""
    k = 4
    mu = torch.tensor([10.0, -5.0, 0.5, 3.0])
    model = StubDiffusion(k, 0.0)
    z = stage_a.sample_latents("raw", 6, k, "cpu", model=model, mu=mu)
    assert z.shape == (6, k)
    assert torch.allclose(z, mu.repeat(6, 1)), z


def test_whitened_sampler_restores_mean_and_rescales():
    """Whitened coords are unit-variance; back-transform must rescaled by sigma."""
    k = 3
    mu = torch.tensor([1.0, 2.0, 3.0])
    U = torch.eye(k)
    sigma = torch.tensor([2.0, 0.5, 0.1])
    model = StubDiffusion(k, 1.0)          # a unit whitened coordinate
    z = stage_a.sample_latents("white", 5, k, "cpu", model=model, mu=mu, U=U, sigma=sigma)
    expect = mu + sigma
    assert torch.allclose(z, expect.repeat(5, 1), atol=1e-5), (z[0], expect)


def test_truncated_sampler_pins_discarded_directions_to_mean():
    """With trunc=r the model has dim r; directions beyond r must stay at mu exactly."""
    k, r = 4, 2
    mu = torch.tensor([0.0, 1.0, 2.0, 3.0])
    U = torch.eye(k)
    sigma = torch.tensor([1.0, 1.0, 1.0, 1.0])
    model = StubDiffusion(r, 0.0)
    z = stage_a.sample_latents("trunc%d" % r, 3, k, "cpu", model=model, mu=mu, U=U, sigma=sigma)
    assert z.shape == (3, k)
    # first r dimensions == mu (since sampled value is 0), rest == mu as well
    assert torch.allclose(z, mu.repeat(3, 1)), z