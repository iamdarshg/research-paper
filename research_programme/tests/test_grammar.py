"""Tests for the feasible-by-construction grammar generator (gd/grammar.py).

The grammar is the *alternative hypothesis* to the latent model in this paper, so it
gets the same evidentiary standard: if it silently emits empty or disconnected shapes,
or if its arm detector always returns the same k, every comparison against it is void.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

PROG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROG)
sys.path.insert(0, os.path.join(PROG, "gd"))

from gd import grammar  # noqa: E402


def _synthetic_multirotor(res, k, r_hub=None, r_tip=None, seed=0):
    """A clean k-arm multirotor drawn directly, used as ground truth for extraction."""
    r_hub = r_hub or res * 0.12
    r_tip = r_tip or res * 0.42
    v = np.zeros((res, res, res), dtype=np.float32)
    yy, xx, zz = np.meshgrid(np.arange(res), np.arange(res), np.arange(res), indexing="ij")
    c = res / 2.0
    v[(((yy - c) ** 2 + (xx - c) ** 2) <= r_hub ** 2) & (np.abs(zz - c) <= 2)] = 1
    for a in range(k):
        th = 2 * np.pi * a / k
        ex, ey = c + r_tip * np.cos(th), c + r_tip * np.sin(th)
        dx, dy = ex - c, ey - c
        L2 = dx * dx + dy * dy
        t = np.clip(((xx - c) * dx + (yy - c) * dy) / L2, 0, 1)
        px, py = c + t * dx, c + t * dy
        v[(np.hypot(xx - px, yy - py) <= 0.8) & (np.abs(zz - c) <= 1)] = 1
        v[((xx - ex) ** 2 + (yy - ey) ** 2 <= (r_tip * 0.22) ** 2) & (np.abs(zz - c) <= 2)] = 1
    return v


@pytest.mark.parametrize("k", [2, 3, 4, 6])
def test_arm_detector_recovers_the_true_arm_count(k):
    """The arm count is the headline grammar parameter; it must be measured, not guessed."""
    res = 32
    v = _synthetic_multirotor(res, k)
    g = grammar.extract_grammar(v)
    assert g["k"] == k, (k, g["k"], g["share"])


def test_extraction_reports_geometry_consistent_with_construction():
    res = 32
    r_hub, r_tip = res * 0.12, res * 0.42
    v = _synthetic_multirotor(res, 4, r_hub, r_tip)
    g = grammar.extract_grammar(v)
    assert 0 < g["r_hub"] <= r_tip
    assert g["r_max"] >= r_tip * 0.8
    assert g["occ"] > 0.0
    assert not g["empty"]


def test_empty_shape_is_flagged_not_silently_rendered():
    g = grammar.extract_grammar(np.zeros((32, 32, 32), dtype=np.float32))
    assert g["empty"] is True
    out = grammar.render_grammar(g, 32)
    assert out.sum() == 0


def test_render_is_connected():
    """A grammar member must be a single connected object: that is the whole point of
    feasible-by-construction."""
    from gd.descriptors import describe
    g = {"k": 4, "occ": 0.01, "cy": 16.0, "cx": 16.0, "r_hub": 3.0, "r_max": 13.0,
         "h_hub": 3.0, "dz_arm": 0.0, "arm_w": 1.6, "phase": 0.3, "z0": 16.0}
    v = grammar.render_grammar(g, 32)
    assert v.sum() > 0
    d = describe(v)
    assert d["n_comp3d"] == 1, d


def test_hub_radius_is_not_dominated_by_the_arm_shells():
    """Regression: r_hub was first estimated as the median planform radius, which the
    arm/rotor shells dominate (it returned 14.3 for a true hub of 3.8). The hub must be
    measured by angular FILL so that arms do not inflate it."""
    res = 32
    r_hub, r_tip = res * 0.12, res * 0.42
    v = _synthetic_multirotor(res, 4, r_hub, r_tip)
    g = grammar.extract_grammar(v)
    assert g["r_hub"] <= r_tip, (g["r_hub"], r_tip)
    assert g["r_hub"] >= r_hub * 0.5, (g["r_hub"], r_hub)


def test_render_is_rotationally_symmetric_for_symmetric_phase():
    c = 15.5                 # true centre of a 0..31 grid; 16.0 would shift the object
    g = {"k": 4, "occ": 0.01, "cy": c, "cx": c, "r_hub": 3.0, "r_max": 13.0,
         "h_hub": 3.0, "dz_arm": 0.0, "arm_w": 1.6, "phase": 0.0, "z0": c}
    v = grammar.render_grammar(g, 32)
    plan = v.max(2)          # axis 2 is z; the planform is the max-projection along it
    # a 4-arm object at phase 0 should be close to invariant under 90-degree rotation
    for a in (1, 2, 3):
        r = np.rot90(plan, a)
        iou = (r * plan).sum() / max((r + plan).sum() - (r * plan).sum(), 1e-9)
        assert iou > 0.60, (a, iou)


def test_grammar_sampler_is_diverse_and_on_distribution():
    """Sampling must vary k and geometry, otherwise the grammar 'wins' by being
    constant -- exactly the failure the whole paper is about."""
    res = 32
    stats = {
        "n": 100, "k_values": [2, 3, 4, 6],
        "occ_range": [0.005, 0.04], "cy_range": [14.0, 18.0], "cx_range": [14.0, 18.0],
        "r_hub_range": [3.0, 5.0], "r_max_range": [11.0, 14.0], "h_hub_range": [2.0, 4.0],
        "arm_w_range": [1.2, 2.0], "dz_mean": 0.0, "dz_std": 0.5,
        "z_mean": 16.0, "z_std": 0.5,
    }
    vox = grammar.grammar_sampler(stats, 40, seed=0, res=res)
    assert vox.shape == (40, res, res, res)
    flat = vox.reshape(40, -1)
    uniq = len({r.tobytes() for r in flat.astype(np.uint8)})
    assert uniq >= 30, uniq
    assert flat.mean() > 0.0


def test_fit_marginals_ignores_empty_and_bounds_the_ranges():
    grammars = [
        {"k": 4, "occ": 0.01, "cy": 16.0, "cx": 16.0, "r_hub": 3.0, "r_max": 12.0,
         "h_hub": 3.0, "dz_arm": 0.0, "sym": 0.5, "empty": False},
        {"k": 6, "occ": 0.02, "cy": 15.0, "cx": 17.0, "r_hub": 4.0, "r_max": 13.0,
         "h_hub": 4.0, "dz_arm": 0.5, "sym": 0.8, "empty": False},
        {"k": 0, "occ": 0.0, "empty": True},
    ]
    s = grammar.fit_marginals(grammars, 32)
    assert s["n"] == 2
    assert set(s["k_values"]) == {4, 6}
    assert s["r_hub_range"][0] <= s["r_hub_range"][1]