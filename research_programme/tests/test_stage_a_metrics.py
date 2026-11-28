"""Third-round tests: population metric correctness and split balance.

Added after a smoke run exposed that `static_frac` was structurally always 1.0 (the
self-match sat on the IoU diagonal) and that the family split controlled the fraction
of FAMILIES rather than the fraction of SHAPES, producing an oversized val set.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

PROG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROG)
sys.path.insert(0, os.path.join(PROG, "gd"))

from gd import stage_a  # noqa: E402


def _onehot_population(n, r, seed=0):
    """n distinct shapes, each a single occupied voxel at a different position."""
    rng = np.random.default_rng(seed)
    vox = np.zeros((n, r, r, r), dtype=np.uint8)
    idx = rng.choice(r ** 3, size=n, replace=False)
    for i, j in enumerate(idx):
        vox[i].reshape(-1)[j] = 1
    return vox


def test_static_frac_is_zero_for_distinct_population():
    """A population of all-different shapes has no near-duplicates among OTHERS."""
    r = 16
    vox = _onehot_population(20, r)
    X = _onehot_population(40, r, seed=1)
    met = stage_a.population_metrics(vox, X[:30], X[30:])
    assert met["static_frac"] == 0.0, met["static_frac"]
    assert met["distinct_frac"] == 1.0


def test_static_frac_is_one_for_constant_population():
    """The degenerate constant emitter must be flagged as fully static."""
    r = 16
    vox = np.zeros((10, r, r, r), dtype=np.uint8)
    vox[:, 5:9, 5:9, 5:9] = 1
    X = _onehot_population(40, r, seed=2)
    met = stage_a.population_metrics(vox, X[:30], X[30:])
    assert met["static_frac"] == 1.0, met["static_frac"]
    assert met["distinct_frac"] == pytest.approx(0.1)
    assert met["mean_pair_iou"] > 0.99


def test_constant_emitter_is_not_rewarded_on_validity_metrics():
    """Guards against the historical failure: a constant shape can score high on
    'validity-like' descriptors while being scientifically worthless. The metric dict
    must make that visible through diversity columns."""
    r = 16
    vox = np.zeros((8, r, r, r), dtype=np.uint8)
    vox[:, 4:12, 4:12, 6:10] = 1
    X = _onehot_population(40, r, seed=3)
    met = stage_a.population_metrics(vox, X[:30], X[30:])
    assert met["distinct_frac"] < 0.2
    assert met["occ_std"] == pytest.approx(0.0)
    assert met["arms_entropy"] == pytest.approx(0.0)


def test_family_split_targets_fifteen_percent_of_shapes():
    """Split must be controlled on shape count, not family count."""
    r = 16
    rng = np.random.default_rng(0)
    # 3 huge families and 30 singleton families -> family-count control would be
    # badly wrong here, shape-count control is correct.
    rows = []
    for fam in range(3):
        base = (rng.random((1, r, r, r)) > 0.99).astype(np.uint8)
        for _ in range(40):
            rows.append(base.copy())
    for i in range(30):
        rows.append((rng.random((1, r, r, r)) > 0.99).astype(np.uint8))
    X = np.concatenate(rows, 0)
    tr, va, n_fam, assign = stage_a.family_split(X, seed=0)
    frac = len(va) / len(X)
    assert 0.05 <= frac <= 0.30, (frac, len(va), len(X), n_fam)
    assert len(tr) + len(va) == len(X)


def test_population_metrics_are_resolution_agnostic():
    for r in (16, 32, 48):
        vox = _onehot_population(6, r)
        X = _onehot_population(20, r, seed=4)
        met = stage_a.population_metrics(vox, X[:14], X[14:])
        assert met["n"] == 6
        assert np.isfinite(met["nn_train_iou_mean"])


def test_population_metrics_accepts_channel_axis():
    """populations arrive both as (n,r,r,r) and as (n,1,r,r,r); the resolution must be
    read from the last axis in either case (reading axis 1 gave r=1 and crashed)."""
    r = 16
    vox4 = _onehot_population(6, r)
    vox5 = vox4[:, None]
    X = _onehot_population(20, r, seed=5)
    a = stage_a.population_metrics(vox4, X[:14], X[14:])
    b = stage_a.population_metrics(vox5, X[:14], X[14:])
    for key in ("n", "distinct_frac", "static_frac", "occ_mean", "mean_pair_iou"):
        assert a[key] == b[key], (key, a[key], b[key])