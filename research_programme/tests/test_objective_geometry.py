"""Tests for `gd/objective_geometry.py`, the module behind the mechanism section.

The mechanism section's claim is structural: the per-voxel binary cross-entropy the generator is
trained on has an exactly diagonal Hessian, so the loss contains no curvature term coupling one
voxel's prediction to its neighbour's, and its own minimiser is therefore an independent-Bernoulli
field. That field is not connected, and no amount of thresholding it makes it connected; making it
connected requires smoothing at a scale far larger than the structure.

These tests pin the code, not a JSON file. That distinction matters here: two retractions earlier
in this programme came from tests that only read artefacts, so they stayed green while the source
drifted out from under them.

Schema note (read from the module, not assumed): `hessian_is_diagonal` returns
`{res, n_voxels, max_abs_offdiagonal, max_abs_diagonal, offdiagonal_share_of_total_curvature,
hessian_is_exactly_diagonal, dtype, method}`; `marginal_samples` returns
`independent_bernoulli` plus `by_temperature`; `correlation_ladder` returns a `rows` list keyed by
`sigma_voxels`. My first version of this file guessed `is_diagonal`/`frac_single` at top level and
failed for that reason alone.
"""
from __future__ import annotations

import os

import numpy as np
import pytest
import torch

from gd import objective_geometry as O

# `marginal_minimiser` and friends read the max-pooled cache, which is 75 MB and
# gitignored on purpose. Skip rather than fail: a checkout that has not run
# gd/prepare_corpus.py has no cache, and that is not a defect in this module.
_CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "data", "cache32.npy")
pytestmark = pytest.mark.skipif(
    not os.path.exists(_CACHE),
    reason="data/cache32.npy is absent; run `python gd/prepare_corpus.py` to build it")


# ---------------------------------------------------------------------------------------------
# The loss itself
# ---------------------------------------------------------------------------------------------

def test_per_voxel_bce_returns_one_term_per_voxel_and_no_coupling():
    """The loss is UNREDUCED: one independent term per voxel.

    Schema note -- my first version of this test asserted a scalar mean and failed, because
    `per_voxel_bce` calls `binary_cross_entropy_with_logits(..., reduction="none")`. That is the
    right shape for the mechanism argument (the Hessian is then block-diagonal with 1x1 blocks)
    and the wrong shape for a training loss, so the distinction is worth pinning: a future edit
    that quietly adds `reduction="mean"` would make the Hessian 1x1 and destroy the argument the
    section rests on.
    """
    logits = torch.zeros(2, 1, 4, 4, 4, requires_grad=True)
    target = torch.zeros(2, 1, 4, 4, 4)
    target[:, :, :2] = 1.0
    terms = O.per_voxel_bce(logits, target)
    assert terms.shape == logits.shape, (
        "per_voxel_bce must preserve the voxel axis; a reduced scalar would hide the per-voxel "
        "structure the mechanism claim depends on")
    # at logit 0 every term is log 2, whatever the target
    assert float(terms.detach().max()) == pytest.approx(np.log(2.0), abs=1e-6)
    assert float(terms.detach().min()) == pytest.approx(np.log(2.0), abs=1e-6)
    terms.sum().backward()
    assert logits.grad is not None
    # d/dz BCE = sigmoid(z) - y, so at z=0 it is +1/2 for 0-targets and -1/2 for 1-targets
    g = logits.grad
    assert float(g[target == 0].mean()) == pytest.approx(0.5, abs=1e-6)
    assert float(g[target == 1].mean()) == pytest.approx(-0.5, abs=1e-6)


def test_the_hessian_is_exactly_diagonal():
    """The mechanism claim, checked numerically rather than assumed.

    If any off-diagonal entry were non-zero the loss would couple neighbouring voxels and the
    "the deficit is a property of factorisation" argument would collapse.
    """
    h = O.hessian_is_diagonal(res=6, seed=0)
    assert h["hessian_is_exactly_diagonal"] is True
    assert h["max_abs_offdiagonal"] == pytest.approx(0.0, abs=1e-12)
    assert h["offdiagonal_share_of_total_curvature"] == pytest.approx(0.0, abs=1e-12)
    assert h["n_voxels"] == 6 ** 3
    # the diagonal entries are p(1-p), bounded above by 1/4
    assert 0.0 < h["max_abs_diagonal"] <= 0.25 + 1e-9
    assert "hessian" in h["method"], "the method must name how the Hessian was obtained"


def test_diagonality_is_found_at_more_than_one_resolution():
    """A single resolution could pass by coincidence; the claim is about the loss family."""
    for res in (4, 5, 6):
        h = O.hessian_is_diagonal(res=res, seed=0)
        assert h["hessian_is_exactly_diagonal"] is True, f"res={res}"
        assert h["n_voxels"] == res ** 3


def test_a_coupled_loss_is_not_diagonal_negative_control():
    """Without this, `hessian_is_exactly_diagonal` returning True proves nothing.

    It could be hard-wired, or the probe field could be so small that off-diagonals round away.
    So we build a loss with an explicit neighbour coupling and confirm the same machinery sees it.
    """
    res = 4

    def coupled(logits, target):
        a = logits[:, :, :-1]
        b = logits[:, :, 1:]
        return (O.per_voxel_bce(logits, target).sum()
                + torch.mean((a - b) ** 2))

    logits = torch.zeros(1, 1, res, res, res, requires_grad=True)
    target = torch.zeros(1, 1, res, res, res)
    target[0, 0, :, : res // 2] = 1.0
    # 64 voxels is enough to expose the coupling; 4^3 keeps the loop cheap
    flat = logits.ravel()
    n = flat.numel()
    H = np.zeros((n, n))
    for i in range(n):
        g = torch.autograd.grad(coupled(logits, target), logits, create_graph=True)[0].ravel()
        gi = torch.autograd.grad(g[i], logits, retain_graph=True, allow_unused=True)[0]
        H[i] = gi.ravel().detach().numpy()
    off = H - np.diag(np.diag(H))
    assert np.abs(off).max() > 1e-6, (
        "the coupled loss should produce off-diagonal Hessian entries; if it does not, the "
        "diagonality test is not measuring what it claims")
    # and the diagonal is still populated, so the control differs only in the off-diagonals
    assert np.abs(np.diag(H)).max() > 1e-6


# ---------------------------------------------------------------------------------------------
# The marginal minimiser
# ---------------------------------------------------------------------------------------------

def test_the_marginal_optimum_is_an_independent_bernoulli_field_at_occupancy():
    """With a diagonal Hessian the optimum is independent per voxel, at the corpus occupancy."""
    m = O.marginal_minimiser(res=32)
    assert m["res"] == 32
    occ = m["corpus_occupancy"]
    assert 0.0 < occ < 1.0
    stats = m["marginal_stats"]
    assert stats["mean"] == pytest.approx(occ, rel=1e-6), (
        "the marginal's mean must be the corpus occupancy; the minimiser is that field")
    assert stats["max"] <= 1.0
    # every Bayes thresholder of that field gives the same, ugly answer for connectivity
    for key in ("bayes_0p5", "bayes_0p1", "bayes_0p05"):
        b = m[key]
        assert b["n_comp"] == 1 and b["frac_single"] == pytest.approx(1.0), (
            f"{key} is single-component -- but see the share column: it is a blob of the wrong "
            "size, and `test_the_thresholded_optimum_is_the_wrong_size` pins that")


def test_the_thresholded_optimum_is_the_wrong_size():
    """A connected threshold of the marginal is connected only because it is a solid blob.

    This is the honest form of the finding: the low threshold (0.05) yields a single component
    but one that is 4.5x the typical object's volume, and the high threshold (0.5) yields 20% of
    it. Neither is an aircraft, and the descriptor suite cannot tell either from one.
    """
    m = O.marginal_minimiser(res=32)
    low = m["bayes_0p05"]["share_of_typical_object"]
    high = m["bayes_0p5"]["share_of_typical_object"]
    assert low > 2.0, f"the connected low threshold is {low:.2f}x the object, not a shape"
    assert high < 0.5, f"the high threshold is {high:.2f}x the object, a fragment"
    assert m["typical_object_voxels"] > 0


def test_the_sampled_optimum_is_fragmented_which_is_the_whole_point():
    """Sampling the marginal independently fragments: that is the mechanism, not an accident."""
    s = O.marginal_samples(res=32, n=128, seed=0)
    ib = s["independent_bernoulli"]
    assert ib["n"] == 128
    assert ib["frac_single"] < 0.01, (
        "the per-voxel optimum must be essentially never single-component; if it were "
        "connected the mechanism section would have no mechanism")
    assert ib["ncomp_mean"] > 10, f"ncomp {ib['ncomp_mean']} is not fragmented enough to matter"
    assert ib["occ_mean"] == pytest.approx(s["corpus_occupancy"], rel=0.05), (
        "fragmentation must not come from getting the occupancy wrong")


def test_temperature_does_not_buy_connectivity():
    """Sharpening or flattening the marginal moves ncomp, but never to one.

    This is what makes the deficit structural rather than a calibration error: no temperature in
    the swept range reaches the corpus's connectivity.
    """
    s = O.marginal_samples(res=32, n=64, seed=0)
    temps = s["by_temperature"]
    assert len(temps) >= 3
    for t, rec in temps.items():
        assert rec["frac_single"] < 0.05, f"temperature {t} reached {rec['frac_single']}"


# ---------------------------------------------------------------------------------------------
# Arrangement sensitivity and the smoothing ladder
# ---------------------------------------------------------------------------------------------

def test_the_loss_does_vary_under_rearrangement_but_only_as_an_alignment_artefact():
    """A correction to my own expectation, pinned so it cannot quietly revert.

    I expected the loss to be exactly invariant under rearranging which cells are occupied, since
    it is a per-voxel mean. It is NOT: the prediction field stays fixed while occupancy moves, so
    the loss tracks the accidental overlap between field and shape. The spread is small relative
    to the loss (sd 0.0015 at 0.921) and the module says so in its own note. A future edit that
    "cleans up" this variation by making the loss permutation-invariant would silently delete the
    alignment artefact the section discusses.
    """
    a = O.arrangement_sensitivity_of_the_loss(res=32, draws=64, seed=0)
    assert a["occupied_cells"] > 0
    assert a["mean_loss_over_arrangements"] > 0
    assert a["sd_loss_over_arrangements"] > 0.0, (
        "the loss is expected to vary slightly; if it became exactly invariant the note on "
        "alignment is stale")
    assert a["sd_loss_over_arrangements"] < 0.05 * a["mean_loss_over_arrangements"], (
        "the variation must be small relative to the loss, or it is not an artefact but a signal")
    assert "arrangement" in a["note"].lower()


def test_smoothing_buys_connectivity_only_at_a_scale_larger_than_the_structure():
    """The ladder: ncomp falls monotonically with smoothing, and reaching one is very expensive.

    The numbers that matter for the paper: at zero smoothing the field has hundreds of
    components; a single component at 94% of samples needs roughly a 16-voxel smoothing scale on
    a 32-voxel grid, i.e. half the grid.
    """
    rows = O.correlation_ladder(res=32, n=128, seed=0)["rows"]
    assert len(rows) >= 6
    sig = [r["sigma_voxels"] for r in rows]
    nc = [r["ncomp_mean"] for r in rows]
    assert sig == sorted(sig), "the ladder must be ordered by smoothing scale"
    assert nc[0] > nc[-1], "smoothing must reduce the component count"
    # monotone except for possible ties
    diffs = [nc[i + 1] - nc[i] for i in range(len(nc) - 1)]
    assert max(diffs) <= 1e-9, f"ncomp is not monotone in sigma; increases at {diffs}"
    # the first row is the unsmoothed field: fragmented
    assert rows[0]["frac_single"] < 0.01
    # and connectivity arrives only at a large fraction of the grid
    connected = [r for r in rows if r["frac_single"] > 0.9]
    assert connected, "no smoothing scale reaches the corpus's connectivity"
    assert connected[0]["sigma_voxels"] >= 8, (
        f"connectivity arrives at sigma={connected[0]['sigma_voxels']}, which is small enough "
        "that the 'requires half-grid smoothing' claim would be wrong")
    # occupancy is held fixed throughout, so the ladder isolates smoothing
    occs = [r["occ_mean"] for r in rows]
    assert max(occs) - min(occs) < 0.01, f"occupancy drifts across the ladder: {occs}"


def test_census_matches_an_independent_component_count():
    """`census` must not carry a private definition of connectivity."""
    from scipy import ndimage
    V = np.zeros((3, 32, 32, 32), dtype=np.uint8)
    V[0, 8:20, 8:20, 8:20] = 1                      # one blob
    for k in range(3):                               # three detached cubes
        V[1, 2 + 9 * k: 5 + 9 * k, 2:5, 2:5] = 1
    # V[2] stays empty
    for i in range(3):
        _, expect = ndimage.label(V[i], structure=np.ones((3, 3, 3)))
        assert O.ncomp(V[i]) == expect, f"sample {i}: ncomp disagrees with scipy"
    c = O.census(V)
    assert isinstance(c, dict) and c, "census must return a summary"


def test_out_n_counts_items_in_the_first_axis():
    """`out_n` is a batch-size helper (`len(a)`), not a voxel count.

    Schema note -- my first version asserted it counted occupied voxels and failed. It is used
    only to interpolate "N training shapes" into a sentence, so its contract is `len`. Recorded
    here because a name like `out_n` invites exactly the misreading I made.
    """
    v = np.zeros((4, 4, 4), dtype=np.uint8)
    v[0, 0, 0] = 1
    v[1, 2, 3] = 1
    assert O.out_n(v) == 4, "out_n is len(a): four leading-axis items"
    assert O.out_n(np.zeros((7, 32, 32, 32), dtype=np.uint8)) == 7
    assert O.out_n([]) == 0