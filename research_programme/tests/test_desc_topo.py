"""Replace the vacuous 'silent on identity' test with mutation-sensitive discrimination tests.

WHY THIS FILE CHANGED (recorded because the mistake is instructive)

The first version contained
`test_suite_is_exactly_silent_when_projection_is_the_identity`, and mutation testing showed it
SURVIVES a constant-offset mutation.  It had to: on an identity case the input and the output
are the same array, so *every* deterministic function agrees with itself.  The test checked
arithmetic, not the implementation, and the manuscript sentence built on it ("moves in 0% of
identity cases") was an overclaim.  Both are corrected here.

What replaces the claim:

* `test_suite_responds_on_every_removal_case` -- a constant vector fails this, so it is
  mutation-sensitive where the old test was not.
* `test_entropy_tracks_deleted_mass_for_removal_cases` -- a suite that returns a constant
  entropy fails it, and a suite whose entropy is uncorrelated with the deleted mass fails it.
* `test_identity_cases_are_unchanged_which_is_arithmetic_not_evidence` -- keeps the guard for
  what it is worth (it certifies the partition is real) and its NAME states that it is not
  evidence, so nobody re-derives the overclaim from a passing test.
"""

from __future__ import annotations

import numpy as np
import pytest

from gd import desc_topo as T
from gd import descriptors as D


def _two_blocks(res: int = 32) -> np.ndarray:
    """Two EQUAL solid blocks separated by exactly one empty x-slice.

    Equal sizes matter: `project_largest` breaks ties by `argmax`, so unequal blocks would make
    "which body survives" arbitrary.  The first version used slices of 8 and 7 voxels and the
    equality assertion in `test_two_blocks_really_are_two_components` caught it.
    """
    v = np.zeros((res, res, res), dtype=np.uint8)
    lo, hi = 8, 20
    v[8:16, lo:hi, lo:hi] = 1      # x in [8,16)
    v[17:25, lo:hi, lo:hi] = 1     # x in [17,25); x = 16 is the empty slice
    return v


def _one_block(res: int = 32) -> np.ndarray:
    v = np.zeros((res, res, res), dtype=np.uint8)
    lo, hi = res // 4, 3 * res // 4
    v[lo:hi, lo:hi, lo:hi] = 1
    return v


def _with_satellite(grow: int, res: int = 32) -> np.ndarray:
    """A main body of variable size plus a fixed detached satellite, so the deleted fraction
    varies across fixtures while the component count stays at two."""
    v = np.zeros((res, res, res), dtype=np.uint8)
    v[4:4 + grow, 8:20, 8:20] = 1      # main body
    v[30:32, 8:10, 8:10] = 1           # detached 2x2x2 satellite, never touches
    return v


def test_two_blocks_really_are_two_components():
    """The fixture must be what it claims, or every test below tests nothing."""
    _, n, sizes = T.components(_two_blocks())
    assert n == 2
    assert sizes.min() == sizes.max(), "blocks must be equal or the tie-break is arbitrary"


def test_projection_removes_the_smaller_body():
    v = _two_blocks()
    p = T.project_largest(v)
    _, n_before, _ = T.components(v)
    _, n_after, _ = T.components(p)
    assert n_before == 2
    assert n_after == 1
    assert p.sum() < v.sum()


def test_topology_suite_is_not_blind_to_projection():
    """The shipped suite is blind here by construction; the new one must not be.

    Mutation-sensitive: making `describe_topo` reduce to the largest component first
    (reintroducing the shipped defect) makes the two vectors identical and this fails.
    """
    v = _two_blocks()
    p = T.project_largest(v)
    a, b = T.describe_topo(v), T.describe_topo(p)
    assert a != b
    assert a["n_comp"] == 2.0 and b["n_comp"] == 1.0
    assert a["satellite_frac"] > 0.0
    assert b["satellite_frac"] == 0.0


def test_shipped_suite_is_blind_here():
    """Records the defect the new suite fixes, in the same file, so the contrast is explicit."""
    post = T.post_reduction_names()
    idx = [D.DESC_NAMES.index(k) for k in post]
    v = _two_blocks()
    p = T.project_largest(v)
    assert np.allclose(D.to_vector(D.describe(v))[idx],
                       D.to_vector(D.describe(p))[idx], atol=1e-12)


def test_suite_responds_on_every_removal_case():
    """THE load-bearing test: on every sample where projection removed something, the suite moves.

    An earlier test asserted silence on identity cases instead, and mutation testing showed it
    was vacuous (input and output are the same array, so every function agrees with itself).
    This one is not: adding a constant offset to every descriptor still leaves the identity
    cases unchanged but cannot make a constant suite respond differently before and after
    projection, so it dies here.
    """
    moved = 0
    total = 0
    for grow in (6, 9, 12, 15, 18):
        v = _with_satellite(grow)
        p = T.project_largest(v)
        assert int(p.sum()) < int(v.sum()), "fixture must actually lose mass"
        a, b = T.describe_topo(v), T.describe_topo(p)
        total += 1
        if any(abs(a[k] - b[k]) > 1e-12 for k in T.TOPO_NAMES):
            moved += 1
    assert total == 5
    assert moved == total, f"suite failed to respond on {total - moved} removal cases"


def test_identity_cases_are_unchanged_which_is_arithmetic_not_evidence():
    """A guard on the partition, not evidence about the suite.

    The name is deliberate.  This passes for ANY deterministic function because `v == p`
    exactly, so it must never be quoted as a discrimination result.  What it does certify is
    that a single connected body has nothing for `project_largest` to remove, which is what
    makes the removal partition meaningful.
    """
    v = _one_block()
    p = T.project_largest(v)
    assert np.array_equal(v, p)
    a, b = T.describe_topo(v), T.describe_topo(p)
    for k in T.TOPO_NAMES:
        assert a[k] == b[k]


def test_entropy_tracks_deleted_mass_for_removal_cases():
    """The severity claim: entropy shift moves WITH the fraction of the object removed.

    The satellite is fixed and the main body grows, so the deleted fraction shrinks across the
    fixtures while the component-size entropy also shrinks.  They must therefore be positively
    correlated, which is the direction the paper reports on real data (r = 0.96).  A suite with
    a constant entropy fails the correlation assertion; a suite whose entropy moved
    independently of the deleted mass also fails it.

    The first version of this fixture placed the satellite so that it touched the main body, so
    projection removed nothing, every deleted fraction was 0.0, and the guard assertion caught
    it -- which is exactly why the guard is there.
    """
    deleted = []
    shift = []
    for grow in (4, 8, 12, 16):
        v = _with_satellite(grow)
        _, n, _ = T.components(v)
        assert n == 2, f"fixture must have two separate components, got {n}"
        p = T.project_largest(v)
        total = int(v.sum())
        deleted.append(float(total - int(p.sum())) / total)
        shift.append(abs(T.describe_topo(v)["comp_entropy"] - T.describe_topo(p)["comp_entropy"]))

    assert len(set(deleted)) > 1, "the fixtures must actually differ in deleted mass"
    assert all(x > 0.0 for x in shift), "entropy must move on every removal case"
    assert len(set(shift)) > 1, "entropy shift must vary with deleted mass, not be constant"
    r = float(np.corrcoef(deleted, shift)[0, 1])
    assert r > 0.9, f"entropy shift should track deleted mass, got r={r:.3f}"


def test_empty_volume_is_handled_without_error():
    d = T.describe_topo(np.zeros((16, 16, 16), dtype=np.uint8))
    assert d["n_comp"] == 0.0
    assert d["largest_frac"] == 0.0


def test_descriptor_names_are_all_produced():
    d = T.describe_topo(_one_block())
    assert set(d) == set(T.TOPO_NAMES)


def test_post_reduction_names_exclude_pre_reduction_descriptors():
    """The blindness claim is about post-reduction descriptors only.

    `n_comp3d` is computed before the reduction, so including it would make the shipped suite
    look non-blind.  This pins the exclusion, which was a real defect in the first version of
    the comparison.
    """
    post = T.post_reduction_names()
    assert "n_comp3d" not in post
    assert "min_feature" not in post
    assert len(post) == 11
    for k in post:
        assert k in D.DESC_NAMES