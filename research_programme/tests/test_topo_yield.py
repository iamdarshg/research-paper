"""The joint topology/novelty scalar must reject a repeater, which the marginal statistic cannot.

`frac_single_component` is a property of one decoded volume. A generator that emits the same
clean volume 128 times therefore scores whatever that volume scores, however worthless the
batch. `gd/topo_yield.py` defines the conjunction

    topo_yield = #distinct single-26-connected samples / n_samples

and these tests pin the property that makes it worth reporting: the constant emitter scores 1/n
by construction, and no arm can score above either of its marginals.
"""
from __future__ import annotations

import numpy as np
import pytest

from gd.topo_yield import distinct_single_count

RES = 8


def _blob(res: int = RES, n_vox: int = 6) -> np.ndarray:
    """One connected blob: a solid axis-aligned bar of `n_vox` cells along x."""
    v = np.zeros((res, res, res), dtype=np.uint8)
    n = min(int(n_vox), res)
    v[2:4, 2:4, 1:1 + n] = 1
    return v


def _stack(vols, channel: bool = True) -> np.ndarray:
    arr = np.stack(vols, axis=0)
    return arr[:, None] if channel else arr


def test_a_repeater_scores_one_over_n_not_one():
    """The defect the scalar exists to catch: 64 copies of one clean shape."""
    clean = _blob()
    X = _stack([clean.copy() for _ in range(64)])
    n_distinct_single, n_distinct, n_single = distinct_single_count(X)
    assert n_distinct_single == 1, "a repeater contributes exactly one distinct body"
    assert n_distinct == 1
    assert n_single == 64, "every copy IS single-component, which is why the marginal is fooled"
    # the marginal statistic the paper criticises would read 1.000 here
    assert n_single / len(X) == pytest.approx(1.0)
    # the joint scalar reads 1/n
    assert n_distinct_single / len(X) == pytest.approx(1 / 64)


def test_distinct_connected_shapes_score_full_marks():
    """A batch of distinct single bodies scores 1.000 on the joint scalar, as it should."""
    vols = []
    for i in range(4):
        vols.append(_blob(n_vox=3 + i))
    X = _stack(vols)
    n_distinct_single, n_distinct, n_single = distinct_single_count(X)
    assert n_distinct_single == 4
    assert n_distinct == 4
    assert n_single == 4


def test_a_distinct_fragmented_shape_does_not_count():
    """Distinctness alone is not enough; connectivity alone is not enough."""
    frag = np.zeros((RES, RES, RES), dtype=np.uint8)
    frag[0, 0, 0] = 1
    frag[RES - 1, RES - 1, RES - 1] = 1  # two distant voxels, not 26-connected
    X = _stack([_blob(), frag])
    n_distinct_single, n_distinct, n_single = distinct_single_count(X)
    assert n_distinct == 2, "both are distinct"
    assert n_single == 1, "only the blob is connected"
    assert n_distinct_single == 1, "the fragmented shape contributes nothing"


def test_empty_volumes_are_not_connected():
    empty = np.zeros((RES, RES, RES), dtype=np.uint8)
    X = _stack([_blob(), empty])
    n_distinct_single, n_distinct, n_single = distinct_single_count(X)
    assert n_distinct == 2
    assert n_single == 1
    assert n_distinct_single == 1


def test_yield_never_exceeds_either_marginal():
    """The counting invariant the artefact checks in all 24 recorded arms."""
    vols = [_blob(), _blob(n_vox=4), _blob(), np.zeros((RES,) * 3, dtype=np.uint8)]
    frag = np.zeros((RES, RES, RES), dtype=np.uint8)
    frag[0, 0, 0] = 1
    frag[RES - 1, 0, 0] = 1
    vols.append(frag)
    X = _stack(vols)
    n_distinct_single, n_distinct, n_single = distinct_single_count(X)
    n = len(X)
    yield_ = n_distinct_single / n
    assert yield_ <= n_single / n + 1e-12
    assert yield_ <= n_distinct / n + 1e-12


def test_the_most_connected_dense_volume_cannot_beat_a_repeater_by_repetition():
    """Repeating the BEST possible volume still yields 1/n, so repetition never pays."""
    perfect = np.ones((RES, RES, RES), dtype=np.uint8)  # single component, maximum occupancy
    X = _stack([perfect.copy() for _ in range(32)])
    n_distinct_single, _, n_single = distinct_single_count(X)
    assert n_single == 32
    assert n_distinct_single == 1
    assert n_distinct_single / len(X) == pytest.approx(1 / 32)