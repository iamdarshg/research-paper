"""The two-dimensional gate: the attacker that beats `topo_yield` must be caught by novelty.

`topo_yield` closes the repeater. It does not close the memoriser, which emits many DISTINCT
copied shapes and scores 1.000 on yield. `gd/topo_gate.py` builds both attackers explicitly and
shows the pair of statistics rejects all of them while rejecting none of the honest arms.

These tests pin the two properties that make the gate honest rather than tuned:
  1. a memorising attacker has yield 1.000 and is caught only by the novelty statistic;
  2. the yield cut is far below the honest band, so it cannot be rejecting real generators.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from gd import topo_gate

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
GATE = os.path.join(DATA, "topo_gate.json")


def _load():
    if not os.path.exists(GATE):
        pytest.skip("data/topo_gate.json not built; run python gd/topo_gate.py")
    with open(GATE, encoding="utf-8") as f:
        return json.load(f)


def test_attackers_that_memorise_beat_the_yield_and_are_caught_by_novelty():
    d = _load()
    by = {r["emitter"]: r for r in d["emitters"]}
    memo = by["memorise_val128"]
    # it copies held-out shapes, so every sample is distinct AND connected
    assert memo["topo_yield"] == pytest.approx(1.0)
    assert memo["frac_single"] == pytest.approx(1.0)
    # and the novelty statistic is what catches it
    assert memo["rejected_by_topo_yield"] is False
    assert memo["rejected_by_novelty"] is True


def test_the_repeater_is_caught_by_the_yield():
    d = _load()
    rep = {r["emitter"]: r for r in d["emitters"]}["repeat_one128"]
    assert rep["frac_single"] == pytest.approx(1.0), "the marginal is fooled, as C9 says"
    assert rep["topo_yield"] == pytest.approx(1 / 128)
    assert rep["rejected_by_topo_yield"] is True


def test_the_pair_rejects_every_attacker_and_no_honest_arm():
    s = _load()["summary"]
    assert s["attackers_rejected_by_pair"] == s["n_attackers"] == 4
    assert s["honest_rejected_by_pair"] == 0
    # neither statistic alone is sufficient
    assert s["attackers_rejected_by_topo_yield"] < s["n_attackers"]
    assert s["attackers_rejected_by_novelty"] < s["n_attackers"]


def test_a_novel_fragmented_emitter_beats_novelty_and_is_caught_by_topology():
    """The other direction: novelty cannot catch a generator that is novel but not connected.

    This is not contrived -- it is the failure mode the paper measures in real arms, and it is
    why the pair is necessary rather than a belt-and-braces addition.
    """
    d = _load()
    sc = {r["emitter"]: r for r in d["emitters"]}["scatter_novel_fragmented"]
    assert sc["nn_val_iou_mean"] < 0.1, "it is genuinely novel"
    assert sc["nn_val_frac_gt_095"] == pytest.approx(0.0)
    assert sc["rejected_by_novelty"] is False
    assert sc["topo_yield"] == pytest.approx(0.0)
    assert sc["rejected_by_topo_yield"] is True


def test_the_yield_cut_cannot_be_rejecting_real_generators():
    """A cut anywhere inside the honest band would reject real arms; ours is far below it."""
    d = _load()
    s = d["summary"]
    cut = d["definition"]["topo_yield_cut"]
    # Pin the SOURCE constant as well as the artefact. These tests otherwise only read a JSON
    # file, and mutation testing proved they are vacuous against a source change: replacing the
    # cut with 0.5 in gd/topo_gate.py left the suite green because the artefact was not rebuilt.
    assert topo_gate.YIELD_REPEATER == pytest.approx(cut), (
        "the artefact was built with a different cut from the module constant; rebuild it")
    assert topo_gate.YIELD_REPEATER < 0.2, (
        "the cut must target the repeater mechanism (1/n), not a quantile of the honest band")
    assert cut < s["honest_yield_min"] / 4, (
        f"cut {cut} is not clearly below the honest floor {s['honest_yield_min']}")
    assert s["repeater_yield"] < cut
    # and the honest band is reported rather than thresholded
    assert s["honest_yield_max"] > s["honest_yield_min"] > 0


def test_iou_matrix_and_nn_stats_are_correct_on_hand_built_input():
    A = np.array([[1, 1, 0, 0], [1, 1, 1, 1]], dtype=np.float32)
    B = np.array([[1, 0, 0, 0]], dtype=np.float32)
    M = topo_gate.iou_matrix(A, B)
    assert M.shape == (2, 1)
    assert M[0, 0] == pytest.approx(0.5)   # 1 shared / 2 union
    assert M[1, 0] == pytest.approx(0.25)  # 1 shared / 4 union
    st = topo_gate.nn_stats(A, B)
    assert st["nn_iou_mean"] == pytest.approx(0.375)


def test_nn_stats_on_empty_reference_does_not_crash():
    A = np.zeros((3, 4), dtype=np.float32)
    st = topo_gate.nn_stats(A, np.zeros((0, 4), dtype=np.float32))
    assert np.isnan(st["nn_iou_mean"])