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


def test_the_pair_rejects_seven_of_eight_attackers_and_no_honest_arm():
    """The pair is necessary but NOT sufficient, and the test must say so.

    An earlier version of this test asserted ``attackers_rejected_by_pair == n_attackers``,
    which was true only because the attacker set omitted any distinct-but-implausible solid.
    Reviewer finding F4 constructed 128 such solids (occupancy-matched ellipsoids) and they pass
    both arms, so the correct statement is one survivor -- and naming it is the honest form of the
    test, because a future change that *silently* starts rejecting ellipsoids (by lowering the
    novelty cut until it eats real generators) would be a regression, not a fix.

    The attacker set grew from six to eight when reviewer 3 swept the blend ratio and found that
    the `>= 0.5` novelty cut still admitted 62/128 and 63/128 memorised shapes. Both blends are now
    built in gd/topo_gate.py, so the tightened cut is pinned by a committed artefact. It grew to
    nine when reviewer 3 (N8) pointed out that the shipped ellipsoid attacker is 4.25x denser than
    the corpus, so a volume-matched ellipsoid population was added to pin the attack at the
    occupancy an honest population would actually have rather than above it.
    """
    s = _load()["summary"]
    assert s["n_attackers"] == 9
    assert s["attackers_rejected_by_pair"] == 7
    assert s["attackers_rejected_by_pair"] < s["n_attackers"]
    assert s["honest_rejected_by_pair"] == 0
    # the survivors are named, not counted away
    assert s["attackers_surviving_all_three"] == []
    # neither statistic alone is sufficient
    assert s["attackers_rejected_by_topo_yield"] == 2
    assert s["attackers_rejected_by_novelty"] == 6


def test_every_blend_of_memorised_shapes_is_rejected_by_the_tightened_novelty_cut():
    """A threshold on a FRACTION licenses that fraction of copies -- so the cut is 0.1, not 0.5.

    Reviewer 3 swept the ratio: at ``>= 0.5`` a blend of 62 memorised held-out shapes with 66
    ellipsoids scores 0.484 and passes both arms. The mechanism says any verbatim copy is
    plagiarism, and every honest arm scores exactly 0.000 on this column, so the cut moved to 0.1.
    This test pins both halves of that argument: the blends are rejected, and the honest arms were
    nowhere near the old cut, which is why tightening it cost nothing.
    """
    d = _load()
    sweep = d["summary"]["blend_sweep"]
    assert sweep["n_blends"] == 3
    assert sweep["n_blends_rejected_by_novelty"] == 3
    for b in sweep["blends"]:
        assert b["rejected_by_novelty"] is True, f"{b['emitter']} survived at {b['frac_ge_095']}"
        assert b["frac_ge_095"] >= 0.1
    # the honest population sits at zero on both columns, so the cut is not fitted to it.
    # NOTE: `arm_..._mean` emitters are the posterior-mean arms and are constant-ish, so they are
    # classified with the constants, not with the honest population -- 18 honest, 6 mean, 24 total
    # `arm_` rows. Filtering on the prefix alone silently includes the six constants.
    honest = [r for r in d["emitters"]
              if r["emitter"].startswith("arm_") and not r["emitter"].endswith("_mean")]
    assert len(honest) == 18
    assert len(honest) == d["summary"]["n_honest"]
    assert max(r["nn_val_frac_gt_095_ge"] for r in honest) == pytest.approx(0.0)
    assert max(r["nn_train_frac_gt_095_ge"] for r in honest) == pytest.approx(0.0)


def test_a_novel_fragmented_emitter_beats_novelty_and_is_caught_by_topology():
    """The other direction: novelty cannot catch a generator that is novel but not connected.

    This is not contrived -- it is the failure mode the paper measures in real arms, and it is
    why the pair is necessary rather than a belt-and-braces addition.
    """
    d = _load()
    sc = {r["emitter"]: r for r in d["emitters"]}["scatter_novel_fragmented"]
    assert sc["nn_val_iou_mean"] < 0.1, "it is genuinely novel"
    assert sc["nn_val_frac_gt_095_ge"] == pytest.approx(0.0)
    assert sc["rejected_by_novelty"] is False
    assert sc["topo_yield"] == pytest.approx(0.0)
    assert sc["rejected_by_topo_yield"] is True


def test_an_implausible_solid_passes_both_arms_and_is_the_standing_counterexample():
    """Reviewer F4: distinct + connected + novel is satisfiable by something that is not aircraft.

    This is the weakest point of the remedy and the test exists to keep it visible. If a future
    change makes this fail, check WHICH direction it failed in before celebrating: lowering the
    novelty cut to catch ellipsoids would also reject honest generators, whose mean nearest-
    neighbour IoU reaches 0.457.
    """
    d = _load()
    s = d["summary"]
    ell = {r["emitter"]: r for r in d["emitters"]}["ellipsoid_solid128"]
    assert ell["topo_yield"] == pytest.approx(1.0)
    assert ell["distinct_frac"] == pytest.approx(1.0)
    assert ell["frac_single"] == pytest.approx(1.0)
    assert ell["rejected_by_pair"] is False, "the counterexample must stay a counterexample"
    # and it is not memorisation -- it is merely implausible
    assert ell["nn_val_frac_gt_095_ge"] == pytest.approx(0.0)
    # the structure floor would catch it, which is exactly why its rejection of every honest
    # arm (18 of 18) disqualifies it as a defence rather than as a diagnostic
    assert ell["rejected_by_structure_floor"] is True
    assert s["structure_floor_is_usable"] is False
    assert s["structure_floor_rejects_honest"] == s["n_honest"] == 18


def test_the_yield_cut_separates_the_bands_with_a_small_margin_we_do_not_hide():
    """The cut is a mechanism argument, not a quantile -- and its margin is modest.

    An earlier version of this test asserted ``cut < honest_yield_min / 4``, i.e. a 4x margin.
    That was true of the six seed-0 Gaussian arms (min 0.477) but false of the honest population
    once all eighteen learned arms are included: the worst is 0.117, so the margin is 1.17x.
    Reviewer finding F12 caught this as a "61x" claim computed over the wrong population.

    We do NOT lower the cut to restore the margin. 0.1 was fixed a priori on the argument that
    the repeater mechanism scores 1/n, and 1/128 = 0.0078 is 12.8x below the cut. Moving it to
    0.02 after measuring the honest band would be exactly the retro-fitting the paper's own
    limitations section forbids, and any cut in (0.008, 0.117) separates the same two
    populations. The honest statement is: the cut separates the two bands, narrowly, and the
    width of the honest band above it is reported rather than optimised.
    """
    d = _load()
    s = d["summary"]
    cut = d["definition"]["yield_cut"]
    # Pin the SOURCE constant as well as the artefact. These tests otherwise only read a JSON
    # file, and mutation testing proved they are vacuous against a source change: replacing the
    # cut with 0.5 in gd/topo_gate.py left the suite green because the artefact was not rebuilt.
    assert topo_gate.YIELD_REPEATER == pytest.approx(cut), (
        "the artefact was built with a different cut from the module constant; rebuild it")
    assert topo_gate.YIELD_REPEATER < 0.2, (
        "the cut must target the repeater mechanism (1/n), not a quantile of the honest band")
    # strict separation of the two populations
    assert s["repeater_yield"] < cut < s["honest_yield_min"]
    # and report the margin rather than claim a large one
    margin = s["honest_yield_min"] / cut
    assert margin == pytest.approx(1.171875), f"margin {margin} changed; update the paper"
    assert margin < 4.0, (
        "if a future edit makes this margin look large, check which population the honest floor "
        "was computed over -- that is how the retracted 61x claim arose")
    # the honest band is reported rather than thresholded
    assert s["honest_yield_max"] > s["honest_yield_min"] > 0
    assert s["calibration_population"].startswith("18 real arms")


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

def test_the_camouflaged_memoriser_defeats_the_novelty_arm_and_is_reported_as_such():
    """REVIEWER 3 (N2): the arm is NECESSARY and NOT SUFFICIENT, and this pins the size of the gap.

    A plagiarist who thickens each held-out shape at its boundary until its self-IoU falls below the
    radius keeps connectivity and distinctness (so the yield arm never fires), stays ~90-95%
    corpus-derived, and scores frac(nn >= 0.95) = 0 on both columns. Lowering the radius does not
    close this, it prices it: the evasion budget records the volume inflation required at each
    radius, and at r = 0.85 it is under 18%.

    This test exists so the limitation is checked rather than merely asserted. If a future change
    makes the arm actually sufficient, this test FAILS and the paper's sentence has to be revisited
    -- which is the correct direction for the failure to point.
    """
    d = _load()
    camo = d["summary"]["camouflage"]
    # every camouflaged population keeps connectivity and distinctness: the yield arm cannot see it
    for t in camo["targets"]:
        assert t["topo_yield"] >= d["definition"]["yield_cut"], (
            f"{t['emitter']} was caught by the yield arm, so the camouflage was not built correctly")
    # and yet each is at least `target` corpus-derived
    for t in camo["targets"]:
        assert t["self_iou"] >= t["target"] - 0.02, t
    # the gate does not see them: that IS the finding
    rows = {r["emitter"]: r for r in d["emitters"]}
    unseen = [t for t in camo["targets"]
              if rows[t["emitter"]]["nn_val_frac_gt_095_ge"] == 0.0
              and rows[t["emitter"]]["nn_train_frac_gt_095_ge"] == 0.0]
    assert len(unseen) >= 3, (
        "the camouflaged memorisers are now being caught; if that is a real improvement, update "
        "the paper -- the arm was documented as necessary-not-sufficient on this evidence")
    # the price of evasion, which is what makes the limitation structural rather than a bug
    curve = {c["r"]: c["inflation_pct"] for c in d["summary"]["evasion_budget"]["curve"]}
    assert curve[0.85] < 25.0, "evasion became expensive; re-measure before reusing the sentence"
    assert curve[0.95] < curve[0.85], "the budget must increase as the radius tightens"
    # the honest population is nowhere near any of them
    eb = d["summary"]["evasion_budget"]
    assert eb["honest_mean_nn_iou_max"] < 0.5


def test_the_ellipsoid_attacker_is_volume_matched_to_the_corpus():
    """REVIEWER 3 (N8): the shipped attacker was 4.25x denser than the corpus, so it was easier to
    catch than the attack it was meant to pin. The volume-matched version is now the one asserted."""
    m = _load()["summary"]["ellipsoid_volume_match"]
    assert m["ratio"] == pytest.approx(1.0, abs=0.05), (
        f"ellipsoid attack is not volume-matched: ratio {m['ratio']}")
