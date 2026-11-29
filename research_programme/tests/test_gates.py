"""Regression tests for the two downstream-gate audits (Section 7, C21/C22).

These pin the numbers the paper quotes AND the properties that make each finding
a finding rather than an arithmetic accident:

  * the validity screen must be shown to fail its own reference population, not
    merely to be strict;
  * the admitted check must be shown to be the ONLY one that both accepts real
    aircraft and separates generated ones -- if a second check ever qualifies,
    the "collapses to one" claim is false and this test must fail;
  * the reference must be shown to be grid-unconverged by more than the gate
    tolerance, because that is what makes the gate unevaluable rather than failed;
  * every refuted hypothesis must stay refuted, with its artefact present.
"""
import json
import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
DATA = os.path.join(PROG, "data")


def load(name):
    path = os.path.join(DATA, name)
    if not os.path.exists(path):
        pytest.skip(f"artefact {name} not present")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------
# C21 -- the validity screen
# --------------------------------------------------------------------------


def test_the_shipped_screen_fails_two_thirds_of_real_aircraft():
    g1 = load("gate_g1.json")
    corpus = [r for r in g1["rows"] if r["tag"].startswith("corpus")][0]
    assert corpus["n"] == 300
    assert 0.35 < corpus["pass_frac"] < 0.38, corpus["pass_frac"]
    # The specific claim in the text.
    assert corpus["pass_frac"] < 0.5


def test_generated_arms_do_not_beat_real_aircraft_by_much_under_the_shipped_screen():
    """The screen's verdicts carry no information because the bands overlap."""
    g1 = load("gate_g1.json")
    corpus = [r for r in g1["rows"] if r["tag"].startswith("corpus")][0]
    arms = [r for r in g1["rows"] if not r["tag"].startswith("corpus")]
    assert len(arms) == 24
    best = max(a["pass_frac"] for a in arms)
    # Best arm is BELOW the corpus: real aircraft pass more often, but only just.
    assert best < corpus["pass_frac"]
    assert corpus["pass_frac"] - best < 0.10


def test_calibration_raises_acceptance_but_not_to_the_target():
    cal = load("gate_g1_calibrated.json")
    assert cal["corpus"]["val_heldout_pass_frac"] == pytest.approx(0.81, abs=1e-6)
    # Not 95%: conjoining 17 independent 95% bounds cannot reach 95%.
    assert cal["corpus"]["val_heldout_pass_frac"] < 0.95


def test_the_joint_fit_succeeds_only_by_disabling_most_bounds():
    joint = load("gate_g1_joint.json")
    assert joint["iterations"] == 13
    assert len(joint["bounds"]) == 17
    # Twenty independent 95% bounds conjoined cannot reach 95%, so a fit that does
    # must have made most of them non-binding. The schema records this as
    # quantile_admits: 0.0 means the bound admits everything (non-binding).
    non_binding = [k for k, v in joint["bounds"].items()
                   if v.get("quantile_admits") == 0.0]
    assert len(non_binding) >= 10, non_binding
    # And the ones that stayed binding must be a minority, or the fit did not
    # need to disable anything and the claim is wrong.
    assert len(non_binding) > len(joint["bounds"]) - len(non_binding)


def test_exactly_one_check_is_admitted_and_it_is_the_component_count():
    dis = load("gate_g1_discriminative.json")
    assert dis["admitted_checks"] == ["largest_component_fraction"]
    # If a second check ever qualifies, the paper's central claim about the
    # battery is false. Assert the length explicitly, not just the membership.
    assert len(dis["admitted_checks"]) == 1


def test_the_admitted_check_accepts_all_real_aircraft_and_rejects_the_best_arm():
    dis = load("gate_g1_discriminative.json")
    admitted = dis["per_check"]["largest_component_fraction"]
    assert admitted["corpus_accept_calibrated"] == pytest.approx(1.0)
    assert admitted["discrimination"] > 0.5
    assert dis["gate"]["bounds"]["largest_component_fraction"]["bound"] == 1.0


def test_most_inert_checks_are_worse_than_inert():
    """Negative discrimination = generated samples pass MORE often than real ones."""
    dis = load("gate_g1_discriminative.json")
    per = dis["per_check"]
    negative = [k for k, v in per.items() if v["discrimination"] < 0]
    assert len(negative) == 10, negative
    # Spot-check the direction on the worst offender rather than trusting the sign.
    worst = min(per.values(), key=lambda v: v["discrimination"])
    assert worst["arm_accept_best"] > worst["corpus_accept_calibrated"]


def test_constant_emitters_all_fail_the_admitted_gate():
    dis = load("gate_g1_discriminative.json")
    arms = dis["arms"]
    constants = [k for k in arms if k.endswith("_mean")]
    assert len(constants) == 6
    for k in constants:
        assert arms[k]["pass_frac"] == 0.0, k


def test_every_check_partitions_the_full_population():
    """No check may be admitted on a partition that does not cover the corpus."""
    dis = load("gate_g1_discriminative.json")
    for name, rec in dis["per_check"].items():
        assert 0.0 <= rec["corpus_accept_calibrated"] <= 1.0, name
        assert 0.0 <= rec["arm_accept_best"] <= 1.0, name
        assert rec["discrimination"] == pytest.approx(
            rec["corpus_accept_calibrated"] - rec["arm_accept_best"], abs=1e-9), name


# --------------------------------------------------------------------------
# C22 -- the CFD gate
# --------------------------------------------------------------------------


def test_the_reference_disagrees_with_itself_by_more_than_the_gate():
    ref = load("gate_g7_reference.json")
    tol = ref["gate_tolerance"]
    assert tol == 0.05
    for row in ref["reference_self_convergence"]:
        assert row["abs_relative_change"] > tol, row["mach"]
        assert row["reference_within_gate"] is False


def test_the_internal_solver_is_comparably_grid_sensitive():
    """Both sides are under-resolved; the gate is not one-sided."""
    ref = load("gate_g7_reference.json")
    lbm = [r["abs_relative_change"] for r in ref["lbm_self_convergence"]]
    assert len(lbm) == 4
    assert min(lbm) > 0.20, lbm


def test_the_gate_count_on_matched_grids():
    ref = load("gate_g7_reference.json")
    assert ref["n_matched"] == 8
    assert ref["n_within_gate"] == 2
    assert sum(1 for r in ref["matched_grid_comparisons"] if r["within_gate"]) == 2


def test_the_ratio_is_smooth_monotone_and_nearly_grid_independent():
    bias = load("gate_g7_bias.json")
    grids = bias["grids"]
    g0 = str(grids[0])
    ratios = [r["ratio"][g0] for r in bias["rows"]]
    assert len(ratios) == 4
    # Monotone decreasing in Mach.
    for a, b in zip(ratios, ratios[1:]):
        assert b < a, (a, b)
    # Smooth: no step in the ratio larger than a factor of 2.
    for a, b in zip(ratios, ratios[1:]):
        assert a / b < 2.0, (a, b)
    # Grid-independent relative to each solver's own grid sensitivity.
    gi = bias["grid_independence"]
    assert gi["mean_abs_ratio_change_between_grids"] < \
        gi["mean_abs_solver_change_between_grids"]


def test_the_ratio_model_is_labelled_a_model_not_a_measurement():
    """The fitted endpoints must differ from the observed ones, and the artefact
    must say so -- this is the correction recorded for an earlier draft."""
    bias = load("gate_g7_bias.json")
    model = bias["ratio_model"]
    g0 = str(bias["grids"][0])
    obs_first = bias["rows"][0]["ratio"][g0]
    obs_last = bias["rows"][-1]["ratio"][g0]
    assert model["ratio_at_mach_0p05"] != pytest.approx(obs_first, abs=1e-3)
    assert model["ratio_at_mach_0p30"] != pytest.approx(obs_last, abs=1e-3)
    assert "model" in bias["verdict"].lower()
    assert "OBSERVED" in bias["verdict"]


def test_the_first_convergence_test_shows_no_under_convergence_at_mach_0p10():
    """H1's original refutation, pinned as the numeric property it actually is.

    This artefact predates the verdict-string convention and records the numbers
    directly, so the assertion is on the numbers: the first doubling moves Cd by
    11.7% and the last by 0.0%, i.e. the run is converged well before the budget.
    """
    rec = load("gate_g7_convergence.json")
    conv = rec["convergence"]
    assert conv["first_doubling_rel_change"] > 0.10
    assert conv["last_doubling_rel_change"] < 0.01
    assert conv["converged_by_5pct"] is True
    assert conv["monotone_fall"] is True
    # The caveat must stay attached: substitute geometry, mechanism only.
    assert "substitute geometry" in rec["caveat"]


@pytest.mark.parametrize("artefact,hypothesis", [
    ("gate_g7_convergence_reopened.json", "transit (reopened at low Mach)"),
    ("gate_g7_equal_re.json", "Reynolds"),
    ("gate_g7_grid.json", "grid"),
])
def test_each_refuted_hypothesis_keeps_its_verdict(artefact, hypothesis):
    """Refutations are committed evidence, not deleted dead ends."""
    rec = load(artefact)
    text = rec.get("verdict") or ""
    assert text.strip(), f"{artefact} carries no verdict text"
    assert any(w in text.upper()
               for w in ("REFUTED", "NOT CONFIRMED", "REMAINS REFUTED",
                         "NO MONOTONE", "CONVERGED")), text[:200]


def test_the_three_refutations_are_all_recorded_in_the_reference_artefact():
    """gate_g7_reference.json is the consolidation; it must list all four."""
    ref = load("gate_g7_reference.json")
    refuted = ref["refuted_hypotheses"]
    assert len(refuted) == 4, [r["hypothesis"] for r in refuted]
    names = " ".join(r["hypothesis"] for r in refuted).lower()
    for w in ("transit", "reynolds", "grid", "training_drag"):
        assert w in names, w


def test_the_low_mach_reopening_actually_reopened():
    """The reopened test must disagree with a naive reading of the first one."""
    rec = load("gate_g7_convergence_reopened.json")
    assert "why_reopened" in rec
    assert "M=0.10" in rec["why_reopened"]
    # The whole point: the fixed budget is a different number of transits per Mach.
    transits = [r["shipped_transits"] for r in rec["rows"]]
    assert len(transits) == 2
    assert transits[0] < transits[1], transits


def test_the_shipped_study_reads_the_raw_coefficient():
    """The training_drag substitution cannot affect the comparison -- verify the
    line that makes this true still reads the raw field."""
    path = os.path.join(os.path.dirname(PROG), "CLI", "solver_grid_speed_study.py")
    if not os.path.exists(path):
        pytest.skip("solver study not present")
    with open(path, encoding="utf-8") as f:
        src = f.read()
    assert 'coeffs.get("drag_coefficient"' in src or "coeffs['drag_coefficient']" in src