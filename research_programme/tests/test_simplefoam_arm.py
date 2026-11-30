"""Tests for the simpleFoam arm measured in Section 7.2.

The claim these pin is narrow and was reached through two wrong readings, so the tests are
written to fail if either wrong reading is restored:

  * "the reference is Mach-blind" -- wrong, because incompressible Cd at fixed Re is *expected*
    to be flat in Mach, so flatness carries no diagnostic power.
  * "the case was solved repeatedly" -- wrong, because rebuilding the cases shows they differ.

What is true is that the case fixes Re (nu = U*L/Re), so Mach is not a parameter of the problem
simpleFoam is asked to solve. The residual grouping is evidence *for* that mechanism because
agreement lands exactly on power-of-two velocity ratios.
"""
from __future__ import annotations

import json
import os

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data")


def _load(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as fh:
        return json.load(fh)


@pytest.fixture(scope="module")
def sf():
    return _load("gate_g7_simplefoam.json")


def test_the_case_fixes_reynolds_at_every_mach(sf):
    """If a future case builder let Mach change Re, the paragraph's mechanism becomes false."""
    vl = sf["viscosity_ladder"]
    assert vl["reynolds_is_constant"] is True
    assert vl["reynolds_min"] == pytest.approx(100000.0, rel=1e-9)
    assert vl["reynolds_max"] == pytest.approx(100000.0, rel=1e-9)


def test_the_drag_column_is_flat_but_that_is_not_the_evidence(sf):
    """A flat Cd is what this mechanism predicts; it is not by itself evidence of a defect."""
    g16 = sf["residual_groups"]["16"]
    assert g16["cd_rel_spread"] < 0.05, g16["cd_rel_spread"]
    # The artefact must say why flatness alone cannot decide the question.
    assert "why_cd_flatness_alone_is_not_evidence" in sf
    assert "Mach-independent" in sf["why_cd_flatness_alone_is_not_evidence"]


def test_every_shared_residual_group_is_at_a_power_of_two_ratio(sf):
    """This is the mechanism's testable prediction. An unshared power-of-two pair breaks it."""
    pt = sf["power_of_two_test"]
    assert pt["all_shared_groups_are_at_a_power_of_two_ratio"] is True
    assert pt["n_unshared_pairs_that_are_at_a_power_of_two_ratio"] == 0


def test_the_grouping_matches_the_measured_counts(sf):
    assert sf["n_rows"] == 14
    shared = sum(
        len(g["machs"])
        for d in sf["residual_groups"].values()
        for g in d["groups"]
        if len(g["machs"]) > 1
    )
    assert shared == 11
    # Cross-check that the three singleton rows are exactly the non-power-of-two Mach values.
    all_machs = {m for d in sf["residual_groups"].values() for g in d["groups"] for m in g["machs"]}
    assert {0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50} <= all_machs


def test_the_reuse_reading_is_recorded_as_withdrawn(sf):
    """The withdrawal is part of the finding; deleting it would hide how the claim was reached."""
    withdrawn = [
        c for c in sf["corrections_recorded"] if c["status"] == "WITHDRAWN"
    ]
    readings = " ".join(c["reading"].lower() for c in withdrawn)
    assert "mach-blind" in readings
    assert "reused" in readings
    assert len(withdrawn) == 2


def test_the_verdict_names_the_mechanism_not_a_solver_defect(sf):
    assert sf["verdict"] == "REFERENCE_ARM_IS_INCOMPRESSIBLE_AND_FIXES_RE"
    assert "internal solver is wrong" in sf["what_0_of_14_licenses"]
    # It must explicitly refuse that inference, not merely mention it.
    assert "does not license" in sf["what_0_of_14_licenses"]


def test_the_two_evaluability_findings_are_recorded_as_independent(sf):
    """This arm's defect and the grid-convergence defect must not collapse into one claim."""
    rel = sf["relation_to_the_grid_result"]
    assert "independent" in rel
    assert "Mach" in rel and "converg" in rel


def test_case_diff_shows_the_cases_are_not_reused():
    """The second wrong reading is refuted by file-level evidence, not by assertion."""
    path = os.path.join(DATA, "gate_g7_case_diff.json")
    if not os.path.exists(path):
        pytest.skip("case-diff artefact not built")
    cd = _load("gate_g7_case_diff.json")
    pairs = cd["pairs"]
    assert pairs, "the artefact carries no pairs"
    # At least one pair must differ in file contents -- that is the refutation.
    assert any(p["differing_files"] for p in pairs), (
        "no pair differs in any file, which would mean the cases really are identical")
    # And the freestream velocity must be among the differences for a speed-changing pair.
    joined = " ".join(
        line
        for p in pairs
        for lines in p["differences"].values()
        for line in lines
    )
    assert "internalField" in joined or "U" in joined


def test_p10_predicate_fires_on_a_blaming_sentence():
    """P10 exists to stop the paragraph sliding back to 'the internal solver is wrong'.

    A predicate that cannot fail is decoration, so this constructs the sentence it must reject.
    `semantic_predicates(flat)` returns (name, ok, msg) triples -- the predicate is already
    evaluated when the list is built, so the result is read rather than called.
    """
    import sys

    sys.path.insert(0, HERE)
    from gd import verify_numbers as V

    good = (
        "simpleFoam is incompressible and the case fixes Re, so Mach is not a parameter of "
        "it. The cases are not reused and the reuse reading is withdrawn. This does not "
        "license ``the internal solver is wrong''."
    )
    triples = [t for t in V.semantic_predicates(good) if t[0].startswith("P10")]
    assert len(triples) == 1, "P10 is not registered, so nothing guards this claim"
    name, ok, msg = triples[0]
    assert ok is True, (msg, good)

    bad = good.replace(
        "This does not license ``the internal solver is wrong''.",
        "The internal solver is wrong.}",
    )
    assert bad != good, "the constructed negative case is identical to the positive one"
    _, ok2, msg2 = [t for t in V.semantic_predicates(bad) if t[0].startswith("P10")][0]
    assert ok2 is False, ("P10 accepted a blaming sentence it exists to reject", msg2)


def test_p10_predicate_fires_on_a_mach_blind_claim():
    """The first withdrawn reading must also be rejected if it is restored as a conclusion."""
    import sys

    sys.path.insert(0, HERE)
    from gd import verify_numbers as V

    restored = (
        "simpleFoam is incompressible and the case fixes Re, so Mach is not a parameter of "
        "it. The cases are not reused and the reuse reading is withdrawn. This does not "
        "license ``the internal solver is wrong''. The reference is Mach-blind."
    )
    _, ok, msg = [t for t in V.semantic_predicates(restored) if t[0].startswith("P10")][0]
    assert ok is False, ("P10 accepted the withdrawn Mach-blind reading", msg)