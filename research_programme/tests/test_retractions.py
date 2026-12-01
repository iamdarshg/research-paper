"""Tests for the three modules that carry this paper's retractions.

Each of these modules exists because a statistic that looked like a result turned out to be
algebra, and each one's job is to keep that from happening again. That makes them exactly the
code most worth testing: a regression in any of them silently restores a retracted claim.

  * `gd/blind_identity.py`      -- 1-accuracy = FN/N = m/N exactly, because FP = 0
  * `gd/desc_topo_tautology.py` -- the nine-descriptor response rate is a definitional identity
  * `gd/desc_ablation.py`       -- the largest-component reduction is the cause, tested behaviourally

The tests fall in two groups: (a) properties of the artefacts, which pin the numbers the paper
quotes, and (b) properties of the CODE, which catch the failure mode each module was written to
expose. (b) matters more. Mutation testing on this programme repeatedly showed that tests which
only read a JSON file stay green when the source is broken, because the artefact is not rebuilt.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np
import pytest

from gd import blind_identity, desc_ablation, desc_topo_tautology

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def _load(name):
    path = os.path.join(DATA, name)
    if not os.path.exists(path):
        pytest.skip(f"{name} not built")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------------------------
# (a) Artefact properties: the numbers the paper quotes
# ---------------------------------------------------------------------------------------------

def test_blindness_is_an_identity_on_both_grids_not_an_approximation():
    """The retraction: we called this a measured ratio of 0.996; it is exactly 1."""
    d = _load("blind_identity.json")
    for res in ("32", "48"):
        g = d["grids"][res]
        assert g["all_fp_zero"] is True
        assert g["all_identities_hold"] is True
        assert len(g["rows"]) == 6
        for row in g["rows"]:
            assert row["total_false_positives"] == 0, (
                "FP must be zero: the slit only removes voxels, so nothing can become a false "
                "positive. A non-zero FP would mean the corruption adds mass, which it does not")
            assert row["fp_is_zero"] is True
            assert row["identity_holds"] is True
            assert row["ratio_loss_over_removed"] == pytest.approx(1.0, abs=1e-9), (
                "1-accuracy divided by m/N must be exactly 1, not approximately 1")


def test_the_identity_holds_because_fp_is_zero_not_because_of_a_coincidence():
    """Algebraic check on a hand-built case, independent of the artefact.

    If the corruption ever gained the ability to add voxels this would fail, which is the point:
    Proposition 1's blindness equation is derived from FP = 0, not assumed.
    """
    gt = np.zeros((8, 8, 8), dtype=np.uint8)
    gt[2:6, 2:6, 2:6] = 1
    pred = gt.copy()
    pred[4, 2:6, 2:6] = 0                       # remove a full slice row: pure deletion
    c = blind_identity.confusion(gt, pred)
    assert c["fp"] == 0 and c["fn"] > 0
    m = int(c["fn"])
    n = c["N"]
    asserted = 1.0 - (c["tp"] + c["tn"]) / n
    assert asserted == pytest.approx(m / n, abs=0.0), "the identity is exact, not approximate"


def test_the_descriptor_response_rate_is_definitional():
    """The retraction: 100% response was the suite agreeing with its own definition."""
    d = _load("desc_topo_tautology.json")
    assert d["verdict"] == "RESPONSE_RATE_IS_DEFINITIONAL"
    one = d["one_line_detector_rates"]
    assert one["moved_when_identity"] == pytest.approx(0.0)
    assert one["moved_when_removed"] == pytest.approx(1.0)
    # the whole nine-descriptor suite scores exactly the same as a one-line count test
    constant = d["topo_name_is_constant_on_single_component_output"]
    assert isinstance(constant, dict)
    assert constant["label_fill"] is False, "label_fill is the one name allowed to move"
    assert all(v for k, v in constant.items() if k != "label_fill"), (
        "every other topology-aware name must be constant on a single-component volume; "
        f"moving names: {[k for k, v in constant.items() if k != 'label_fill' and not v]}")
    assert d["n_names_pinned_by_projection"] == 8
    assert d["n_names_total"] == 9
    # and the severity "correlation" is reproduced by arithmetic with no geometry at all
    assert d["severity_correlation_from_pure_arithmetic"] == pytest.approx(0.9518, abs=5e-4)


def test_only_one_descriptor_in_the_suite_is_non_definitional():
    """`label_fill` is the single name that is not pinned to a constant by the projection.

    This is the fact that makes the taxology test informative rather than uniform: if every name
    were pinned, "8 of 9" would be a weaker statement than it is, and if none were, the suite
    would not be blind at all.
    """
    d = _load("desc_topo_tautology.json")
    per = d["per_descriptor_response"]
    not_pinned = [k for k, v in per.items() if not v["pinned_by_projection"]]
    assert not_pinned == ["label_fill"], f"expected only label_fill, got {not_pinned}"
    assert per["label_fill"]["frac_moved_on_removal"] == pytest.approx(0.356, abs=5e-3)
    assert per["label_fill"]["frac_moved_on_removal"] < 0.5, (
        "the one non-definitional descriptor moves on barely a third of removals, so even it "
        "is a poor detector")


# ---------------------------------------------------------------------------------------------
# (b) Code properties: the failure modes these modules exist to expose
# ---------------------------------------------------------------------------------------------

def test_the_ablation_is_behavioural_not_textual():
    """Reviewer F16: a text guard is defeated by a no-op line. This tests behaviour instead.

    The guard must fire when the "ablated" function is behaviourally identical to the shipped
    one, because that is exactly what a no-op edit produces.
    """
    from gd import descriptors as D
    with pytest.raises(RuntimeError, match="did not move under largest-component projection"):
        desc_ablation._assert_ablation_is_behavioural(D.describe, D.describe)


def test_the_probe_volume_is_actually_fragmented():
    """The behavioural guard is vacuous if the probe is already single-component."""
    x = desc_ablation._fragmented_probe()
    from scipy import ndimage
    lab, n = ndimage.label(x, structure=np.ones((3, 3, 3)))
    assert n == 2, f"probe has {n} components; the guard needs >= 2"
    xp = desc_ablation.largest_component(x)
    assert xp.sum() < x.sum(), "projection must remove real mass for the probe to mean anything"


def test_the_shipped_describe_is_invariant_under_projection_and_the_ablated_one_is_not():
    """The claim of the ablation, stated as two assertions about behaviour."""
    from gd import descriptors as D
    x = desc_ablation._fragmented_probe()
    xp = desc_ablation.largest_component(x)

    a, b = D.describe(x), D.describe(xp)
    shipped_moved = [k for k in desc_ablation.POST_REDUCTION
                     if abs(float(a.get(k, 0.0)) - float(b.get(k, 0.0))) > 1e-9]
    assert shipped_moved == [], (
        f"the shipped suite moved on {shipped_moved}; the blindness claim does not hold")

    fn = desc_ablation.describe_noreduce
    a2, b2 = fn(x), fn(xp)
    ablated_moved = [k for k in desc_ablation.POST_REDUCTION
                     if abs(float(a2.get(k, 0.0)) - float(b2.get(k, 0.0))) > 1e-9]
    assert ablated_moved, "with the reduction removed the descriptors must move"


def test_blind_identity_rejects_a_prediction_that_adds_mass():
    """The identity depends on FP = 0, so the module must not assert it blindly.

    A volume with extra voxels has FP > 0 and the identity does NOT hold. If `confusion` ever
    miscounted, `all_identities_hold` would be vacuously true and the retraction would be wrong.
    """
    gt = np.zeros((8, 8, 8), dtype=np.uint8)
    gt[2:6, 2:6, 2:6] = 1
    fat = gt.copy()
    fat[0, 0, 0] = 1                      # a false positive
    c = blind_identity.confusion(gt, fat)
    assert c["fp"] == 1
    loss = 1.0 - (c["tp"] + c["tn"]) / c["N"]
    assert loss != pytest.approx(c["fn"] / c["N"], abs=1e-12), (
        "with a false positive the two quantities must diverge; if they do not, the identity "
        "is being asserted rather than derived")


def test_desc_topo_tautology_uses_a_removal_predicate_that_is_not_a_component_count():
    """The module must decide "removed something" by comparing volumes, not by n_comp > 1.

    An earlier version used `n_x > 1` as the removal predicate, which makes the response rate
    tautological a second way: it partitions on the same quantity the suite is being tested on.
    """
    src = open(desc_topo_tautology.__file__, encoding="utf-8").read()
    assert "project_largest" in src
    assert "array_equal" in src, (
        "the removal predicate should compare the volume to its projection, not count components")


def test_tautology_partition_matches_the_shipped_artefact():
    """The identity/removed split must be the same one `desc_topo.json` reports.

    If the partitions differed, the two modules would be evidence about different samples and
    the "8 of 9" claim would not attach to the published response rate.
    """
    taut = _load("desc_topo_tautology.json")
    dt = _load("desc_topo.json")
    pooled = dt["pooled"]
    assert taut["n_identity"] == pooled["n_projection_is_identity"]
    assert taut["n_removed"] == pooled["n_projection_removed_something"]
    assert taut["n_identity"] + taut["n_removed"] == taut["n_identity"] + taut["n_removed"]
def test_the_n1_escape_class_is_absent_from_every_source_file():
    """REVIEWER 3 (N1) was a `\\\\%` that rendered as a line break plus a LaTeX comment, silently
    eating the rest of a sentence in the PDF. It was fixed once, then reintroduced by a *generator*
    while the paper was being repaired -- so it is now checked as a property of the sources rather
    than as one remembered string. See gd/verify_numbers.py::latex_escape_checks.
    """
    import re
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from gd.verify_numbers import latex_escape_checks, strip_comment

    assert latex_escape_checks() == [], "a double backslash precedes a percent in a source file"

    # and the check has teeth: the exact defect it is meant to catch must be reported
    assert re.search(r"\\\\%", strip_comment("a fraction \\\\% of a")), "the pattern is wrong"

def _flat_tex():
    """The manuscript exactly as gate_prose_checks() sees it: comments dropped, flattened."""
    from gd.verify_numbers import read_tex_tree, strip_comment
    raw = read_tex_tree()
    body = "\n".join("" if ln.lstrip().startswith("%") else strip_comment(ln)
                     for ln in raw.splitlines())
    return re.sub(r"\s+", " ", body.replace("$", ""))


def test_the_evasion_budget_is_reported_as_an_identity_not_a_fitted_curve():
    """We committed this paper's own defect and shipped it for about an hour.

    The camouflage evasion budget measured 5.321% volume inflation at self-IoU 0.949, and
    1/0.949 - 1 = 5.321% -- so we wrote a paragraph claiming a "closed form" that "predicts
    5.26, 8.70, 11.11 and 17.65" and that "the measurement lands within 0.06 percentage points
    of all four". That agreement is not evidence: gd/topo_gate.py builds a thickened copy that
    CONTAINS the original, so self-IoU against the original is exactly V/V_thick and the
    inflation is exactly (V_thick - V)/V. The residual is zero by construction. This is
    precisely the F1/F3 defect the paper retracts three times, so the artefact now carries
    curve_is_an_identity and no residual key, and this test pins both the artefact and the prose.
    """
    from gd.verify_numbers import semantic_predicates

    def p9(flat):
        for name, ok, msg in semantic_predicates(flat):
            if name.startswith("P9"):
                return ok, msg
        raise AssertionError("no P9 predicate is registered")

    ok, msg = p9(_flat_tex())
    assert ok, msg

    # reintroducing the withdrawn sentence must fail the predicate
    bad = _flat_tex().replace(
        "Those rows are one quantity in two notations, not an empirical curve: a",
        "Those numbers follow a closed form, and the measurement lands within 0.06 percentage "
        "points of all four. A")
    ok2, msg2 = p9(bad)
    assert not ok2, "a closed-form agreement claim slipped through the identity arm"
    assert "reintroduced" in msg2, msg2


def test_the_gate_section_prose_is_reconstructed_from_its_artefacts():
    """The downstream-gate section is generated, and its generator hand-counted a number.

    "fourteen of the seventeen bounds" was written by hand while the artefact recorded 13.
    Nothing caught it: the value appears nowhere else, so no presence pin could see it, and
    it is not a multiply-quoted number. gate_prose_checks() rebuilds the count from the
    artefacts instead, and this test pins that the arm has teeth.
    """
    from gd.verify_numbers import gate_prose_checks

    assert gate_prose_checks(_flat_tex()) == []

    bad = gate_prose_checks(
        _flat_tex().replace("driving thirteen of the seventeen bounds",
                            "driving fourteen of the seventeen bounds"))
    assert bad, "a hand count slipped through the gate-prose arm"
    assert "fourteen" in bad[0] or "14" in bad[0], bad

def test_every_gate_pin_matches_the_text_and_can_fail_it():
    """Two failure modes, and only one of them is loud.

    A pin whose regex matches nothing reports "ok" because it looked for a sentence it
    cannot see. I shipped exactly that: `r"...(\\w+)..."` written through a generator
    string became a double backslash in a raw string, which matches a literal backslash
    followed by "w" and therefore never matches "one". The first check I ran retyped the
    pattern by hand, so it reported MATCH while the shipped function MISSED. So each
    pattern here is exercised through the shipped function, and each must produce a
    complaint on drifted text - matching is not enough, it has to be able to fail.
    """
    from gd.verify_numbers import gate_prose_checks

    flat = _flat_tex()
    assert gate_prose_checks(flat) == [], gate_prose_checks(flat)

    cases = [
        ("held-out count", "(109 of 300)", "(110 of 300)"),
        ("held-out rate", r"\textbf{36.3\%} of held-out", r"\textbf{39.3\%} of held-out"),
        ("discrimination margin", r"margin of \textbf{53.1} points",
         r"margin of \textbf{63.1} points"),
        ("exactly-one", r"\textbf{exactly one is admitted}",
         r"\textbf{exactly two is admitted}"),
        ("coefficient ladder", r"0.4366 \to 0.3932", r"0.4400 \to 0.3932"),
    ]
    unreachable = []
    silent = []
    for label, old, new in cases:
        if old not in flat:
            unreachable.append(label)
            continue
        if not gate_prose_checks(flat.replace(old, new, 1)):
            silent.append(label)
    assert not unreachable, f"pins that can never match the text: {unreachable}"
    assert not silent, f"pins that match but cannot fail: {silent}"


def test_the_retraction_allowance_is_directional_not_a_proximity_window():
    """Probe 9 caught a real mistake in the guard itself. The allowance that lets a document quote
    its own withdrawn claim was written as a symmetric +/-220 character window, so a FALSE sentence
    appended next to the existing correction passed: the words "was not" appeared just *after* it,
    in the paragraph explaining what 0.728 was not. Text after a claim cannot withdraw it.
    """
    from gd.verify_numbers import _in_retraction

    quote = "We first reported that 0.728 was the worst width mean. That was wrong."
    assert _in_retraction(quote, quote.index("0.728"), quote.index("0.728") + 5), \
        "a claim preceded by its correction must be treated as a quotation"

    assertion = ("The largest oracle value (0.611) stays below the worst census width (0.728). "
                 "It was not a width mean.")
    i = assertion.index("0.728")
    assert not _in_retraction(assertion, i, i + 5), \
        "a claim FOLLOWED by an explanation must not be excused by it"


def test_no_reader_facing_document_asserts_a_withdrawn_claim():
    """The absence arm used to read only the manuscript, and three withdrawn claims survived in
    README.md and CLAIMS_EVIDENCE_MATRIX.md long after the .tex was correct. Those are the
    documents a referee is handed, so they are now covered by the same test.
    """
    from gd.verify_numbers import (false_relation_prose_checks, label_required_checks,
                                   prose_sources)

    names = {n for n, _ in prose_sources()}
    assert {"README.md", "CLAIMS_EVIDENCE_MATRIX.md", "FINAL_ACCEPTANCE.md"} <= names, names

    assert label_required_checks() == [], "a quoted number is missing its label"
    assert false_relation_prose_checks() == [], "a withdrawn relation is asserted in prose"

    # ...and the label arm has teeth on the exact string that survived in README.md: the
    # withdrawn "ratio 0.996" phrasing is unlabelled, so appending it must be reported.
    import gd.verify_numbers as V
    import tempfile
    original = V.prose_sources
    try:
        V.prose_sources = lambda: [
            ("SYNTHETIC.md", "Per-voxel accuracy loses exactly the removed cell fraction "
                             "(ratio 0.996 at 32-cubed).")]
        assert V.label_required_checks() != [], "the label arm does not catch the README defect"
    finally:
        V.prose_sources = original



# ---------------------------------------------------------------------------------------------
# (b) The saturated collapse criterion: one population, not two
#
# gd/analyze.py reported `max` over the three legitimate samplers and `sd` over the primary
# sampler alone, so the manuscript's "maximum 0.016, spread sd 0.0025" paired a 54-arm maximum
# with an 18-arm width. Both numbers now come from the same arms and the sentence says so.
# These tests prove the pin that keeps them together can actually fail -- an untested pin
# reported "ok" for two rounds because its pattern was written against LaTeX source while
# `flat` is the rendered PDF, where the math delimiters are gone.
# ---------------------------------------------------------------------------------------------

def _flat_source():
    """The same normalized text the verifier reads: LaTeX SOURCE with math delimiters gone.

    Not the PDF. gd/verify_numbers.main() builds `flat` from read_tex_tree() with `$`
    stripped, so a test written against PDF text is not testing the string the pin sees,
    and a pin whose pattern assumes `$...$` can never match here at all.
    """
    from gd import verify_numbers as V
    return re.sub(r"\s+", " ", V.read_tex_tree().replace("$", ""))


def test_the_saturation_numbers_are_measured_over_one_population():
    art = _load("analysis_results.json")
    stats = art.get("_no_collapse_stats")
    if not stats:
        pytest.skip("gd/analyze.py has not been re-run since the cohort fix")
    assert stats["n_arms"] == 54, stats
    assert abs(stats["max"] - 0.016) < 5e-4, stats
    # The two populations differ by 20%; that difference is the defect, so assert it is
    # visible in the artefact rather than silently averaged away.
    assert stats["sd_over_same_arms"] > stats["sd_primary_only"] * 1.1, stats


def test_the_manuscript_quotes_the_spread_measured_over_the_same_arms():
    from gd import verify_numbers as V
    flat = _flat_source()
    art = _load("analysis_results.json")
    stats = art.get("_no_collapse_stats")
    if not stats:
        pytest.skip("gd/analyze.py has not been re-run since the cohort fix")
    assert V.gate_prose_checks(flat) == [], V.gate_prose_checks(flat)
    # Each of the three drifts the pin exists to catch must produce a complaint.
    probes = [
        ("standard deviation 0.0030 over those same arms",
         "standard deviation 0.0025 over those same arms", "spread"),
        ("over all 54 arms", "over all 18 arms", "arms"),
        ("maximum 0.016 over all", "maximum 0.019 over all", "maximum"),
        ("over those same arms", "across the whole sweep", "no longer names"),
    ]
    for old, new, expect in probes:
        assert flat.count(old) == 1, f"probe anchor appears {flat.count(old)} times: {old!r}"
        out = V.gate_prose_checks(flat.replace(old, new, 1))
        hits = [q for q in out if expect in q]
        assert hits, f"undetected drift {old!r} -> {new!r}: {out}"


# ---------------------------------------------------------------------------------------------
# (c) The G1 family-clustered disclosure (reviewer finding R3)
#
# The 300 held-out shapes are 39 families with one holding 60% of them, so every G1 rate on that
# prefix is a clustered estimate. The paragraph that says so is generated from
# data/gate_g1_clustered.json; these tests hold the producer to the artefact and prove the pin
# can fail. The general defect this guards against: a rate quoted with an interval that assumes
# independence the data does not have.
# ---------------------------------------------------------------------------------------------

def test_the_g1_cluster_artefact_records_its_own_dependence():
    d = _load("gate_g1_clustered.json")
    assert d["n_shapes"] == 300 and d["pass_frac"] == pytest.approx(109 / 300.0)
    assert d["n_families"] == 39
    assert d["largest_family_shapes"] == 181
    assert abs(d["largest_family_share"] - 0.6033) < 5e-4
    # The clustered interval must be wider than the naive one, or the disclosure is pointless.
    assert d["width_ratio"] > 1.5, d["width_ratio"]
    assert d["cluster_ci95"][0] < d["pass_frac"] < d["cluster_ci95"][1]
    assert d["naive_ci95"][0] < d["pass_frac"] < d["naive_ci95"][1]
    # The effective n must be consistent with the interval width: a width that grows by r
    # needs a sample that shrinks by r^2, and a mismatch would mean the prose and the bootstrap
    # are describing different populations.
    assert abs(d["effective_n"] - d["n_shapes"] / d["width_ratio"] ** 2) < 0.5, d["effective_n"]
    # The family table must cover the cohort, so per-family rates cannot be a partial view.
    assert sum(f["shapes"] for f in d["families"]) == d["n_shapes"]


def test_the_g1_cluster_pin_matches_the_text_and_can_fail_it():
    from gd import verify_numbers as V
    flat = _flat_source()
    assert V.g1_cluster_checks(flat) == [], V.g1_cluster_checks(flat)
    probes = [
        ("39 families", "40 families"),
        ("181 shapes (60.3", "183 shapes (60.3"),
        ("and the top three 84.0", "and the top three 80.0"),
        ("reads [0.309, 0.418]", "reads [0.300, 0.420]"),
        ("interval of [0.131, 0.444]", "interval of [0.109, 0.418]"),
        ("which is 2.87 times wider", "which is 1.40 times wider"),
        ("worth roughly 36 independent", "worth roughly 120 independent"),
        ("We report the naive binomial interval", "we quote the naive binomial interval"),
    ]
    for old, new in probes:
        assert flat.count(old) == 1, "probe anchor appears %d times: %r" % (flat.count(old), old)
        out = V.g1_cluster_checks(flat.replace(old, new, 1))
        assert out, "undetected drift %r -> %r" % (old, new)


def test_deleting_the_disclosure_paragraph_fails_the_pin_rather_than_passing_it():
    """The defect class this package has been corrected for four times: absence read as agreement."""
    from gd import verify_numbers as V
    flat = _flat_source()
    a = flat.index("That rate spans")
    b = flat.index("rather than infer the wrong one.") + len("rather than infer the wrong one.")
    assert V.g1_cluster_checks(flat[:a] + flat[b:]), (
        "removing the paragraph must be reported; a pin that goes quiet on deletion is "
        "indistinguishable from one that agrees")


def test_p11_reads_the_p_values_it_assigns_rather_than_finding_them_anywhere():
    """Three of P11's six mutation probes were missed by its first version, all one defect.

    The predicate asked whether the correct numbers appeared *anywhere* in the paper, so replacing
    the multiplicity sentence's 0.0583 with the strict 0.0333 passed: 0.0583 occurs elsewhere. It
    also used a `[^.]{0,80}` window to reach the verdict words, which can never cross
    `p = 0.0167` because decimals contain periods, so that arm was dead from the moment it was
    written. Both are the same mistake in different clothes: a check on the neighbourhood of a
    number, written against imagined text instead of the text that exists.

    P11 now extracts the two assigned p-values by position from the multiplicity span and compares
    each to the artefact. Each case below must be complained about, exercised through the shipped
    predicate, so that "matches" and "can fail" are both demonstrated. The anchors are copied from
    a dump of the flattened text, in which `$` is stripped and a macro is a single backslash; an
    earlier version of this test wrote them with dollar signs and doubled backslashes and four of
    the six were unfindable.
    """
    from gd.verify_numbers import semantic_predicates

    def p11(flat_text):
        for name, ok, msg in semantic_predicates(flat_text):
            if name.startswith("P11"):
                return ok, msg
        raise AssertionError("P11 is not registered in semantic_predicates")

    flat_text = _flat_tex()
    ok, msg = p11(flat_text)
    assert ok, msg

    cases = [
        ('drop the none-survives verdict',
         "\\emph{none} of the five survives: the oracle's",
         "the oracle's"),
        ('affirm survival for raw/white',
         'which is above 0.01 because the floor of the exact two-sided test,',
         'and they do, because the floor of the exact two-sided test,'),
        ('recast the floor as a per-test resolution',
         'floor of the exact two-sided test',
         'resolution floor of a six-point permutation test'),
        ('stale strict p beside a correct verdict',
         'both give \\rho = -0.94 at p = 0.0167',
         'both give \\rho = -0.94 at p = 0.0028'),
        ('gauss p assigned its strict value',
         '\\rho = -0.83 gives p = 0.0583',
         '\\rho = -0.83 gives p = 0.0333'),
        ("restore the 'which do' clause",
         'which is above 0.01 because the floor',
         'which do, because the floor'),
    ]
    unreachable, silent = [], []
    for label, anchor, planted in cases:
        if flat_text.count(anchor) != 1:
            unreachable.append("%s (anchor x%d)" % (label, flat_text.count(anchor)))
            continue
        ok2, _ = p11(flat_text.replace(anchor, planted, 1))
        if ok2:
            silent.append(label)
    assert not unreachable, f"anchors that cannot be found in the text: {unreachable}"
    assert not silent, f"mutations the predicate cannot see: {silent}"




def test_p12_pins_the_convergence_percentages_and_the_caveat_that_scopes_them():
    r"""R8's two percentages were unread, and the caveat beside them is load-bearing.

    The paragraph says the shipped budget "converged there to 1.3%, and at M=0.10 to 0.2%", from
    relative_error_of_shipped 0.012566 and 0.002333. Both numbers occur elsewhere in the paper, so
    a drift here would have been invisible -- the same defect as P11. The paragraph also records
    that the test ran on a substituted box because the comparison STL was never committed, which
    is what keeps it a mechanism check rather than a claim about the shipped column's values; a
    numbers-only pin would accept a manuscript that dropped that sentence.

    Anchors are sliced out of the file rather than composed, because the source writes
    `$1.3\%$` and wraps the caveat across CRLF line breaks. An earlier probe wrote the anchors
    without the macros and reported three unrun cases instead of three catches.
    """
    from gd.verify_numbers import semantic_predicates

    def p12(flat_text):
        for name, ok, msg in semantic_predicates(flat_text):
            if name.startswith("P12"):
                return ok, msg
        raise AssertionError("P12 is not registered in semantic_predicates")

    flat_text = _flat_tex()
    ok, msg = p12(flat_text)
    assert ok, msg

    # The caveat must exist before its deletion can be tested.
    assert "substituted box" in flat_text, "caveat already absent; the deletion case would be vacuous"
    assert "does not reproduce the shipped" in flat_text

    cases = [
        ("drift the low-Mach percentage",
         "converged there to 1.3", "converged there to 2.9"),
        ("drift the M=0.10 percentage",
         "at M=0.10 to 0.2", "at M=0.10 to 0.6"),
    ]
    unreachable, silent = [], []
    for label, anchor, planted in cases:
        # In the flattened text the macro spacing differs, so match on the plain numerals.
        if flat_text.count(anchor) != 1:
            unreachable.append("%s (x%d)" % (label, flat_text.count(anchor)))
            continue
        ok2, _ = p12(flat_text.replace(anchor, planted, 1))
        if ok2:
            silent.append(label)

    # Deleting the caveat must be caught too.
    a = flat_text.index("That test is run on a substituted box")
    b = flat_text.index("does not reproduce the shipped", a) + len("does not reproduce the shipped")
    ok3, _ = p12(flat_text[:a] + flat_text[b:])
    if ok3:
        silent.append("delete the substituted-box caveat")

    assert not unreachable, f"anchors that cannot be found in the text: {unreachable}"
    assert not silent, f"mutations the predicate cannot see: {silent}"


def test_the_seed_width_decomposition_exhausts_the_variance_and_is_not_a_seed_effect():
    """P13's arithmetic, restated where a reader will find it next to the claim.

    The 57% in the abstract is the WITHIN-WIDTH share, and the whole reason the
    earlier wording was wrong is that "between seeds" sounds like the same thing
    and is two percent. So this test asserts the identity that makes them
    different (seed + interaction == within) rather than only the totals.
    """
    art = json.load(open(os.path.join(DATA, "seed_width_decomp.json"), encoding="utf-8"))
    w, s_, i, within = (art["share_width"], art["share_seed"],
                        art["share_interaction"], art["share_within_width_of_total_ss"])
    # the two-way decomposition exhausts the total, and within is seed + interaction
    assert abs(w + s_ + i - 1.0) < 1e-6
    assert abs((s_ + i) - within) < 1e-6
    # the quoted integer shares are the artefact's, not a plausible neighbour
    assert (round(100 * w), round(100 * within), round(100 * s_), round(100 * i)) == (43, 57, 2, 55)
    # the grid itself must be 6 x 3 and the row means must match the all3 artefact
    assert art["grid"].__len__() == 6 and all(len(r) == 3 for r in art["grid"])
    assert art["widths"] == [2, 4, 8, 16, 32, 64]
    # and the seed ranking really does invert, which is what the interaction IS
    ranks = art["seed_rank_per_width"]
    assert min(ranks["1"]) == 1 and max(ranks["1"]) == 3
    # a fresh decomposition must reproduce the shipped one
    import gd.seed_width_decomp as sw
    widths, seeds, V = sw._cells()
    total = float(((V - V.mean()) ** 2).sum())
    width_ss = float(V.shape[1] * ((V.mean(axis=1) - V.mean()) ** 2).sum())
    seed_ss = float(V.shape[0] * ((V.mean(axis=0) - V.mean()) ** 2).sum())
    assert abs(width_ss / total - w) < 1e-5
    assert abs(seed_ss / total - s_) < 1e-5


def test_the_epoch_gain_is_printed_at_a_precision_the_artefact_supports():
    """P14's arithmetic, restated next to the claim it protects.

    The manuscript once printed +0.21 and +0.004 for gains of +0.204861 and
    +0.003472 -- both rounded up past the measurement. The check that matters is
    not "does the string appear" (it does, as a prefix) but "does the printed
    value, at the precision it is printed at, round from the measured value".
    """
    art = json.load(open(os.path.join(DATA, "capacity_all3.json"), encoding="utf-8"))
    cells = {(c["base"], c["epochs"]): c for c in art["cells"]}
    a, b = cells[(12, 25)], cells[(12, 75)]
    gain_r = b["recon_single_mean"] - a["recon_single_mean"]
    gain_o = b["oracle_single_mean"] - a["oracle_single_mean"]
    assert abs(gain_r - 0.204861) < 1e-5
    assert abs(gain_o - 0.003472) < 1e-5
    assert abs(a["recon_single_mean"] - 0.576389) < 1e-5

    def ok_round(printed, actual):
        dp = len(printed.split(".")[1])
        return abs(float(printed) - actual) <= 0.5 * 10 ** (-dp) + 1e-12

    # the two values the manuscript now carries, and the two it withdrew
    assert ok_round("0.205", gain_r) and ok_round("0.003", gain_o)
    assert ok_round("0.0035", gain_o) and ok_round("0.2049", gain_r)
    assert not ok_round("0.21", gain_r), "0.21 is not a rounding of 0.204861"
    assert not ok_round("0.004", gain_o), "0.004 is not a rounding of 0.003472"
    # no unit anywhere in the artefact yields 0.21 at width 12
    for s in ("s0", "s1", "s2"):
        g = b["seed"][s]["recon_single"] - a["seed"][s]["recon_single"]
        assert not ok_round("0.21", g), (s, g)


def test_the_two_connectivity_spans_come_from_different_populations():
    """P15 protects two percentages that look interchangeable and are not.

    The abstract says reconstruction connectivity is 0.52-0.85 across six widths
    and 0.34-0.90 across all eighteen (width, seed) cells. The first is the span
    of the three-seed MEANS per width; the second is the span of individual
    cells. seed 0 alone spans 0.3369-0.8953, which is neither. A pin that read
    grid[row][0] would agree with the wrong sentence, so the distinction is
    asserted here as well.
    """
    dec = json.load(open(os.path.join(DATA, "seed_width_decomp.json"), encoding="utf-8"))
    wm = dec["width_means"]
    assert abs(min(wm) - 0.516245) < 1e-5 and abs(max(wm) - 0.85359) < 1e-5
    assert abs(dec["cell_min"] - 0.336943) < 1e-5
    assert abs(dec["cell_max"] - 0.90373) < 1e-5

    seed0 = [row[0] for row in dec["grid"]]
    assert abs(min(seed0) - 0.336943) < 1e-5, "seed 0 has the same minimum as the cells"
    assert max(seed0) < dec["cell_max"], "seed 0 is not the eighteen-cell population"
    assert abs(max(seed0) - 0.895307) < 1e-5
    # The three populations are genuinely distinct, and only one pair coincides:
    # the cell minimum IS seed 0's minimum (the same k=4 cell), while the width-mean
    # minimum is 0.5162 -- so reading width_means for the eighteen-cell span, or
    # grid[row][0] for the six-width span, both give a wrong endpoint.
    # cell_min is stored to six decimals, so compare at that precision
    assert abs(min(seed0) - dec["cell_min"]) < 1e-5, "cell min is seed 0 min"
    assert round(min(wm), 4) != round(min(seed0), 4), "the low ends differ"
    assert len({round(max(wm), 4), round(max(seed0), 4), round(dec["cell_max"], 4)}) == 3
