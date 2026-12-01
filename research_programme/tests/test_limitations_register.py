"""The limitations register is generated; these tests read the DOCUMENT.

Every generated document in this project has at some point printed a stale number,
a literal None, or a claim the manuscript had already retracted. The register is
the document that tells a reader what may NOT be concluded, so a defect in it is
worse than a defect in the results section: it misdirects the sceptical reader.
"""
import io
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)


def _doc():
    return io.open(os.path.join(PROG, "LIMITATIONS.md"), encoding="utf-8").read()


def _json(name):
    return json.load(io.open(os.path.join(PROG, "data", name), encoding="utf-8"))


def test_no_limitation_prints_a_python_none():
    """s1c.get('offdiag_share') returned None for a key that does not exist.

    The artefact actually stores offdiagonal_share_of_total_curvature. A generator
    reading the wrong key emitted the literal string "= None" into a published
    document, which reads as "unmeasured" rather than "unread".
    """
    doc = _doc()
    assert "None" not in doc, "the register contains a Python None: %r" % (
        [ln for ln in doc.splitlines() if "None" in ln][:3])


def test_the_hessian_limitation_quotes_the_measured_offdiagonal_share():
    h = _json("objective_geometry.json")["S1c_hessian_in_parameter_space"]
    share = h["offdiagonal_share_of_total_curvature"]
    assert abs(share - 0.9671689962787009) < 1e-12
    doc = _doc()
    assert "%.4f" % share in doc, "the measured off-diagonal share is not quoted"
    assert h["is_diagonal"] is False
    assert "False" in doc


def test_the_multiplicity_limitation_does_not_reassert_the_retracted_result():
    """R13: strict-exceedance p-values are anti-conservative.

    The manuscript says none of the five survives Bonferroni 0.01. The register
    said "the raw and white correlations do", which is exactly the retracted
    claim, in the document that records R13 as fixed.
    """
    perm = _json("exact_perm.json")
    by = {r["series"]: r for r in perm["rows"]}
    for name in ("raw", "white"):
        assert by[name]["p_inclusive"] > 0.01, name
    assert perm["floor_inclusive"] > 0
    doc = _doc()
    i = doc.index("### 12.")
    j = doc.index("## Process", i)
    sec = doc[i:j]
    assert "there is no" in sec or "none of them survives" in sec, sec[:400]
    assert "raw and white correlations do" not in sec, "the retracted claim is back"
    assert "%.4f" % by["raw"]["p_inclusive"] in sec


def test_the_gate_limitation_counts_match_the_artefact():
    g = _json("topo_gate.json")
    s = g["summary"]
    doc = _doc()
    i = doc.index("### 7.")
    j = doc.index("### 8.", i)
    sec = doc[i:j]
    assert "%d emitters" % len(g["emitters"]) in sec
    assert "%d attackers are rejected" % s["attackers_rejected_by_all_three"] in sec
    assert "%d survives" % len(s["attackers_surviving_all_three"]) in sec
    assert "%d honest arms" % s["structure_floor_rejects_honest"] in sec
