"""Issue #54's third box: the G7 language must agree across the documents that carry it.

The complaint was specific -- "`FINAL_ACCEPTANCE.md` and the README describe the G7 ladder more
broadly than the manuscript's substituted-geometry, invalid-mesh caveat; the manuscript's 'No CFD
was run' limitation also conflicts with its own instrument audit." The instruction that came with
it was to "test produced documents, not just strings in producer code", so these tests read the
four documents as a reader does and compare them to each other and to the committed artefact.

There are three facts that the committed evidence supports, and every document that speaks about
the ladder at all must carry all three, because dropping any one of them widens the claim:

    S  the ladder's geometry is a SUBSTITUTED one (the shipped STL was never committed)
    M  checkMesh FAILED on every grid, so the magnitudes are an indication, not values
    U  the comparison is UNEVALUABLE / not scored, because the reference is not grid-converged

and one fact no document may assert, because it is false:

    X  that no CFD was run, or that no solver ran on this host

The documents have different jobs -- the abstract is the claim, the limitations item is the
caveat, the README is the orientation and FINAL_ACCEPTANCE is the audit -- so the test checks
coverage of the facts, not identical wording. It reads the .tex rather than the PDF so that a
mismatch points at the sentence that caused it.
"""
import io
import json
import os
import re

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
TEX_PATH = os.path.join(PROG, "manuscript", "main.tex")
README_PATH = os.path.join(PROG, "README.md")
ACC_PATH = os.path.join(PROG, "FINAL_ACCEPTANCE.md")
MATRIX_PATH = os.path.join(PROG, "CLAIMS_EVIDENCE_MATRIX.md")
G7_PATH = os.path.join(PROG, "data", "gate_g7_resolution.json")


def _flat(path):
    """Document text with markdown emphasis and LaTeX line breaks collapsed to spaces."""
    with io.open(path, encoding="utf-8") as f:
        t = f.read()
    return " ".join(t.replace("*", "").replace("~", " ").split())


def _section(tex, start_pat, end_pat):
    m = re.search(start_pat + r"(.*?)" + end_pat, tex, re.S)
    return " ".join(m.group(1).split()) if m else ""


@pytest.fixture(scope="module")
def docs():
    if not os.path.exists(TEX_PATH):
        pytest.skip("the manuscript source is not in this checkout")
    tex = io.open(TEX_PATH, encoding="utf-8").read()
    abstract = _section(tex, r"\\begin\{abstract\}", r"\\end\{abstract\}")
    limits = _section(tex, r"\\section\{Limitations\}", r"\\section\{")
    item = ""
    for chunk in re.split(r"\\item", limits):
        if "aerodynamic claim" in chunk and "CFD" in chunk:
            item = " ".join(chunk.split())
            break
    return {
        "abstract": abstract,
        "limitations_item": item,
        "readme": _flat(README_PATH),
        "acceptance": _flat(ACC_PATH),
        # The claims matrix was the fifth document and the one this test was first written
        # without. It carried "No CFD was run. Not one solver call is in this paper" in its
        # claims-deliberately-NOT-made table for a fortnight, contradicting the Limitations item
        # three files away, because the first version of this fixture stopped at four documents.
        "claims_matrix": _flat(MATRIX_PATH),
    }


def _has_substituted(text):
    return re.search(r"substitut", text, re.I) is not None


def _has_mesh_failure(text):
    # "checkMesh failed on all four grids", "mesh failed checkMesh", "mesh it produced failed"
    return (re.search(r"checkMesh[^.]{0,80}fail", text, re.I) is not None
            or re.search(r"fail[^.]{0,80}checkMesh", text, re.I) is not None
            or re.search(r"mesh[^.]{0,40}failed", text, re.I) is not None)


def _has_unevaluable(text):
    # "has not converged" is the same fact as "unevaluable" and the acceptance file uses both.
    # A mutation probe showed that a guard knowing only three of the five phrasings stayed green
    # after the other three were deleted, because the remaining wording carried the claim.
    return re.search(r"unevaluable|not (grid-)?converged|(has|is) not converged|"
                     r"cannot be scored|cannot be evaluated|REFERENCE_NOT_CONVERGED",
                     text, re.I) is not None


FACTS = {
    "substituted geometry": _has_substituted,
    "failed checkMesh": _has_mesh_failure,
    "unevaluable reference": _has_unevaluable,
}


def test_every_document_that_discusses_the_ladder_carries_all_three_facts(docs):
    """The defect #54 named: README and acceptance were broader than the manuscript's caveat."""
    assert docs["limitations_item"], (
        "the Limitations section no longer has an item that names the aerodynamic claim; if it "
        "was renamed, this test needs its new name rather than being deleted")

    for name in ("abstract", "limitations_item", "readme", "acceptance",
                 "claims_matrix"):
        text = docs[name]
        assert text, "the %s text could not be found, so alignment cannot be checked" % name
        missing = [fact for fact, probe in FACTS.items() if not probe(text)]
        assert not missing, (
            "the %s states the G7 ladder but omits %s. A document that names the ladder without "
            "these caveats widens the claim beyond the committed evidence."
            % (name, " and ".join(missing)))


def test_no_document_claims_that_cfd_was_not_run(docs):
    """The manuscript's own limitation says a reader taking 'no CFD was run' at face value would
    reach the wrong conclusion about where the unevaluability finding came from.

    That sentence is itself the disclosure, so it must be allowed to *quote* the phrase. What may
    not happen is the phrase standing as an assertion, which is what a quote-marked or
    negatively-marked occurrence tells apart -- the first version of this test failed on the
    disclosure that exists precisely to prevent the mistake it was checking for.
    """
    forbidden = [
        r"no CFD was run",
        r"CFD was not (run|performed)",
        r"we (ran|did) not run any CFD",
        r"no (solver|simulation) was run",
        r"did not run any (solver|simulation)",
    ]
    for name in ("abstract", "readme", "acceptance", "limitations_item", "claims_matrix"):
        for pat in forbidden:
            for m in re.finditer(pat, docs[name], re.I):
                before = docs[name][max(0, m.start() - 90):m.start()]
                # a quoted use, or one the sentence is explicitly rejecting, is the disclosure
                quoted = ('"' in before or "``" in before or "\u201c" in before
                          or "face value" in before.lower()
                          or "would conclude" in before.lower()
                          or "reader" in before.lower())
                assert quoted, (
                    "the %s asserts %r. Before it: %r"
                    % (name, m.group(0), before.strip()[-90:]))


def test_no_generated_shape_is_claimed_to_have_been_evaluated(docs):
    """The narrow claim the evidence supports: the ladder is on one fixed geometry."""
    for name in ("readme", "acceptance", "claims_matrix"):
        text = docs[name]
        # a sentence that puts "generated" next to an evaluation verb is what we must not have
        for m in re.finditer(r"[^.]{0,200}generated[^.]{0,200}\.", text):
            s = m.group(0)
            if re.search(r"\b(evaluat|assess|score|simulat)\w*", s, re.I) is None:
                continue
            assert re.search(r"\bno\b|\bnot\b|n't\b", s, re.I), (
                "the %s has a sentence pairing a generated shape with an aerodynamic evaluation "
                "without denying it: %r" % (name, s.strip()[:220]))


def test_the_three_facts_are_the_ones_the_artefact_records():
    """The documents are checked against the committed JSON, not against each other's prose."""
    if not os.path.exists(G7_PATH):
        pytest.skip("data/gate_g7_resolution.json is not in this checkout")
    g7 = json.load(io.open(G7_PATH, encoding="utf-8"))
    an = g7["analysis"]

    # U: the artefact itself says the reference is not converged.
    assert an["converged_by_5pct"] is False
    assert "REFERENCE_NOT_CONVERGED" in an["verdict"]

    # M: every grid failed the mesh check -- so "all four grids" in the prose is not shorthand.
    # The artefact keeps this under mesh_quality, both as a summary flag and per grid.
    mq = g7["mesh_quality"]
    assert mq["mesh_ok_all"] is False
    assert mq["n_mesh_failed"] == len(mq["per_grid"]) > 0
    assert not any(mq["per_grid"].values()), (
        "some grid passed checkMesh in the artefact, so the prose saying it failed on every grid "
        "is now wrong: %r" % (mq["per_grid"],))

    # S: the artefact records the substitution -- though not in that word. It says the STL the
    # shipped summary names was never committed and that the study therefore tests resolution
    # behaviour rather than the shipped column. The prose calls that "substituted", so the test
    # checks the substance the prose is standing on, not the vocabulary.
    note = " ".join(str(g7.get("note_on_geometry", "")).split()).lower()
    assert note, "the artefact no longer records why its geometry differs from the shipped one"
    assert "never committed" in note or "not committed" in note, (
        "the artefact no longer says the shipped STL is absent, which is what makes the ladder's "
        "geometry a substitute: %r" % note[:300])
    assert "not the exact numbers" in note or "resolution behaviour" in note, (
        "the artefact no longer distinguishes what the ladder does test from the shipped column")
    assert "substitut" in note or "never committed" in note


def test_the_numbers_the_documents_quote_match_the_ladder():
    """A caveat that travels with a wrong number is still a wrong number."""
    if not os.path.exists(G7_PATH):
        pytest.skip("data/gate_g7_resolution.json is not in this checkout")
    g7 = json.load(io.open(G7_PATH, encoding="utf-8"))
    an = g7["analysis"]
    last_pct = abs(an["last_relative_change"]) * 100.0

    readme = docs_readme = _flat(README_PATH)
    ladder = g7.get("cd") or g7.get("analysis", {}).get("cd")
    if isinstance(ladder, list) and ladder:
        quoted = re.findall(r"0\.\d{4}", readme)
        for v in ladder:
            assert any(abs(float(q) - v) < 5e-4 for q in quoted), (
                "the README no longer quotes the ladder value %.4f that the artefact records; "
                "if the ladder changed, regenerate the README rather than editing this test" % v)

    # The "four times the tolerance" / "4.2 times" phrasing: the measured ratio is
    # last_pct / 5, and both documents round it their own way, so only the magnitude is pinned.
    ratio = last_pct / 5.0
    for name, text in (("readme", readme), ("acceptance", docs_readme and _flat(ACC_PATH))):
        if not text:
            continue
        m = re.search(r"(\d+(?:\.\d+)?)\s*(?:times|x)\s*(?:the\s*)?tolerance", text, re.I)
        if m:
            assert abs(float(m.group(1)) - ratio) < 0.6, (
                "the %s says the last step is %s times the tolerance, but the artefact gives "
                "%.2f (%0.1f%% / 5%%)" % (name, m.group(1), ratio, last_pct))