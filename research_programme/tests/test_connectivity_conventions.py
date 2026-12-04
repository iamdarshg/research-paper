"""The connectivity convention changes `frac_single`, so every document that quotes the corpus
reference must say which one it used and how much it matters.

A reviewer read the corpus reference as a bare 1.000 and asked whether the value depends on the
structuring element. It does: 26-connectivity gives 1.000000 and 6-connectivity gives 0.999568 at
32 cubed, and the difference is exactly one volume out of 2313 -- index 1504, a 263-voxel airframe
whose only link to its single detached voxel is a corner contact.

The manuscript said so. The claims matrix did not, and the matrix is the artefact a reader checks a
number against, so the disclosure was true in one document and missing from the one that indexes
the evidence. These tests read the artefact and both documents, and compare them, so the omission
cannot come back.
"""
import io
import json
import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
ART = os.path.join(PROG, "data", "connectivity_conventions.json")
TEX = os.path.join(PROG, "manuscript", "main.tex")
MATRIX = os.path.join(PROG, "CLAIMS_EVIDENCE_MATRIX.md")


def _art():
    with io.open(ART, encoding="utf-8") as fh:
        return json.load(fh)


def _read(path):
    with io.open(path, encoding="utf-8") as fh:
        return fh.read()


def test_the_artefact_still_holds_the_two_conventions_and_their_difference():
    d = _art()
    assert d["res"] == 32
    assert d["n_total"] == 2313
    c26 = d["all"]["conn26"]["frac_single_component"]
    c6 = d["all"]["conn6"]["frac_single_component"]
    assert abs(c26 - 1.0) < 1e-12, "26-connectivity is no longer a clean 1.0: %r" % (c26,)
    assert abs(c6 - 0.9995676610462603) < 1e-12, "the 6-connectivity fraction moved: %r" % (c6,)
    # The whole sensitivity must rest on a countable number of shapes, not a distributed drift.
    assert d["claims"]["n_shapes_that_differ"] == 1
    assert d["claims"]["difference_is_an_integer_count"] is True
    assert round(c6, 6) == 0.999568


def test_the_one_differing_shape_is_the_one_the_documents_name():
    d = _art()
    shapes = d["single_under_26_but_split_under_6"]
    assert len(shapes) == 1, "more than one shape differs; the documents describe exactly one"
    s = shapes[0]
    assert s["index"] == 1504
    assert s["n_voxels"] == 263
    assert s["ncomp_conn26"] == 1
    assert s["ncomp_conn6"] == 2
    assert s["component_sizes_conn6"] == [1, 262]
    assert s["in_val"] is True and s["in_train"] is False


def test_the_manuscript_states_both_values_and_the_mechanism():
    tex = _read(TEX)
    flat = " ".join(tex.split())
    assert "1.000000" in flat, "the manuscript no longer prints the 26-connectivity value"
    assert "0.999568" in flat, "the manuscript no longer prints the 6-connectivity value"
    assert "index 1504" in flat or "index $1504$" in flat, (
        "the manuscript no longer names the single differing shape")
    assert "corner" in flat


def test_the_claims_matrix_states_both_values_and_the_mechanism():
    """The gap this file exists for: the matrix is where a reader checks a number."""
    body = _read(MATRIX)
    assert "1.000000" in body, "the claims matrix does not carry the 26-connectivity value"
    assert "0.999568" in body, "the claims matrix does not carry the 6-connectivity value"
    assert "1504" in body, "the claims matrix does not name the one differing shape"
    assert "26-connectivity" in body and "6-connectivity" in body
    assert "one** shape of 2,313" in body, (
        "the matrix must report the difference as one shape, not as a proportion")


def test_the_matrix_entry_is_inside_the_corpus_claim():
    """A disclosure filed under an unrelated claim is not a disclosure."""
    body = _read(MATRIX)
    start = body.index("## C12 ")
    end = body.index("## C13 ")
    assert start < body.index("0.999568") < end, (
        "the connectivity-convention paragraph is no longer inside the C12 corpus claim")


def test_the_matrix_does_not_use_latex_math_because_it_is_plain_markdown():
    body = _read(MATRIX)
    for token in ("$1.000000$", "$0.999568$"):
        assert token not in body, "%r renders literally in Markdown" % (token,)
