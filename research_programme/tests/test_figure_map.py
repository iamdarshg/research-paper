"""The figure map's reasons must be checked, and the checking must be able to fail.

gd/figure_coverage.py records why each orphan figure is not in the manuscript. Those reasons
are claims about the paper, so gd/check_figure_map.py tests them against the compiled PDF.

The history of this check is three near-misses, all of the same kind -- a green result that
proved nothing:

  1. It asked whether the string "6.6" appeared anywhere in the flattened PDF. It does, inside
     the number 0.960693, so the check would have passed with Section 6.6 deleted.
  2. It accepted a table NUMBER written into a reason. When a table was inserted earlier in
     the paper, "superseded by Table 5" silently came to mean repair-by-arm instead of the
     capacity grid, and the check still passed because some table numbered 5 existed.
  3. It judged a section citation by its TITLE, so a true claim ("the cluster statistics are
     in Section 6.2") failed against 6.2's title "The failure is representational, not
     prior-induced", which does not contain the word.

These tests pin the corrections, and every one of them asserts a FAILURE as well as a pass.
"""
from __future__ import annotations

import io
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
GD = os.path.join(PROG, "gd")
if PROG not in sys.path:
    sys.path.insert(0, PROG)
if GD not in sys.path:
    sys.path.insert(0, GD)

pymupdf = pytest.importorskip("pymupdf")

import check_figure_map as C  # noqa: E402
import figure_coverage as FC  # noqa: E402

MS = os.path.join(PROG, "manuscript")
TEX = os.path.join(MS, "main.tex")
PDF = os.path.join(MS, "main.pdf")
BS = chr(92)


pytestmark = pytest.mark.skipif(
    not (os.path.exists(TEX) and os.path.exists(PDF)),
    reason="the manuscript must be built; run `python gd/build_paper.py`",
)


def _run(why_patch=None, tex_patch=None, tmp_path=None):
    """Run the check against a copy, with an optional patch. Returns (code, stdout)."""
    orig = dict(FC.WHY)
    tex = io.open(TEX, encoding="utf-8").read()
    copy = TEX
    if tex_patch is not None:
        old, new = tex_patch
        assert tex.count(old) == 1, ("probe anchor appears %d times" % tex.count(old))
        copy = os.path.join(str(tmp_path), "main.tex")
        io.open(copy, "w", encoding="utf-8").write(tex.replace(old, new, 1))
    buf = io.StringIO()
    old_stdout = sys.stdout
    try:
        if why_patch:
            FC.WHY.update(why_patch)
        sys.stdout = buf
        code = C.main(tex_path=copy, pdf_path=PDF)
    finally:
        sys.stdout = old_stdout
        FC.WHY.clear()
        FC.WHY.update(orig)
    return code, buf.getvalue()


def test_the_shipped_figure_map_passes():
    code, out = _run()
    assert code == 0, out[-3000:]
    assert "every reason in the figure map is borne out" in out


def test_an_undefined_label_is_caught(tmp_path):
    code, out = _run(why_patch={"fig_capacity": "superseded by tab:not_a_real_label"},
                     tmp_path=tmp_path)
    assert code != 0
    assert "does not define" in out


def test_a_figure_label_is_not_accepted_as_a_table(tmp_path):
    """A 'superseded by' reason must point at a table. Citing a figure is a different claim."""
    code, out = _run(why_patch={"fig_capacity": "superseded by fig:mechanism"},
                     tmp_path=tmp_path)
    assert code != 0
    assert "table label" in out


def test_a_section_number_that_does_not_exist_is_caught(tmp_path):
    code, out = _run(why_patch={"fig_capacity": "superseded by Section 42.7"},
                     tmp_path=tmp_path)
    assert code != 0
    assert "which exists" in out


def test_a_real_section_cited_for_an_absent_subject_is_caught(tmp_path):
    code, out = _run(why_patch={
        "fig_capacity": "superseded by the capacity grid in Section 2 about xylography"},
        tmp_path=tmp_path)
    assert code != 0
    assert "is in that section" in out


def test_a_near_universal_word_cannot_evidence_a_subject():
    """The test that makes the previous one meaningful.

    An earlier version passed a reason sending the capacity grid to Section 2 "about
    xylography", because "section" and "about" are 5+ letters and appear in every section.
    Words present in most sections must not count as subject evidence.
    """
    bodies = [
        "the section about lattice geometry and the about clause",
        "the section about spectral decay and the about clause",
        "the section about topology repair and the about clause",
        "xylography appears only here and nowhere else at all",
    ]
    informative = C._informative_words(bodies)
    assert "about" not in informative, "a word in every section was treated as informative"
    assert "section" not in informative
    assert "xylography" in informative, "a word unique to one section must count"


def test_a_caption_that_stops_describing_its_printed_float_is_caught(tmp_path):
    """Patch tab:matched's caption, which fig_oracle_gap's reason cites.

    Three earlier versions of this probe tested nothing and reported MISSED: one patched a
    caption belonging to an IN-USE figure (never examined), one only reworded its caption
    (still 0.593 similar to the printed one, correctly still resolving), and one patched an
    \\input-ed table whose caption is not in main.tex at all.
    """
    old = (BS + "caption{Matched-occupancy control. The threshold is chosen per arm so that "
           "occupancy\n  equals the corpus value $0.0300$; connectivity is then read off at "
           "that threshold. This\n  removes the confound that a lower threshold simply fills "
           "the box. Corpus $=1.000$.}")
    new = (BS + "caption{Xylographic registration of the hull's binder humidity against a "
           "slurry\n  viscosity proxy, per kiln. Nothing here concerns occupancy, thresholds "
           "or\n  connectivity; the measurements are of drying lumber.}")
    code, out = _run(tex_patch=(old, new), tmp_path=tmp_path)
    assert code != 0, out[-2000:]
    assert ("resolves" in out) or ("printed as" in out)


def test_every_table_and_figure_the_source_defines_is_printed_exactly_once():
    """A float defined but not printed is a claim with no artefact behind it."""
    code, out = _run()
    assert code == 0, out[-2000:]
    assert "every table in the source is printed once" in out
    assert "every figure in the source is printed once" in out


def test_the_section_numbering_agrees_between_source_and_pdf():
    """The check must not test a citation against a number that means something else in the
    artifact a reader actually opens."""
    code, out = _run()
    assert code == 0, out[-2000:]
    assert "in both source and PDF" in out


def test_the_probe_does_not_modify_the_manuscript():
    """gd/probe_figure_map.py must never write to main.tex.

    An earlier version patched and restored the real file, which is unsafe while a second
    writer edits the same tree: a build reading it mid-probe would compile the injected
    defect.
    """
    src = io.open(os.path.join(GD, "probe_figure_map.py"), encoding="utf-8").read()
    assert "tempfile" in src, "the probe must work on a copy"
    # No write to the manuscript path anywhere in the probe.
    assert 'io.open(TEX, "w"' not in src
    assert 'open(TEX, "w"' not in src
