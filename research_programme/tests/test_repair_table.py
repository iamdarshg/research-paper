"""tab:repair must be a rendering of its artefact, and its two identities must hold.

Four defects motivated this file. Each test pins one of them so that a future edit cannot
reintroduce it silently:

1. The generator claims a single aggregation in its caption while the table uses three
   (mean over widths, minimum over widths, maximum over widths). Test 1 recomputes every cell
   under the aggregation that its caption now asserts.
2. `after` and `1 - empty` were printed as two columns of one measurement. Test 2 proves the
   identity at the sample level, from the recorded populations, so the claim is checked rather
   than taken from the operator's docstring.
3. `identity IoU` and `vol retention` are the same per-sample quantity for a deletion-only
   operator, and were presented as corroborating columns. Test 3 pins that equality per sample.
4. Nothing in the table was pinned at all: of 22 distinct decimal tokens, 2 occurred anywhere in
   gd/verify_numbers.py and neither was a pin for this table. Test 4 recomputes every rendered
   cell from data/repair_all.json, so drift becomes a test failure rather than a build pass.
"""
import json
import os
import re
import sys

import numpy as np
import pytest
from scipy import ndimage

PROG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROG not in sys.path:
    sys.path.insert(0, PROG)

DATA = os.path.join(PROG, "data")
TAB = os.path.join(PROG, "tables", "tab_repair.tex")
POPS = os.path.join(DATA, "populations_s0.npz")

CONN26 = np.ones((3, 3, 3), dtype=bool)


def _load(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as fh:
        return json.load(fh)


def _largest_component(b):
    """The operator exactly as gd/repair_all.py defines it, so the tests cannot pass against a
    different operator than the one the table describes."""
    if b.sum() == 0:
        return b.astype(np.uint8)
    lab, n = ndimage.label(b > 0, structure=CONN26)
    if n <= 1:
        return b.astype(np.uint8)
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return (lab == sizes.argmax()).astype(np.uint8)


def _ncomp(b):
    if b.sum() == 0:
        return 0
    _, n = ndimage.label(b > 0, structure=CONN26)
    return int(n)


def _rows():
    return _load("repair_all.json")["rows"]


def _arm(rows, key):
    rr = [r for r in rows if r["arm"].endswith("_" + key)]
    assert rr, "no rows for arm %r" % key
    return rr


def _rendered_cells():
    """Parse the generated table into {arm label: [cells]} as floats where numeric."""
    text = open(TAB, encoding="utf-8").read()
    body = text.split(r"\midrule")[1]
    body = body.split(r"\bottomrule")[0]
    out = {}
    for line in body.splitlines():
        line = line.strip()
        if not line or line.startswith("%") or "&" not in line:
            continue
        cells = [c.strip() for c in line.rstrip("\\").split("&")]
        out[cells[0]] = cells[1:]
    return out


# ---------------------------------------------------------------- test 1
def test_every_cell_reproduces_under_the_aggregation_the_caption_asserts():
    """Mean over widths for the plain columns; min over widths for `worst`; max for `lose`."""
    rows = _rows()
    rendered = _rendered_cells()
    pairs = [("constant", "mean"), ("Gaussian", "gauss"), ("raw", "raw"), ("white", "white")]

    for label, key in pairs:
        rr = _arm(rows, key)
        cells = rendered[label]
        # column order in the generated table
        before, after, empty, volpair, ioupair, lose = cells

        def cellsplit(s):
            a, b = s.split("/")
            return float(a.strip()), float(b.strip())

        vol_med, vol_worst = cellsplit(volpair)
        iou_med, iou_worst = cellsplit(ioupair)

        assert float(before) == pytest.approx(
            np.mean([r["before"]["frac_single"] for r in rr]), abs=5e-4), label
        assert float(after) == pytest.approx(
            np.mean([r["after"]["frac_single"] for r in rr]), abs=5e-4), label
        assert float(empty) == pytest.approx(
            np.mean([r["before"]["empty_frac"] for r in rr]), abs=5e-4), label
        # MEAN over widths, not median: the caption says so and the old table used the mean
        assert vol_med == pytest.approx(
            np.mean([r["vol_retained_median"] for r in rr]), abs=5e-4), label
        # MINIMUM over widths
        assert vol_worst == pytest.approx(
            min(r["vol_retained_min"] for r in rr), abs=5e-4), label
        assert iou_med == pytest.approx(
            np.mean([r["iou_identity_mean"] for r in rr]), abs=5e-4), label
        assert iou_worst == pytest.approx(
            min(r["iou_identity_min"] for r in rr), abs=5e-4), label
        # MAXIMUM over widths: the old table printed 0.10/0.61/0.23 here, which are neither
        # the mean nor the max at the printed precision for two of the four arms
        assert float(lose) == pytest.approx(
            max(r["frac_lose_gt20pct_volume"] for r in rr), abs=5e-4), label


# ---------------------------------------------------------------- test 2
@pytest.mark.skipif(not os.path.exists(POPS), reason="recorded populations absent (gitignored)")
def test_after_equals_one_minus_empty_at_the_sample_level():
    """The identity must hold per sample, computed from the volumes, not read from the JSON."""
    d = np.load(POPS, allow_pickle=True)
    checked = 0
    for key in d.files:
        vox = np.asarray(d[key], dtype=np.uint8)
        if vox.ndim == 5:
            vox = vox[:, 0]
        for v in vox:
            p = _largest_component(v)
            single_after = (_ncomp(p) == 1)
            nonempty = (v.sum() > 0)
            assert single_after == bool(nonempty), key
            checked += 1
    assert checked == 3072, "expected 24 populations x 128 samples, saw %d" % checked


# ---------------------------------------------------------------- test 3
@pytest.mark.skipif(not os.path.exists(POPS), reason="recorded populations absent (gitignored)")
def test_identity_iou_equals_volume_retention_for_a_deletion_only_operator():
    """IoU == |proj|/|input| exactly. If this ever fails, the operator stopped being deletion-only
    and the two columns became independent measurements that may then be reported as two."""
    d = np.load(POPS, allow_pickle=True)
    worst = 0.0
    n = 0
    for key in d.files:
        vox = np.asarray(d[key], dtype=np.uint8)
        if vox.ndim == 5:
            vox = vox[:, 0]
        for v in vox:
            p = _largest_component(v)
            vb = float(v.sum())
            if vb == 0:
                continue
            # proj must be a subset of its input for the identity to follow
            assert not np.any(p.astype(bool) & ~v.astype(bool)), key
            inter = float(np.logical_and(v > 0, p > 0).sum())
            union = float(np.logical_or(v > 0, p > 0).sum())
            iou = 1.0 if union == 0 else inter / union
            worst = max(worst, abs(iou - float(p.sum()) / vb))
            n += 1
    assert n > 0
    assert worst == 0.0, "IoU - volratio reached %r; the operator now adds voxels" % worst


# ---------------------------------------------------------------- test 4
def test_the_manuscript_no_longer_prints_the_table_by_hand():
    """A hand-typed copy of a generated table is the defect; the .tex must be input, not inline."""
    text = open(os.path.join(PROG, "manuscript", "main.tex"), encoding="utf-8").read()
    i = text.find(r"\label{tab:repair}")
    assert i > 0, "tab:repair is gone from the manuscript"
    # The table environment, not a fixed-width window: the caption is long enough that a
    # 2500-char window ends inside the prose that follows the previous table.
    start = text.rfind(r"\begin{table}", 0, i)
    end = text.find(r"\end{table}", i)
    assert start >= 0 and end > start, "tab:repair is not inside a table environment"
    block = text[start:end]
    assert r"\input{tables/tab_repair.tex}" in block, (
        "tab:repair must be an \\input of the generated file, not an inline tabular")
    # and the two-column redundancy must not come back
    assert r"$1-\text{empty}$" not in block, (
        "the 1-empty column is identically `after` and must not be printed twice")


def test_the_generator_is_part_of_the_build():
    """A generator the build does not run is a file, not a safeguard."""
    src = open(os.path.join(PROG, "gd", "build_paper.py"), encoding="utf-8").read()
    assert "tab_repair.py" in src, "gd/tab_repair.py is not invoked by gd/build_paper.py"