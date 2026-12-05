"""P21 pinned two of the three four-width epoch means and stayed green on the third.

The Table 4 caption states the reconstruction mean three times over, as one ladder:
averaged over the four decoder widths it is 0.753 at 25 epochs, 0.689 at 75 and 0.677 at
150, with the twelve-cell mean 0.706 in parentheses. ``p21()`` recomputed ``pe[25]`` and
``pe[150]`` but never read ``pe[75]``, so the middle rung of the ladder was unpinned.

It was also unfalsifiable in practice. ``0.753`` and ``0.677`` each occur in a second,
independent sentence ("the mean over the four widths falls from 0.753 to 0.677") and in a
row of the Table 5 ledger, so the two "is it still quoted?" token checks could be satisfied
by text that has nothing to do with the caption. Measured on the shipped manuscript: setting
the caption to 0.700 at 75 epochs, or deleting that rung, or deleting the whole four-width
clause, all left ``p21()`` returning ``(True, 'ok')``.

These tests pin the ladder as a unit. They take ``flat`` as an argument through
``semantic_predicates`` and mutate the text in memory, so no tracked file is rewritten.
"""
from __future__ import annotations

import re

import pytest

from gd import verify_numbers as V

LADDER = "0.753 at 25 epochs, 0.689 at 75 and 0.677 at 150"


def _flat():
    """The comment-stripped, whitespace-collapsed manuscript text `main()` builds."""
    raw = V.read_tex_tree()
    body = "\n".join("" if ln.lstrip().startswith("%") else V.strip_comment(ln)
                     for ln in raw.splitlines())
    return re.sub(r"\s+", " ", body.replace("$", ""))


def _p21(flat):
    for name, ok, msg in V.semantic_predicates(flat):
        if name == "P21":
            return ok, msg
    raise AssertionError("P21 is missing from semantic_predicates(); this test guards nothing")


def test_the_shipped_ladder_passes():
    """Control: the paper's own caption must satisfy its pin, or the pin is a false alarm."""
    ok, msg = _p21(_flat())
    assert ok, msg


def test_three_epoch_means_are_recomputed_not_two():
    """The artefact really carries three budgets, and 0.689 is the middle one."""
    cells = V.load("capacity_all3.json")["cells"]
    by = {}
    for r in cells:
        by.setdefault(r["epochs"], []).append(r["recon_single_mean"])
    assert sorted(by) == [25, 75, 150], sorted(by)
    assert len(by[75]) == 4
    assert "%.3f" % (sum(by[75]) / len(by[75])) == "0.689"


def test_the_middle_rung_cannot_be_changed():
    """The shipped defect: 0.689 at 75 epochs was not read by any check."""
    flat = _flat()
    mutated = flat.replace("0.689 at 75", "0.700 at 75", 1)
    assert mutated != flat, "the 0.689 rung is no longer written as tested; move the test"
    ok, msg = _p21(mutated)
    assert not ok, "changing the 75-epoch mean to 0.700 left P21 green"


def test_the_middle_rung_cannot_be_deleted():
    flat = _flat()
    mutated = flat.replace(", 0.689 at 75", "", 1)
    assert mutated != flat
    ok, msg = _p21(mutated)
    assert not ok, "deleting the 75-epoch rung left P21 green"


def test_the_whole_four_width_clause_cannot_be_deleted():
    """The fallback another occurrence of 0.753/0.677 made possible."""
    flat = _flat()
    mutated = flat.replace(LADDER, "0.753 at 25 epochs and 0.677 at 150", 1)
    assert mutated != flat
    ok, msg = _p21(mutated)
    assert not ok, "dropping the four-width clause left P21 green"
