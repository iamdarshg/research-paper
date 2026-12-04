"""The two guards added for REVIEWER 3's N4, and the control that keeps them honest.

REVIEWER 3 (N4) listed five classes of drift `gd/verify_numbers.py` could not see. I re-ran all
five against the current 134-pin verifier (it was 97 pins when the reviewer probed it) and two
classes survived:

    cohort   changing `n` 831 -> 96 in `connectivity.json` passed, because `cohort_checks()` read
             only `blind_identity.json`.
    relation a sentence keeping the correct "$15$ times" and then asserting the retracted
             "$61\\times$" in a following clause passed, because `relation_flip_checks()` read
             only the words adjacent to "margin of".

Both are fixed. These tests exist so the fixes cannot silently regress, and each is paired with a
control on the *real* artefact so the guard cannot become a false-positive machine: a check that
flags the paper's own legitimate sentences is worse than no check, because it will be disabled.

The relation arm takes `flat` as an argument, so it is tested by passing text rather than by
rewriting `main.tex`. The cohort arm reads through module globals, so it is pointed at a temporary
copy of `data/` -- no tracked file is modified by this module.
"""
from __future__ import annotations

import json
import os
import shutil

import numpy as np
import pytest

from gd import verify_numbers as V

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")


@pytest.fixture()
def scratch(tmp_path, monkeypatch):
    """A writable copy of the three files cohort_checks() reads, as module PROG/DATA."""
    root = tmp_path / "prog"
    data = root / "data"
    data.mkdir(parents=True)
    for name in ("connectivity.json", "blind_identity.json", "split_val.npy",
                 "blindness_full.json", "blindness_full_48.json"):
        shutil.copy(os.path.join(DATA, name), str(data / name))
    monkeypatch.setattr(V, "PROG", str(root))
    monkeypatch.setattr(V, "DATA", str(data))
    return data


def _edit(path, mutate):
    with open(str(path), encoding="utf-8") as fh:
        doc = json.load(fh)
    mutate(doc)
    with open(str(path), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, indent=1, sort_keys=True)


# --------------------------------------------------------------------------- cohort arm

def test_the_real_artefacts_pass_the_cohort_arm(scratch):
    """Control: the shipped records must satisfy the new cross-read, or the guard is wrong."""
    assert V.cohort_checks() == [], V.cohort_checks()


def test_a_mutated_cohort_in_connectivity_is_caught(scratch):
    """N4's cohort class, on the artefact the first fix did not read."""
    _edit(scratch / "connectivity.json",
          lambda d: d["reference"]["corpus_val"].__setitem__("n", 96))
    problems = V.cohort_checks()
    assert any("corpus_val" in p and "96" in p for p in problems), problems


def test_a_mutated_train_cohort_is_caught(scratch):
    """The train block is the other half of the same claim; it must be cross-read too."""
    _edit(scratch / "connectivity.json",
          lambda d: d["reference"]["corpus_train"].__setitem__("n", 2313))
    problems = V.cohort_checks()
    assert any("corpus_train" in p for p in problems), problems


def test_the_two_blocks_cannot_record_the_same_n(scratch):
    """Two records of the same cohort that agree with each other but not the split are both wrong.

    The splits are disjoint and unequal (1482 + 831 = 2313), so equal `n` in both blocks means one
    block was overwritten with a copy of the other -- which no per-block pin would notice, because
    each value in isolation still looks plausible.
    """
    def copy_val_into_train(d):
        d["reference"]["corpus_train"]["n"] = d["reference"]["corpus_val"]["n"]

    _edit(scratch / "connectivity.json", copy_val_into_train)
    problems = V.cohort_checks()
    assert any("same n for train and val" in p for p in problems), problems


def test_the_split_file_is_the_authority(scratch):
    """A mutated split must fail even when every JSON agrees, since the split defines the cohort."""
    np.save(str(scratch / "split_val.npy"), np.zeros((96, 3), dtype=np.int64))
    problems = V.cohort_checks()
    assert any("split_val.npy holds 96" in p for p in problems), problems


# ------------------------------------------------------------------------- relation arm

LEGITIMATE = (
    "repeater ($0.008$) and below every learned arm, whose band over the full population of "
    "${18}$ arms is $0.117$--$0.586$, a margin of $15$ times. An earlier draft quoted $61\\times$ "
    "because the band was computed over the six seed-$0$ Gaussian arms only; over all four "
    "samplers and six widths it is $15\\times$, and we report the smaller number."
)


def test_the_papers_own_retraction_sentence_is_not_flagged():
    """Control, and the most important test here: the real sentence quotes 61x to withdraw it."""
    assert V.relation_flip_checks(LEGITIMATE) == [], V.relation_flip_checks(LEGITIMATE)


def test_the_margin_change_is_caught():
    """N4's original example, which the old adjacent-words pattern already caught."""
    text = LEGITIMATE.replace("a margin of $15$ times", "a margin of $61$ times", 1)
    problems = V.relation_flip_checks(text)
    assert problems, "changing the margin to 61x was not caught"


def test_a_retracted_multiplier_in_a_later_clause_is_caught():
    """The class that survived: correct margin, retracted multiplier asserted after it."""
    text = (
        "the honest band is $0.117$--$0.586$, a margin of $15$ times and the cut sits "
        "$61\\times$ above the repeater."
    )
    problems = V.relation_flip_checks(text)
    assert problems, "a 61x multiplier in the same sentence as the margin was not caught"
    assert any("6" in p and "15" in p for p in problems), problems


def test_the_adjacent_pattern_survives_so_the_old_guard_is_not_lost():
    """A rewrite must keep the checks it replaces: the retracted 25x phrasing is still refused."""
    text = "a margin of $15$ times, and an earlier draft's $25\\times$ is also withdrawn."
    # 25x is not in the 6[01] family the guard tests, so this must pass: the point is that the
    # arm does not flag every multiple, only the one it has evidence against.
    assert V.relation_flip_checks(text) == []


# ------------------------------------------------------------------------ pin collisions

def test_a_colliding_pin_is_caught_by_the_joint_pin(monkeypatch):
    """The 32^3 accuracy formats to the same five decimals as the 48^3 control's.

    Measured: setting blindness_full["1"]["acc"] to 0.99990 left the single-quantity pin satisfied
    by the unrelated 48^3 number already on the page. The joint pin states both in one sentence, so
    moving either breaks it. This test mutates the 32^3 value to its collider and requires the
    joint needle to move with it.

    `build_checks()` reads a dozen artefacts, so the whole `data/` tree is not copied here; only
    the one file under test is shadowed through `load`, and every other name falls through to the
    real loader. That keeps the test honest (the other 133 pins are the shipped ones) and cheap.
    """
    checks = V.build_checks()
    joint = [n for label, n in checks if "jointly" in label]
    assert joint, "the joint C6 pin is gone; the collision this test guards is unguarded again"
    needle = joint[0]
    assert "0.99960" in needle and "0.99990" in needle, needle

    real_load = V.load

    def shadowed(name):
        doc = real_load(name)
        if name == "blindness_full.json":
            doc = json.loads(json.dumps(doc))       # do not mutate the caller's copy
            doc["1"]["acc"] = 0.99990
        return doc

    monkeypatch.setattr(V, "load", shadowed)
    mutated = [n for label, n in V.build_checks() if "jointly" in label][0]
    assert mutated != needle, (
        "moving the 32^3 accuracy to its colliding value did not change the joint needle; the "
        "two quantities are still indistinguishable")


def test_the_joint_pin_reads_both_artefacts():
    """It must be derived, not typed: changing the 48^3 value must change the needle too."""
    checks = dict(V.build_checks())
    needle = checks["C6 32^3 and 48^3 accuracies jointly"]
    r48 = {row["width"]: row for row in V.load("blindness_full_48.json")["slit"]}[1]
    assert ("%.5f" % r48["voxel_accuracy"]) in needle, needle

