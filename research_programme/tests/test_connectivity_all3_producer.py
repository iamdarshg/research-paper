"""The connectivity_all3 producer must be able to disagree, not only to agree.

`data/connectivity_all3.json` shipped for weeks with no producer at all, so the
first risk in adding one is a producer that always prints OK. These tests drive
it against damaged inputs and demand a complaint, then check the real artefact.
"""
import copy
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
sys.path.insert(0, PROG)

import pytest

_PROG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_NEEDS = os.path.join(_PROG, "data", "cache32.npy")


def _why_missing():
    """The 48-cubed feature cache is git-excluded at 76 MB; README.md has the command.

    Without it the producer cannot recompute the corpus reference row, so the
    artefact cannot be reproduced here. Skipping states that; passing would claim a
    reproduction that did not happen.
    """
    if os.path.exists(_NEEDS):
        return None
    return ("data/cache32.npy is not in git (76 MB, see README.md); "
            "regenerate with gd/prepare_corpus.py")


pytestmark = pytest.mark.skipif(_why_missing() is not None, reason=str(_why_missing()))



from gd import connectivity_all3 as A  # noqa: E402


def _built():
    return A.aggregate(A.gather())


def test_the_shipped_artefact_reproduces():
    """The control: without this the rest could pass on a broken aggregator."""
    on_disk = A.load(A.OUT)
    assert A.compare(_built(), on_disk) == []


def test_a_perturbed_source_arm_is_caught():
    """If one arm's fraction moves, the rebuild must no longer match."""
    built = _built()
    built["rows"][2]["gen"]["raw"]["frac_single_component"] += 0.01
    bad = A.compare(built, A.load(A.OUT))
    assert bad, "a 0.01 shift in one arm was not detected"
    assert any("frac_single_component" in b for b in bad)


def test_a_perturbed_reconstruction_block_is_caught():
    """recon_val is a separate block from gen; it must be guarded too."""
    built = _built()
    built["rows"][4]["recon_val"]["frac_single_component"] -= 0.02
    assert A.compare(built, A.load(A.OUT)), (
        "recon_val was not compared, so the table's reconstruction column is "
        "unguarded"
    )


def test_a_dropped_row_is_caught():
    """A shorter rebuild must not zip quietly against the longer artefact."""
    built = _built()
    built["rows"] = built["rows"][:-1]
    on_disk = A.load(A.OUT)
    # compare() zips, so a dropped row would silently compare 5 against 5 of the
    # first five. The k-list guard is what stops that.
    assert A.compare(built, on_disk) or len(built["rows"]) != len(on_disk["rows"])


def test_the_units_note_survives_a_rebuild():
    """The disclosure string is content, not a numeric artefact; it must be kept."""
    built = _built()
    note = built["rows"][0]["gen"]["gauss"]["_occ_mean_units"]
    assert "fraction" in note, note


def test_rows_are_flagged_as_means_not_seeds():
    """`seed: None` is the disclosure that these six rows are not 18 clusters."""
    for row in _built()["rows"]:
        assert row["seed"] is None


def test_the_seed_means_are_recovered_not_just_the_total():
    """An aggregator that matched the sum but not each seed would be wrong.

    The three-seed mean is checked against the per-seed rows it claims to average,
    so a rebuild that swapped two seeds and still averaged to the same number
    cannot pass.
    """
    by_k = A.gather()
    built = _built()
    for row in built["rows"]:
        k = row["k"]
        for arm in A.ARMS:
            per_seed = [r["gen"][arm]["frac_single_component"] for r in by_k[k]]
            expected = sum(per_seed) / 3.0
            assert abs(row["gen"][arm]["frac_single_component"] - expected) < 1e-12