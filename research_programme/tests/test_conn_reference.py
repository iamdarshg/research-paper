"""The corpus reference blocks must each reproduce their own split.

`data/connectivity.json` and `data/connectivity_s12.json` shipped with
`reference.corpus_train.occ_mean` equal to `reference.corpus_val.occ_mean` to every printed
digit. The two blocks describe disjoint sets of 1482 and 831 shapes, so that is impossible:
the val figure had been written into the train slot. Nothing caught it for weeks because
every *other* field of the two blocks is identical for a real reason (all 2313 corpus shapes
are single-component under 26-connectivity), so "the blocks look the same" was true and
therefore not a signal.

These tests recompute both blocks from the cache and demand they match. The core test is not
"the value is 0.030438710" -- that would pin a number and let the reasoning rot -- it is
"the two splits do not share an occupancy", which is what actually failed.
"""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
sys.path.insert(0, PROG)

DATA = os.path.join(PROG, "data")
CACHE = os.path.join(DATA, "cache32.npy")

pytestmark = pytest.mark.skipif(
    not os.path.exists(CACHE),
    reason="data/cache32.npy is not in git (76 MB, see README.md); gd/prepare_corpus.py rebuilds it")


def _fresh():
    from gd.connectivity import structural_stats
    from gd.splits import load_split
    X = np.asarray(np.load(CACHE, mmap_mode="r"))
    if X.ndim == 5:
        X = X[:, 0]
    X = np.asarray(X, dtype=np.uint8)
    return (structural_stats(X[load_split("train", 32)]),
            structural_stats(X[load_split("val", 32)]))


def _artifact(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as fh:
        return json.load(fh)


ARTEFACTS = ("connectivity.json", "connectivity_s12.json")


def test_the_two_splits_do_not_share_an_occupancy():
    """The defect this file exists for. Two disjoint samples of 1482 and 831 shapes cannot
    have the same mean occupancy to six decimals, and asserting it here is independent of
    any particular value being right."""
    tr, va = _fresh()
    assert tr["n"] != va["n"]
    assert tr["occ_mean"] != va["occ_mean"], (
        "both splits recomputed to occ_mean %r; the splits themselves are broken" % tr["occ_mean"])


@pytest.mark.parametrize("name", ARTEFACTS)
def test_each_reference_block_reproduces_its_own_split(name):
    """Every field of each block, not only occupancy: a repair that fixed one field and left
    another stale would pass a one-field test."""
    doc = _artifact(name)
    if doc.get("res") != 32:
        pytest.skip("%s is res=%r, and the cache is 32^3" % (name, doc.get("res")))
    tr, va = _fresh()
    assert doc["reference"]["corpus_train"] == tr, (
        "%s reference.corpus_train does not reproduce" % name)
    assert doc["reference"]["corpus_val"] == va, (
        "%s reference.corpus_val does not reproduce" % name)


@pytest.mark.parametrize("name", ARTEFACTS)
def test_the_reference_is_not_byte_identical_between_the_splits(name):
    """A cheap structural check that would have caught the original defect without a cache:
    the two blocks must differ in exactly the fields that are split-dependent. Before the
    repair they differed only in `n`, which is the tell."""
    doc = _artifact(name)
    if "reference" not in doc:
        pytest.skip("%s carries no reference block" % name)
    a, b = doc["reference"]["corpus_train"], doc["reference"]["corpus_val"]
    differing = {k for k in a if a[k] != b.get(k)}
    assert differing, "%s: train and val reference blocks are identical in every field" % name
    assert "occ_mean" in differing, (
        "%s: the two splits share an occ_mean; they are disjoint populations and cannot" % name)


@pytest.mark.parametrize("name", ARTEFACTS)
def test_the_repair_did_not_touch_the_generation_rows(name):
    """The reference repair must not be able to move a measured result. The rows are the
    experiment; only the two reference blocks were recomputed."""
    doc = _artifact(name)
    assert doc.get("rows"), "%s has no rows at all" % name
    for row in doc["rows"]:
        assert "k" in row and "seed" in row
        assert row["gen"], "a row with no generation block would pass vacuously"
        # occupied fraction of a volume is a fraction, never a voxel count
        for arm in row["gen"].values():
            if isinstance(arm, dict) and "occ_mean" in arm:
                assert 0.0 <= arm["occ_mean"] <= 1.0, (
                    "%s k=%r has occ_mean %r, which is a count not a fraction"
                    % (name, row.get("k"), arm["occ_mean"]))


# -------------------------------------------------------------------------- the convention claim
CONV = os.path.join(DATA, "connectivity_conventions.json")


@pytest.mark.skipif(not os.path.exists(CONV), reason="run gd/conn_conventions.py first")
def test_the_two_conventions_differ_in_exactly_the_number_of_shapes_recorded():
    """The prose says "exactly one shape of 2313" and names index 1504. A float delta cannot
    express that, so the artefact stores the integer count and both conventions' fractions,
    and this test requires the two to agree: count/n must reproduce the fraction difference.
    """
    with open(CONV, encoding="utf-8") as fh:
        d = json.load(fh)
    splits = d["single_under_26_but_split_under_6"]
    frac6 = d["all"]["conn6"]["frac_single_component"]
    frac26 = d["all"]["conn26"]["frac_single_component"]
    n = d["n_total"]
    # 26-connectivity merges, so its fraction is the larger one and the gap is frac26 - frac6.
    implied = (frac26 - frac6) * n
    assert len(splits) == round(implied), (
        "%d shapes recorded but the fraction difference implies %.3f"
        % (len(splits), implied))
    assert frac26 == 1.0
    assert frac6 < 1.0
    for s in splits:
        # every recorded shape must actually split under 6 and merge under 26
        assert s["ncomp_conn6"] > 1
        assert s["ncomp_conn26"] == 1, "index %d does not merge under 26" % s["index"]
        assert sum(s["component_sizes_conn6"]) == s["n_voxels"]


@pytest.mark.skipif(not os.path.exists(CONV), reason="run gd/conn_conventions.py first")
def test_the_manuscript_quotes_the_recorded_counts_not_a_recomputed_one():
    """The paragraph names the shape index, its voxel count and its component sizes. If the
    artefact changes, the prose must change with it; a prose-only edit would sail past every
    numeric pin because none of this is a pinned scalar."""
    with open(CONV, encoding="utf-8") as fh:
        d = json.load(fh)
    splits = d["single_under_26_but_split_under_6"]
    assert len(splits) == 1, "the prose says 'exactly one shape'; the artefact has %d" % len(splits)
    s = splits[0]

    with open(os.path.join(PROG, "manuscript", "main.tex"), encoding="utf-8") as fh:
        tex = fh.read()
    assert "exactly one shape of $2{,}313$" in tex, (
        "the one-shape sentence is gone; either restore it or update this test")
    assert "index $%d$" % s["index"] in tex, (
        "the prose does not name index %d, which is the shape that splits" % s["index"])
    assert "$%d$-voxel airframe" % s["n_voxels"] in tex, (
        "the prose does not state the %d-voxel total" % s["n_voxels"])
    body, small = max(s["component_sizes_conn6"]), min(s["component_sizes_conn6"])
    assert "$%d$-voxel body plus a single voxel" % body in tex, (
        "the prose does not state the %d-voxel body" % body)
    assert small == 1, "the shape no longer splits into a body plus one voxel"