"""The withdrawn C7 phrase must appear only inside its own retraction.

The first version of this test forbade the string outright, which fails because
the correction QUOTES the withdrawn sentence in order to withdraw it. A retraction
has to be allowed to name what it retracts; what must be impossible is for the
phrase to appear as an assertion. So the test locates each occurrence and
requires the next clause to be the contradiction.
"""
import json
import os
import re

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
ROOT = os.path.dirname(DATA)


def test_the_ablation_coverage_claim_matches_the_ablation():
    """C7's coverage sentence must describe the artefact it cites."""
    ab = json.load(open(os.path.join(DATA, "descriptor_ablation.json"), encoding="utf-8"))["arms"]
    keys = sorted(ab["per_arm"])
    assert len(keys) == 24 and ab["n_arrays"] == 24 and ab["n_samples"] == 3005
    assert {k.split("_")[0] for k in keys} == {"res32"}, "one resolution, not two"
    assert len({k.split("_")[-1] for k in keys}) == 4
    assert len({k.split("_")[1] for k in keys}) == 6

    matrix = open(os.path.join(ROOT, "CLAIMS_EVIDENCE_MATRIX.md"), encoding="utf-8").read()

    # the corrected assertion is present
    assert "one resolution, not two" in matrix
    assert "558 samples over twelve arms" in matrix

    # and the withdrawn phrase survives only where it is being withdrawn: each
    # occurrence must be followed, within the same sentence, by its contradiction.
    phr = "12 arms \u00d7 two resolutions"
    n = matrix.count(phr)
    assert n <= 1, "the withdrawn phrase appears %d times" % n
    if n == 1:
        i = matrix.index(phr)
        tail = matrix[i:i + 400]
        assert ("contradicts" in tail) or ("which is" not in tail and "all at 32^3" in tail), (
            "the phrase is asserted, not withdrawn:\n  " + tail[:200])