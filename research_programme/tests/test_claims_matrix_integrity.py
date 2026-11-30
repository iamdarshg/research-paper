"""Regression test for the claims-matrix generator's data-loss bug.

gd/claims_gates.py replaced the span from "## C21" to the sentinel
"# Claims deliberately NOT made". Every claim written between C22 and that sentinel --
C23, C24, C25 -- was silently deleted on each run. Measured before the fix: 25 sections
in, 22 out, C23/C24/C25 gone.

The first fix bounded the span at the next claim heading, but the splice still fused the
block's last line onto "## C23", so the heading stopped matching '^## C\\d+' while its
body survived (244 bytes short, one claim invisible). A loss of one heading is still a
loss: the matrix is the evidence ledger and the paper cites by these IDs.

This test pins both halves: no claim may disappear, and every claim heading must remain
recognisable to the matcher the rest of the suite uses.
"""
import os
import re
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
MATRIX = os.path.join(PROG, "CLAIMS_EVIDENCE_MATRIX.md")
GENERATORS = ["gd/claims_gates.py", "gd/claims_c14_c15.py", "gd/claims_c23.py"]


def _headings(path):
    with open(path, encoding="utf-8", newline="") as f:
        body = f.read().replace("\r", "")
    return [m.group(1) for m in re.finditer(r"^## (C\d+) ", body, re.M)]


def _all_double_hash(path):
    with open(path, encoding="utf-8", newline="") as f:
        body = f.read().replace("\r", "")
    return [ln for ln in body.split("\n") if ln.startswith("## ")]


@pytest.mark.parametrize("generator", GENERATORS)
def test_regenerating_the_claims_matrix_never_drops_a_claim(generator):
    if not os.path.exists(MATRIX):
        pytest.skip("claims matrix not present")
    path = os.path.join(PROG, generator)
    if not os.path.exists(path):
        pytest.skip(f"{generator} not present")

    before = _headings(MATRIX)
    raw_before = _all_double_hash(MATRIX)
    assert len(before) >= 20, f"matrix only has {len(before)} claims; is it truncated already?"

    backup = MATRIX + ".testbak"
    shutil.copy2(MATRIX, backup)
    try:
        r = subprocess.run([sys.executable, "-X", "utf8", generator],
                           capture_output=True, text=True, cwd=PROG)
        assert r.returncode == 0, f"{generator} failed: {r.stderr[-800:]}"

        after = _headings(MATRIX)
        raw_after = _all_double_hash(MATRIX)
        lost = [c for c in before if c not in after]
        assert not lost, (
            f"{generator} dropped claims {lost}. It replaced the span from C21 to the "
            f"end-of-file sentinel instead of stopping at the next claim heading, or it "
            f"spliced without a separator and fused a heading onto the previous line."
        )
        assert len(raw_after) >= len(raw_before), (
            f"{generator} reduced the number of '## ' headings from {len(raw_before)} "
            f"to {len(raw_after)}: a heading was fused or removed."
        )
    finally:
        shutil.copy2(backup, MATRIX)
        os.remove(backup)


def test_every_claim_heading_is_visible_to_the_claim_matcher():
    """A fused heading is invisible: '...argument.## C23 ...' contains no '^## C23'.

    This is how the second half of the bug escaped for a while -- the body was intact,
    so a byte-count check looked fine (244 bytes short on 65 kB), but one claim had
    stopped existing as far as anything that parses headings was concerned.
    """
    if not os.path.exists(MATRIX):
        pytest.skip("claims matrix not present")
    with open(MATRIX, encoding="utf-8", newline="") as f:
        body = f.read().replace("\r", "")
    headings = [m.group(1) for m in re.finditer(r"^## (C\d+) ", body, re.M)]
    # every literal '## C<n>' mention that begins a claim should be found
    literal = re.findall(r"## C(\d+) \u2014", body)
    missing = [c for c in literal if f"C{c}" not in headings]
    assert not missing, f"claims present as text but invisible as headings: {missing}"