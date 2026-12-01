"""Correct the R7 sentence I just wrote: reviewer 4's "three of four" is not what the artefact says.

I copied the reviewer's clause into the abstract. Recomputing data/capacity_all3.json myself, the
75->150 epoch step lowers reconstruction at TWO of four decoder widths (8 and 12), not three
(20 and 32 rise). The aggregate over all twelve cells does fall (0.7526 -> 0.6892 -> 0.6771), so
the reviewer's conclusion -- the gain does not persist, so more training is not a monotone lever
-- is right even though their count is not. We ship our own count and note theirs.

This is the same failure this paper retracts three times elsewhere: a number that arrives
with an authority attached and gets pasted in without being recomputed.
"""
import io
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX = os.path.join(HERE, "manuscript", "main.tex")

src = io.open(TEX, encoding="utf-8", newline="").read()
NL = "\r\n" if "\r\n" in src else "\n"

OLD = (
    "but that gain does not persist---tripling again *lowers* reconstruction "
    "at three of four decoder widths---so more training is not a monotone lever and the "
    "dissociation is a matched-budget result;"
).replace("\n", NL)

NEW = (
    "but that gain does not persist---tripling again lowers reconstruction at "
    "two of four decoder widths and the twelve-cell mean falls from $0.753$ to $0.677$---"
    "so more training is not a monotone lever and the dissociation is a matched-budget result;"
).replace("\n", NL)

n = src.count(OLD)
if n == 0 and NEW in src:
    print("already applied")
    raise SystemExit(0)
if n != 1:
    raise SystemExit("anchor occurrences: %d (expected 1)" % n)

src = src.replace(OLD, NEW, 1)

# The claim must match the artefact it cites; re-derive rather than trust the sentence.
import json
from collections import defaultdict

d = json.load(io.open(os.path.join(HERE, "data", "capacity_all3.json"), encoding="utf-8"))
cells = defaultdict(dict)
for c in d["cells"]:
    cells[c["base"]][c["epochs"]] = c["recon_single_mean"]

lower = sum(1 for b in cells if cells[b][150] < cells[b][75])
assert lower == 2, "the artefact now says %d of 4 widths fall at 75->150, not 2" % lower

means = {}
for ep in (25, 75, 150):
    v = [c["recon_single_mean"] for c in d["cells"] if c["epochs"] == ep]
    means[ep] = sum(v) / len(v)
assert abs(means[25] - 0.753) < 1e-3, means[25]
assert abs(means[150] - 0.677) < 1e-3, means[150]

io.open(TEX, "w", encoding="utf-8", newline="").write(src)
print("R7 corrected: %d of 4 widths fall, means %.4f -> %.4f -> %.4f"
      % (lower, means[25], means[75], means[150]))