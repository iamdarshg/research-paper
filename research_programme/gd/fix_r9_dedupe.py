"""Remove my two duplicated R9 insertions; keep the R7 abstract fix.

Two things collided. My fix_r7_r9.py had a non-idempotent anchor (the replacement still
contained the anchor text), so a second run appended the R9 sentence again. And the concurrent
writer had independently added an R9 disclosure of their own in the contributions list, which
is where it belongs.

So the paragraph at the oracle section should keep its ORIGINAL sentence, and my inserted copy
should go -- both of them. This script removes them and asserts the R7 text is still present.
"""
import io
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX = os.path.join(HERE, "manuscript", "main.tex")

src = io.open(TEX, encoding="utf-8", newline="").read()
NL = "\r\n" if "\r\n" in src else "\n"

INSERTED = (
    " That interval is however too narrow for the inference it invites, because width is a "
    "\\emph{designed} factor whose trend we report separately below: treating the eighteen "
    "(width, seed) cells as exchangeable random clusters folds a fixed main effect into the "
    "between-cluster variance, and width carries $41\\%$ of the cell-mean sum of squares "
    "against $15\\%$ for the seed. Clustering instead on the actual replicate---the training "
    "seed, three clusters---gives the wider interval $[0.493, 0.648]$, and we quote that one "
    "wherever the claim is about the population of trainings rather than about these six widths."
).replace("\n", NL)

n = src.count(INSERTED)
print("duplicate insertions found:", n)
if n != 2:
    raise SystemExit(
        "expected exactly the two duplicates this script exists to remove, found %d -- refusing "
        "to edit a manuscript whose state I do not recognise" % n
    )

src = src.replace(INSERTED, "")

# The R7 fix must survive; assert it rather than assume it.
R7 = "tripling again *lowers* reconstruction at three of four decoder widths"
assert R7 in src, "the R7 abstract fix is gone -- stop, do not save an edit that loses it"
assert "tripling the training budget moves reconstruction by at most $+0.21$ but the oracle" not in src, (
    "the old one-sided R7 sentence is still present"
)

io.open(TEX, "w", encoding="utf-8", newline="").write(src)
print("remaining insertions:", src.count(INSERTED))
print("bytes:", len(src))
