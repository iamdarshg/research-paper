"""Close reviewer 4's R7 and R9: the epoch curve, and the cluster unit.

R7. The abstract said "tripling the training budget moves reconstruction by at most +0.21 but the
    oracle by +0.004". Both numbers are right, but they are the SAME cell (decoder width 12,
    25->75 epochs) and the 25->75 improvement does not persist: at 75->150 it reverses at three
    of four widths, and the aggregate over twelve cells FALLS 0.7526 -> 0.6892 -> 0.6771. The
    body and the table caption already say this; the abstract did not, so it read as a monotone
    reward for more training. It now carries the reversal.

R9. The paper clustered on 18 (width, seed) cells. Width is a designed factor whose trend is
    reported separately, so folding it into the between-cluster variance makes the interval too
    narrow. Clustering on the actual replicate (training seed, 3 clusters) gives [0.493, 0.648],
    which is wider than [0.537, 0.604]. Both are now printed, with the reason.

Anchors must match exactly once, and the file's newline convention is detected rather than
assumed, because main.tex has flipped LF <-> CRLF twice in this project.
"""
import io
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX = os.path.join(HERE, "manuscript", "main.tex")

src = io.open(TEX, encoding="utf-8", newline="").read()
NL = "\r\n" if "\r\n" in src else "\n"
applied, skipped = [], []


def once(old, new, label):
    """Splice `new` in place of `old`, exactly once, and refuse to run twice.

    The naive guard -- "if `new` is already in the file, skip" -- is not enough: an anchor that
    still occurs inside its own replacement makes the patch apply again on every run. That is
    how R9 was appended twice. The guard therefore also refuses a `new` whose `old` it can still
    find, and the caller's anchors are written so that `old` does not survive into `new`.
    """
    global src
    o = old.replace("\n", NL)
    w = new.replace("\n", NL)
    before = src.count(w) - w.count(o)
    n = src.count(o)
    if n == 0:
        if w in src:
            skipped.append(label + " (already applied)")
            return
        raise SystemExit("ANCHOR MISSING for %s (%d occurrences)" % (label, n))
    if n != 1:
        raise SystemExit("ANCHOR AMBIGUOUS for %s (%d occurrences)" % (label, n))
    if o in w:
        raise SystemExit(
            "NON-IDEMPOTENT anchor for %s: the replacement still contains its own anchor, so a "
            "second run would append the text again" % label
        )
    src = src.replace(o, w, 1)
    applied.append(label)


# ---------------------------------------------------------------- R7: abstract epoch curve
once(
    "tripling the training budget moves reconstruction by at most $+0.21$ but the oracle by "
    "$+0.004$, and refining to $48^3$ lowers the oracle to $0.345$.",
    "tripling the training budget moves reconstruction by at most $+0.21$ while moving the "
    "oracle by $+0.004$, but that gain does not persist---tripling again *lowers* reconstruction "
    "at three of four decoder widths---so more training is not a monotone lever and the "
    "dissociation is a matched-budget result; refining to $48^3$ lowers the oracle to $0.345$.",
    "R7 abstract epoch curve",
)

# ------------------------------------------------------------------- R9: the cluster unit
# The anchor must not span a line break: this paragraph is hard-wrapped and the interval itself
# sits at the start of a line, so a pattern written with an ordinary space between "is" and
# "$[0.537" matches nothing. Anchor on the last clause of the sentence instead.
once(
    "that would treat all $432$ draws as independent.",
    "that would treat all $432$ draws as independent. That interval is however "
    "too narrow for the inference it invites, because width is a \\emph{designed} factor whose "
    "trend we report separately below: treating the eighteen (width, seed) cells as exchangeable "
    "random clusters folds a fixed main effect into the between-cluster variance, and width "
    "carries $41\\%$ of the cell-mean sum of squares against $15\\%$ for the seed. Clustering "
    "instead on the actual replicate---the training seed, three clusters---gives the wider "
    "interval $[0.493, 0.648]$, and we quote that one wherever the claim is about the "
    "population of trainings rather than about these six widths.",
    "R9 cluster unit",
)

io.open(TEX, "w", encoding="utf-8", newline="").write(src)
print("newline:", "CRLF" if NL == "\r\n" else "LF")
print("applied:", applied)
print("skipped:", skipped)
print("bytes:", len(src))
