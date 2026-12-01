"""Correct two digits that round UP past their measured value, at four sites.

Measured, from data/capacity_all3.json at decoder width 12, 25 -> 75 epochs:
  reconstruction-connectivity gain  +0.204861  (prints +0.20 at 2dp, +0.205 at 3dp)
  oracle gain                       +0.003472  (prints +0.003 at 3dp, +0.0035 at 4dp)

The manuscript printed +0.21 and +0.004. Both are wrong at the printed precision,
and both are wrong in the same direction: up. That is the failure mode this paper
retracts three times (a number that looks like a measurement because nobody
re-derived it), so it gets the same treatment -- print the measured value at a
precision that survives re-derivation, and pin it.

No per-seed unit anywhere in the artefact yields +0.21 (per-seed recon gains at
width 12 are +0.375, +0.0625, +0.1771), so the digit did not come from a different
unit; it came from rounding by eye.
"""
import io
import os
import re

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX = os.path.join(HERE, "manuscript", "main.tex")

src = io.open(TEX, encoding="utf-8", newline="").read()
NL = "\r\n" if "\r\n" in src else "\n"
applied, skipped = [], []


def once(old, new, label):
    """Splice once, tolerating the source's line wrapping.

    main.tex wraps paragraphs at ~95 columns, so an anchor written as one line
    never matches. Match on a whitespace-collapsed copy instead, then map the
    match back to source offsets so only the matched span is replaced.
    """
    global src
    w = new.replace("\n", NL)
    if w in src:
        skipped.append(label)
        return
    pat = r"\s+".join(re.escape(tok) for tok in old.split())
    hits = list(re.finditer(pat, src))
    if len(hits) != 1:
        raise SystemExit("ANCHOR: %s matched %d times (need 1)" % (label, len(hits)))
    m = hits[0]
    src = src[:m.start()] + w + src[m.end():]
    applied.append(label)


# 1. abstract: the pair, and state the base so the reader can check the arithmetic
once(
    "tripling the training budget moves reconstruction by at most $+0.21$ while moving the oracle by $+0.004$,",
    "tripling the training budget moves reconstruction by at most $+0.205$ while moving the oracle by $+0.003$,",
    "abstract epoch pair",
)

# 2. summary bullet: same pair, with the 0.58 base already named there
once(
    "reconstruction connectivity by at most $+0.21$ from a $0.58$ base, and moves the oracle by $+0.004$,",
    "reconstruction connectivity by at most $+0.205$ from a $0.576$ base, and moves the oracle by $+0.003$,",
    "summary bullet epoch pair",
)

# 3. results body: the oracle digit only (its reconstruction digit is already +0.205)
once(
    "Tripling training at width $12$ moves the oracle by $+0.004$ while moving reconstruction by $+0.205$;",
    "Tripling training at width $12$ moves the oracle by $+0.0035$ while moving reconstruction by $+0.2049$;",
    "results body epoch pair",
)

io.open(TEX, "w", encoding="utf-8", newline="").write(src)
print("applied: %s" % (applied,))
if skipped:
    print("already applied: %s" % (skipped,))

# Re-derive from the artefact and refuse to ship a number the artefact contradicts.
import json
d = json.load(io.open(os.path.join(HERE, "data", "capacity_all3.json"), encoding="utf-8"))
cells = {(c["base"], c["epochs"]): c for c in d["cells"]}
a, b = cells[(12, 25)], cells[(12, 75)]
gain_r = b["recon_single_mean"] - a["recon_single_mean"]
gain_o = b["oracle_single_mean"] - a["oracle_single_mean"]
assert abs(gain_r - 0.204861) < 1e-5, gain_r
assert abs(gain_o - 0.003472) < 1e-5, gain_o
assert abs(a["recon_single_mean"] - 0.576389) < 1e-5, a["recon_single_mean"]
# neither printed digit may round up past the measurement again
assert float("%.3f" % gain_r) == 0.205, "%.3f" % gain_r
assert float("%.4f" % gain_o) == 0.0035, "%.4f" % gain_o
print("verified against artefact: recon %+.6f, oracle %+.6f, base %.6f"
      % (gain_r, gain_o, a["recon_single_mean"]))