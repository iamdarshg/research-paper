"""Correct the permutation p-values: inclusive counts, and the conclusion that follows.

The draft printed strict-exceedance counts (0.033 for rho=-0.83, 0.0028 for rho=-0.94) as exact
permutation p-values. Under the standard inclusive definition p = #{|rho_perm| >= |rho_obs|}/6!,
the values are 0.0583 and 0.0167, and 0.0028 is attained only at |rho| = 1. Each statement is
rewritten from data/exact_perm.json, and the multiplicity conclusion is corrected: at Bonferroni
alpha = 0.01 NONE of the five correlations survives, so the earlier "while raw and whitened ...
which do" is withdrawn.

Three anchors, each required to occur exactly once, each cited to the row it comes from.
"""
import io
import json
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX = os.path.join(HERE, "manuscript", "main.tex")
R = json.load(io.open(os.path.join(HERE, "data", "exact_perm.json"), encoding="utf-8"))

by = {r["series"]: r for r in R["rows"]}
g = by["gauss"]
w = by["white"]
assert g["rho_fraction"] == "-29/35", g["rho_fraction"]
assert w["rho_fraction"] == "-33/35", w["rho_fraction"]
assert abs(g["p_inclusive"] - 0.0583) < 1e-4, g["p_inclusive"]
assert abs(w["p_inclusive"] - 0.0167) < 1e-4, w["p_inclusive"]
# The artefact stores six decimals, so compare at that precision rather than to the exact rational.
assert abs(R["floor_inclusive"] - 2.0 / 720.0) < 1e-5, R["floor_inclusive"]

src = io.open(TEX, encoding="utf-8", newline="").read()
NL = "\r\n" if "\r\n" in src else "\n"
s = src.replace("\r\n", "\n")

applied, skipped = [], []


def once(old, new, label):
    global s
    n = s.count(old)
    if n == 0:
        if new in s:
            skipped.append(label)
            return
        raise SystemExit("ANCHOR MISSING for %s" % label)
    if n != 1:
        raise SystemExit("ANCHOR AMBIGUOUS for %s (%d)" % (label, n))
    if old in new:
        raise SystemExit("NON-IDEMPOTENT for %s" % label)
    s = s.replace(old, new, 1)
    applied.append(label)


# ------------------------------------------------------------------- first sentence
OLD1 = (
    "same column gives $\\rho = -0.83$ with \\emph{exact} permutation $p = 0.033$ (asymptotic\n"
    "$p = 0.042$; with $n = 6$ the exact two-sided floor is $2/720 = 0.0028$) and endpoints $0.617$\n"
    "to $0.547$"
)
NEW1 = (
    "same column gives $\\rho = -0.83$ with \\emph{exact} permutation $p = "
    + ("%.4f" % g["p_inclusive"]) +
    "$ over all $6! = 720$\norderings (inclusive of ties; the asymptotic approximation gives "
    "$p = " + ("%.4f" % g["asymptotic_p"]) +
    "$, and counting only the orderings \\emph{strictly} more extreme would give $p = "
    + ("%.4f" % g["p_strict"]) + "$) and endpoints $0.617$ to\n$0.547$"
)
once(OLD1, NEW1, "exact p for gauss")

# ------------------------------------------------------------------- multiplicity sentence
# The anchor starts mid-line deliberately: the source wraps as "at a\nBonferroni-corrected ...",
# so a pattern beginning "at a Bonferroni-corrected" can never match.
OLD2 = (
    "Bonferroni-corrected level of $0.01$ the oracle's $\\rho = -0.83$ does \\emph{not} survive\n"
    "($p = 0.033$), while raw and whitened both give $\\rho = -0.94$ at $p = 0.0028$, the\n"
    "resolution floor of a six-point permutation test, which do."
)
NEW2 = (
    "Bonferroni-corrected level of $0.01$ \\emph{none} of the five survives: the oracle's\n"
    "$\\rho = -0.83$ gives $p = "
    + ("%.4f" % g["p_inclusive"]) +
    "$, and raw and whitened both give $\\rho = -0.94$ at $p = "
    + ("%.4f" % w["p_inclusive"]) +
    "$, which is above $0.01$ because the floor of the exact two-sided test,\n"
    "$2/720 = " + ("%.4f" % R["floor_inclusive"]) +
    "$, is attained only at $|\\rho| = 1$. An earlier draft quoted the\n"
    "strict-exceedance counts ($0.033$ and $0.0028$) as if they were the inclusive ones; they drop\n"
    "the orderings tied with the observed value, which here is nine of seven hundred and twenty,\n"
    "and they are the reason that draft could say two of the five survived."
)
once(OLD2, NEW2, "multiplicity conclusion")

# The word "do" now contradicts the surrounding prose if any earlier trace remains.
if "which do." in s:
    raise SystemExit("a 'which do.' fragment survives; the conclusion sentence is still split")

io.open(TEX, "w", encoding="utf-8", newline="").write(s.replace("\n", NL))
print("applied:", applied)
print("skipped:", skipped)
print("bytes:", len(s))