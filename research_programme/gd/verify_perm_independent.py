"""Independent recomputation of the exact permutation tails, from the raw connectivity artefact.

This does not read data/exact_perm.json. It recomputes rho for each series straight from
data/connectivity_all3.json (rows[] are already the 3-seed aggregates: gen.gauss, gen.raw,
gen.white, recon_val, recon_train) and enumerates all 720 orderings itself, so an error in the
artefact cannot hide behind a passing pin.

Also prints the rendered page carrying the multiplicity sentence, so the claim is checked in the
document a reader sees rather than in the source.
"""
import io
import itertools
import json
import os
import re

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALL3 = os.path.join(HERE, "data", "connectivity_all3.json")
PDF = os.path.join(HERE, "manuscript", "main.pdf")

d = json.load(io.open(ALL3, encoding="utf-8"))
by_k = {int(r["k"]): r for r in d["rows"]}
KS = [2, 4, 8, 16, 32, 64]
LOGK = [float(i + 1) for i in range(len(KS))]


def spearman(xs, ys):
    """Exact Spearman on n = 6: average ranks, Pearson on the ranks."""
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for t in range(i, j + 1):
                r[order[t]] = avg
            i = j + 1
        return r

    a, b = ranks(xs), ranks(ys)
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    num = sum((a[i] - ma) * (b[i] - mb) for i in range(n))
    den = (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** 0.5
    return num / den


GET = {
    "gauss": lambda r: r["gen"]["gauss"]["frac_single_component"],
    "raw": lambda r: r["gen"]["raw"]["frac_single_component"],
    "white": lambda r: r["gen"]["white"]["frac_single_component"],
    "recon_val": lambda r: r["recon_val"]["frac_single_component"],
    "recon_train": lambda r: r["recon_train"]["frac_single_component"],
}

print("series values at k =", KS)
vals = {}
for name, g in GET.items():
    v = [float(g(by_k[k])) for k in KS]
    vals[name] = v
    print("  %-12s rho=%+.4f  %s" % (name, spearman(LOGK, v), [round(x, 4) for x in v]))

perm = [spearman(LOGK, list(p)) for p in itertools.permutations(LOGK)]
assert len(perm) == 720, len(perm)
distinct = sorted(set(round(x, 9) for x in perm))
print()
print("control: 720 orderings of y with x fixed")
print("  min=%+.4f max=%+.4f distinct-rho=%d" % (min(perm), max(perm), len(distinct)))

TOL = 1e-9
print()
print("%-12s %8s %10s %10s %6s" % ("series", "rho", "inclusive", "strict", "tied"))
for name in GET:
    rho = spearman(LOGK, vals[name])
    inc = sum(1 for p in perm if abs(p) >= abs(rho) - TOL)
    strict = sum(1 for p in perm if abs(p) > abs(rho) + TOL)
    tied = sum(1 for p in perm if abs(abs(p) - abs(rho)) <= TOL)
    print("%-12s %+8.4f %4d/720=%.4f %4d/720=%.4f %6d"
          % (name, rho, inc, inc / 720.0, strict, strict / 720.0, tied))

print()
print("Bonferroni-corrected 0.01 over five series: inclusive p must exceed 0.01 to fail to reject")
for name in GET:
    rho = spearman(LOGK, vals[name])
    inc = sum(1 for p in perm if abs(p) >= abs(rho) - TOL) / 720.0
    print("  %-12s p=%.4f  %s" % (name, inc, "survives" if inc < 0.01 else "does NOT survive"))

print()
print("=== rendered page carrying the multiplicity sentence ===")
try:
    import pymupdf
except ImportError:
    import fitz as pymupdf
doc = pymupdf.open(PDF)
hits = 0
for pno in range(len(doc)):
    text = re.sub(r"\s+", " ", doc[pno].get_text())
    if "state the multiplicity explicitly" in text:
        hits += 1
        i = text.find("state the multiplicity explicitly")
        print("page %d of %d" % (pno + 1, len(doc)))
        print(text[i:i + 660])
        break
print("pages scanned:", len(doc))