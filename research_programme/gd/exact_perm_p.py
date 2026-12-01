"""Exact permutation p-values for the five rank correlations, enumerated in full.

Why this exists. The manuscript reported rho = -0.83 at "exact permutation p = 0.033" and
rho = -0.94 at "p = 0.0028, the resolution floor". Enumerating all 720 orderings of six points
shows both numbers are the STRICT-exceedance count: they tally only permutations strictly more
extreme than the observed value, so the nine orderings tied at rho = -29/35 (and the five tied at
-33/35) are excluded from the tail.

The standard exact permutation p-value includes ties: p = #{|rho_perm| >= |rho_obs|} / N!. Under
that definition the values are 42/720 = 0.0583 and 12/720 = 0.0167, and the floor 2/720 = 0.0028
is attained only at |rho| = 1.

This matters for a conclusion, not just a label: at Bonferroni alpha = 0.01 with five
correlations, the inclusive values mean NONE of the five survives, whereas the strict values let
raw and whitened appear to. We ship the inclusive (conservative) definition as primary, report the
strict count beside it because that is what the earlier draft printed, and correct the conclusion.

Written to data/exact_perm.json with the full tail table, so the prose can be generated from it
rather than typed.
"""
import io
import itertools
import json
import os

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data")

N = 6
x = np.arange(N, dtype=float)

# Every ordering of six ranks, and its Spearman correlation against log2 k.
rhos = np.round(
    np.array([spearmanr(x, np.array(p, float)).correlation for p in itertools.permutations(range(N))]),
    12,
)
TOTAL = len(rhos)
assert TOTAL == 720, TOTAL
assert len(np.unique(rhos)) == 36, len(np.unique(rhos))

# The five correlations the paper reports, each against log2 k on six points.
D = json.load(io.open(os.path.join(DATA, "connectivity_all3.json"), encoding="utf-8"))
rows = D["rows"]
ks = np.log2([r["k"] for r in rows])
assert [r["k"] for r in rows] == [2, 4, 8, 16, 32, 64]


def col(path):
    out = []
    for r in rows:
        o = r
        for part in path.split("/"):
            o = o[part]
        out.append(float(o))
    return out


SERIES = {
    "gauss": col("gen/gauss/frac_single_component"),
    "raw": col("gen/raw/frac_single_component"),
    "white": col("gen/white/frac_single_component"),
    "recon_val": col("recon_val/frac_single_component"),
    "recon_train": col("recon_train/frac_single_component"),
}


def exact_p(obs):
    """Inclusive two-sided exact permutation p, and the strict-exceedance count beside it."""
    a = abs(obs)
    incl = int((np.abs(rhos) >= a - 1e-9).sum())
    strict = int((np.abs(rhos) > a + 1e-9).sum())
    return incl, strict


rec = {
    "purpose": (
        "Exact two-sided permutation p-values for the five rank correlations, by full enumeration "
        "of all 6! orderings. The inclusive count is primary; the strict-exceedance count is "
        "recorded because an earlier draft printed it as if it were the inclusive one."
    ),
    "n_points": N,
    "n_orderings": TOTAL,
    "n_distinct_rho": int(len(np.unique(rhos))),
    "definition_inclusive": "p = #{|rho_perm| >= |rho_obs|} / 6!  (ties counted in the tail)",
    "definition_strict": "p = #{|rho_perm| >  |rho_obs|} / 6!  (ties excluded)",
    "floor_inclusive": round(min(
        (np.abs(rhos) >= abs(v) - 1e-9).sum() / TOTAL for v in np.unique(rhos)[np.unique(rhos) < 0]
    ), 6),
    "rows": [],
}

for name, vals in SERIES.items():
    obs = float(spearmanr(ks, vals).correlation)
    incl, strict = exact_p(obs)
    rec["rows"].append({
        "series": name,
        "values": [round(v, 6) for v in vals],
        "rho": round(obs, 6),
        "rho_fraction": "%d/35" % round(obs * 35),
        "p_inclusive": round(incl / TOTAL, 6),
        "p_inclusive_count": incl,
        "p_strict": round(strict / TOTAL, 6),
        "p_strict_count": strict,
        "asymptotic_p": None,
    })

# Asymptotic p for comparison, on the same points.
from scipy.stats import t as _t  # noqa: E402

for row in rec["rows"]:
    r = row["rho"]
    with np.errstate(divide="ignore", invalid="ignore"):
        stat = r * np.sqrt((N - 2) / (1 - r * r)) if abs(r) < 1 else np.inf
    p = 2 * (1 - _t.cdf(abs(stat), N - 2)) if np.isfinite(stat) else 0.0
    row["asymptotic_p"] = round(float(p), 6)

# The tail table, so the prose can quote which rho values share a tail count.
tail = []
for v in sorted(np.unique(rhos)[np.unique(rhos) < -0.5]):
    c = int((np.abs(rhos - v) < 1e-9).sum())
    ge = int((np.abs(rhos) >= abs(v) - 1e-9).sum())
    tail.append({"rho": round(float(v), 6), "attained": c, "count_ge": ge,
                 "p_inclusive": round(ge / TOTAL, 6)})
rec["negative_tail"] = tail

rec["verdict"] = (
    "Under the inclusive definition no correlation among the five survives a Bonferroni-"
    "corrected alpha of 0.01: the two strongest are raw and whitened at p = %.4f, and gauss at "
    "p = %.4f. The earlier draft's 0.033 and 0.0028 were strict-exceedance counts and are "
    "anti-conservative because they drop the permutations tied with the observed value."
    % (min(r["p_inclusive"] for r in rec["rows"]),
       [r for r in rec["rows"] if r["series"] == "gauss"][0]["p_inclusive"])
)

out = os.path.join(DATA, "exact_perm.json")
io.open(out, "w", encoding="utf-8", newline="\n").write(
    json.dumps(rec, indent=1, sort_keys=False) + "\n"
)

print("wrote", out)
print("orderings %d, distinct rho %d, inclusive floor %.4f"
      % (TOTAL, rec["n_distinct_rho"], rec["floor_inclusive"]))
print()
print("%-12s %8s %12s %12s %12s" % ("series", "rho", "p_incl", "p_strict", "asymptotic"))
for r in rec["rows"]:
    print("%-12s %8.4f %12.4f %12.4f %12.4f"
          % (r["series"], r["rho"], r["p_inclusive"], r["p_strict"], r["asymptotic_p"]))
print()
print(rec["verdict"])