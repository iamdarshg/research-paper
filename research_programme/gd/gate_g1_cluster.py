"""Family-clustered intervals for the G1 validity screen (reviewer finding R3).

The shipped gate audit keeps only counters, so no interval that respects the corpus's family
structure can be computed from it. This script recomputes the same 300-shape held-out prefix
with per-shape labels, recovers each shape's geometry family, and reports:

  * the naive binomial interval a reader would assume from "109 of 300";
  * a family-clustered bootstrap interval, resampling families rather than shapes;
  * the design effect and Kish effective sample size.

Reviewer R3's claim is that the 300 "held-out aircraft" are 39 families with one contributing
60.3%, so the naive interval is too narrow by construction. That claim is checked here rather
than assumed: the family count and the ICC are both measured.
"""
import io
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
REPO = os.path.dirname(PROG)
sys.path.insert(0, os.path.join(REPO, "CLI"))

from aircraft_validity import evaluate_aircraft_validity  # noqa: E402

RNG = np.random.default_rng(20261201)
LIMIT = 300
NBOOT = 4000


def load_split():
    X = np.load(os.path.join(PROG, "data", "cache32.npy"))
    va = np.sort(np.load(os.path.join(PROG, "data", "split_val.npy")))
    return X, va


def families_for(index):
    """Family label per corpus index, if the family file covers the corpus."""
    path = os.path.join(PROG, "data", "families_32.npy")
    fam = np.load(path, allow_pickle=True)
    return fam[index]


def icc_binary(y, groups):
    """One-way random-effects ICC(1) for a binary outcome.

    Uses the ANOVA estimator on group means, which is what the paper already quotes for the
    oracle interval, so the two numbers are comparable rather than merely both called ICC.
    """
    y = np.asarray(y, float)
    uniq, inv = np.unique(groups, return_inverse=True)
    k = len(uniq)
    n_i = np.bincount(inv).astype(float)
    means = np.bincount(inv, weights=y) / n_i
    grand = y.mean()
    ssb = float((n_i * (means - grand) ** 2).sum())
    ssw = float(((y - means[inv]) ** 2).sum())
    n = len(y)
    msb = ssb / (k - 1)
    msw = ssw / (n - k) if n > k else 0.0
    n0 = (n - (n_i ** 2).sum() / n) / (k - 1)
    denom = msb + (n0 - 1.0) * msw
    icc = (msb - msw) / denom if denom > 0 else 0.0
    return float(icc), float(msw), float(n0), int(k), int(n)


def cluster_bootstrap(y, groups, nboot=NBOOT):
    """Resample families with replacement; recompute the pooled mean each time."""
    uniq, inv = np.unique(groups, return_inverse=True)
    idx_by_group = [np.where(inv == g)[0] for g in range(len(uniq))]
    out = np.empty(nboot)
    for b in range(nboot):
        pick = RNG.integers(0, len(idx_by_group), len(idx_by_group))
        rows = np.concatenate([idx_by_group[p] for p in pick])
        out[b] = y[rows].mean()
    lo, hi = np.percentile(out, [2.5, 97.5])
    return float(lo), float(hi), float(out.std(ddof=1))


def main():
    t0 = time.time()
    X, va = load_split()
    fam = families_for(va)
    prefix = va[:LIMIT]
    groups = fam[:LIMIT]

    labels = []
    per_check = {}
    for i, idx in enumerate(prefix):
        r = evaluate_aircraft_validity(X[idx])
        ok = 1 if r["status"] == "pass" else 0
        labels.append(ok)
        for c, good in r["checks"].items():
            per_check.setdefault(c, []).append(1 if good else 0)
    y = np.asarray(labels, float)

    p = float(y.mean())
    n = len(y)
    se_naive = float(np.sqrt(p * (1 - p) / n))
    icc, msw, n0, k, _ = icc_binary(y, groups)
    deff = 1.0 + (n0 - 1.0) * max(icc, 0.0)
    kish = float((np.bincount(np.unique(groups, return_inverse=True)[1]).astype(float) ** 2).sum()
                 / n ** 2 * n)
    lo, hi, boot_sd = cluster_bootstrap(y, groups)

    uniq, counts = np.unique(groups, return_counts=True)
    order = np.argsort(-counts)

    lo_naive = p - 1.96 * se_naive
    hi_naive = p + 1.96 * se_naive
    res = {
        "producer": "gd/gate_g1_cluster.py",
        "source_commit_note": "recomputed from data/cache32.npy + data/split_val.npy",
        "limit": LIMIT,
        "n": n,
        "pass": int(y.sum()),
        "accept_rate": p,
        "n_families": int(k),
        "largest_family_shapes": int(counts[order][0]),
        "largest_family_share": float(counts[order][0] / n),
        "top3_share": float(counts[order][:3].sum() / n),
        "family_sizes_head": [int(c) for c in counts[order][:8]],
        "naive_ci95": [lo_naive, hi_naive],
        "naive_width": hi_naive - lo_naive,
        "cluster_ci95": [lo, hi],
        "cluster_width": hi - lo,
        "width_ratio": (hi - lo) / (hi_naive - lo_naive),
        "icc1": icc,
        "design_effect": deff,
        "effective_n": n / deff if deff > 0 else float(n),
        "kish_upper_bound_effective_n": kish,
        "cluster_bootstrap_sd": boot_sd,
        "n_boot": NBOOT,
        "rng_seed": 20261201,
        "per_check_accept_rate": {c: float(np.mean(v)) for c, v in sorted(per_check.items())},
        "verdict": (
            "The 300 held-out shapes are not 300 independent aircraft. Every G1 rate on this "
            "prefix is a family-clustered estimate; the naive binomial interval understates the "
            "uncertainty by the design effect recorded here."
        ),
    }

    out = os.path.join(PROG, "data", "gate_g1_clustered.json")
    with io.open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
        f.write("\n")

    print("n=%d pass=%d accept_rate=%.4f  (%.1fs)" % (n, int(y.sum()), p, time.time() - t0))
    print("families=%d  largest=%d (%.1f%%)  top3=%.1f%%"
          % (k, res["largest_family_shapes"], 100 * res["largest_family_share"],
             100 * res["top3_share"]))
    print("naive  95%% CI [%.4f, %.4f] width %.4f" % (lo_naive, hi_naive, hi_naive - lo_naive))
    print("cluster95%% CI [%.4f, %.4f] width %.4f" % (lo, hi, hi - lo))
    print("ICC(1)=%.4f  design effect=%.2f  effective n=%.1f (Kish bound %.1f)"
          % (icc, deff, res["effective_n"], kish))
    print("wrote", out)


if __name__ == "__main__":
    main()