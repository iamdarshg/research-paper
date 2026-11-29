"""PROBE F + J: is the reported oracle sd the right uncertainty?

oracle_ci.py draws `draws`=24 posterior redraws per (k, seed) cell, 18 cells at 32^3.
The paper reports 0.570 +/- 0.077 over 432 draws and treats it as the oracle's performance.
But the independent experimental unit (the paper says so itself, Sec 4.6) is the (k, seed)
configuration.  Pooling 24 draws from a cell as if independent inflates n and reports
WITHIN-cell sampling noise as if it were between-configuration uncertainty.

Variance decomposition, plus a cluster-level (n=18) interval.
"""
import json
import os

import numpy as np
from scipy import stats

PROG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(PROG, "data")


def analyse(fn, label, unit):
    O = json.load(open(os.path.join(DATA, fn)))
    rows = O["rows"]
    A = {r["tag"]: np.array(r["A_posterior"]["values"], float) for r in rows}
    B = {r["tag"]: np.array(r["B_sampling"]["values"], float) for r in rows}
    print("=" * 78)
    print(f"{label}: {len(rows)} cells, {O['draws']} draws/cell, nsamp={O['nsamp']}")
    print("=" * 78)
    for name, D in (("A_posterior", A), ("B_sampling", B)):
        allv = np.concatenate([D[k] for k in D])
        cell_means = np.array([D[k].mean() for k in D])
        cell_sizes = np.array([len(D[k]) for k in D])
        # one-way random-effects decomposition
        grand = allv.mean()
        ss_between = sum(len(D[k]) * (D[k].mean() - grand) ** 2 for k in D)
        ss_within = sum(((D[k] - D[k].mean()) ** 2).sum() for k in D)
        df_b = len(D) - 1
        df_w = len(allv) - len(D)
        ms_b = ss_between / df_b
        ms_w = ss_within / df_w
        n0 = len(allv) / len(D)
        var_between = max(0.0, (ms_b - ms_w) / n0)
        icc = var_between / (var_between + ms_w) if (var_between + ms_w) > 0 else 0
        print(f"\n  {name}")
        print(f"    pooled over {len(allv)} draws: mean {grand:.4f}  sd {allv.std(ddof=1):.4f}")
        print(f"    cell means (n={len(D)}): mean {cell_means.mean():.4f}  "
              f"sd {cell_means.std(ddof=1):.4f}  min {cell_means.min():.4f} max {cell_means.max():.4f}")
        print(f"    within-cell sd (pooled): {np.sqrt(ms_w):.4f}")
        print(f"    between-cell variance component: {var_between:.6f} "
              f"(sd {np.sqrt(var_between):.4f});  ICC = {icc:.3f}")
        # cluster-level (correct) interval: t on the 18 cell means
        se = cell_means.std(ddof=1) / np.sqrt(len(cell_means))
        tcrit = stats.t.ppf(0.975, len(cell_means) - 1)
        print(f"    CLUSTER-level 95% CI on the mean of cell means: "
              f"{cell_means.mean():.4f} +/- {tcrit*se:.4f}  = "
              f"[{cell_means.mean()-tcrit*se:.4f}, {cell_means.mean()+tcrit*se:.4f}]")
        # naive interval that treats the 432 draws as independent
        se_naive = allv.std(ddof=1) / np.sqrt(len(allv))
        print(f"    NAIVE (draws-as-independent) 95% CI, z: "
              f"{grand:.4f} +/- {1.96*se_naive:.4f}  = "
              f"[{grand-1.96*se_naive:.4f}, {grand+1.96*se_naive:.4f}]")
        print(f"    effective n if draws were independent: {len(allv)}; "
              f"design-effect-adjusted: {len(allv)/(1+(n0-1)*icc):.1f}")
    print()


analyse("oracle_ci.json", "32^3", "(k,seed)")
analyse("oracle_ci_48.json", "48^3", "(k,seed)")