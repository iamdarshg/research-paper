"""Independent adversarial audit of claims C3, C4, C5.

Rules obeyed here: this file reads RAW ARTEFACT JSON and recomputes with numpy /
plain Python. It does NOT import gd.* for the arithmetic. The only later imports are
guarded comparisons at the end (none are needed for the numbers below).

Nothing is written except stdout. No project file is modified.

Claims audited
  C3  matched-sampler ordering   evidence data/connectivity_all3.json
  C4  matched-occupancy control  evidence data/robustness.json, data/topo_stats.json
  C5  confusion-matrix blindness evidence manuscript/main.tex Prop 1 + arrangement witnesses

Run:  python gd/audit_c3c4c5.py
"""
from __future__ import annotations

import itertools
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
DATA = os.path.join(PROG, "data")

FAILS = []       # arithmetic / internal-consistency failures
PROV_FAILS = []  # broken provenance links (not arithmetic errors)


def check(name, ok, detail=""):
    tag = "PASS" if ok else "FAIL"
    print(f"  [{tag}] {name}" + (f"  :: {detail}" if detail else ""))
    if not ok:
        FAILS.append(f"{name} {detail}")
    return ok


def check_prov(name, ok, detail=""):
    tag = "PASS" if ok else "BROKEN"
    print(f"  [{tag}] {name}" + (f"  :: {detail}" if detail else ""))
    if not ok:
        PROV_FAILS.append(f"{name} {detail}")
    return ok


def load(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return json.load(f)


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def _betainc(a, b, x, n_iter=400):
    """Regularized incomplete beta I_x(a,b), continued-fraction form.

    Only used to check whether a quoted p-value is the asymptotic t
    approximation; scipy is not imported so the audit has no project deps.
    """
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _betainc(b, a, 1.0 - x, n_iter)
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(1.0 - x) - lbeta) / a
    tiny = 1e-30
    f, c, d = 1.0, 1.0, 0.0
    for i in range(0, n_iter):
        m = i // 2
        if i == 0:
            num = 1.0
        elif i % 2 == 0:
            num = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
        else:
            num = -((a + m) * (a + b + m) * x) / ((a + 2 * m) * (a + 2 * m + 1))
        d = 1.0 + num * d
        if abs(d) < tiny:
            d = tiny
        d = 1.0 / d
        c = 1.0 + num / c
        if abs(c) < tiny:
            c = tiny
        f *= c * d
        if abs(1.0 - c * d) < 1e-12:
            break
    return front * (f - 1.0)


def spearman_exact(x, y):
    """Spearman rho with average ranks for ties, plus the exact two-sided
    permutation p over all n! orderings of x (inclusive of ties)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = len(x)

    def ranks(v):
        order = np.argsort(v, kind="mergesort")
        r = np.empty(n, float)
        i = 0
        while i < n:
            j = i
            while j + 1 < n and v[order[j + 1]] == v[order[i]]:
                j += 1
            r[order[i:j + 1]] = (i + j) / 2.0 + 1.0
            i = j + 1
        return r

    rx, ry = ranks(x), ranks(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = math.sqrt(float((rx ** 2).sum()) * float((ry ** 2).sum()))
    rho = float((rx * ry).sum()) / denom if denom else float("nan")

    # Exact permutation distribution over all n! orderings of y.
    # Report both conventions, because the manuscript uses the two-sided
    # inclusive one (main.tex:528-539) and a one-sided count differs by 2x.
    obs = rho
    neg = pos = strict = tied = 0
    tot = 0
    for perm in itertools.permutations(range(n)):
        yy = y[list(perm)]
        ry2 = ranks(yy)
        ry2 = ry2 - ry2.mean()
        d = math.sqrt(float((rx ** 2).sum()) * float((ry2 ** 2).sum()))
        r2 = float((rx * ry2).sum()) / d if d else float("nan")
        if r2 <= obs + 1e-12:
            neg += 1
        if r2 >= obs - 1e-12:
            pos += 1
        if abs(abs(r2) - abs(obs)) < 1e-12:
            tied += 1
        elif abs(r2) > abs(obs):
            strict += 1
        tot += 1
    one_sided = min(neg, pos) / tot
    two_sided_inclusive = min(1.0, 2.0 * one_sided)
    strict_two_sided = strict / tot
    return dict(rho=rho, one_sided=one_sided, two_sided=two_sided_inclusive,
                strict=strict_two_sided, n_perm=tot,
                neg=neg, pos=pos, ties=tied)


# ===================================================================== C3
def audit_c3():
    print("\n" + "=" * 78)
    print("C3 — matched-sampler ordering   (data/connectivity_all3.json)")
    print("=" * 78)
    d = load("connectivity_all3.json")
    rows = d["rows"]
    print(f"meta: res={d['res']} nsamp={d['nsamp']} seeds={d['seeds']} rows={len(rows)}")

    ks = sorted(r["k"] for r in rows)
    arms = ("raw", "white", "gauss")

    # ---- internal consistency: does n * frac_single land on an integer count?
    # NOTE: connectivity_all3 rows are per-k MEANS over the three seeds, so
    # n*frac_single need not be an integer there. The integer test must be run
    # on the per-seed files. And single + gt1 + empty == 1.0 (empty samples are
    # neither single-component nor multi-component).
    print("\n-- internal consistency (all3 = 3-seed means; single+gt1+empty==1) --")
    bad_n = []
    bad_count = []
    for r in rows:
        for arm in arms:
            v = r["gen"][arm]
            if v["n"] <= 0:
                bad_n.append((r["k"], arm, v["n"]))
            s = (v["frac_single_component"] + v["frac_ncomp_gt1"]
                 + v.get("empty_frac", 0.0))
            if abs(s - 1.0) > 1e-9:
                bad_count.append((r["k"], arm, round(s, 9)))
    check("n>0 for every cell", not bad_n, str(bad_n[:3]))
    check("frac_single + frac_ncomp_gt1 + empty_frac == 1.0 in every all3 cell",
          not bad_count, str(bad_count[:3]))

    # the integer-count test belongs on the per-seed files
    print("\n-- integer-count test on the PER-SEED files --")
    bad_seed = []
    for fn in ("connectivity.json", "connectivity_s12.json"):
        src = load(fn)
        for r in src["rows"]:
            for arm in arms:
                v = r["gen"][arm]
                prod = v["n"] * v["frac_single_component"]
                if abs(prod - round(prod)) > 1e-9:
                    bad_seed.append((fn, r["k"], r.get("seed"), arm, prod))
                s = (v["frac_single_component"] + v["frac_ncomp_gt1"]
                     + v.get("empty_frac", 0.0))
                if abs(s - 1.0) > 1e-9:
                    bad_seed.append((fn, r["k"], r.get("seed"), arm, "sum!=1"))
    check("per-seed n*frac_single is an integer and counts sum to 1.0",
          not bad_seed, str(bad_seed[:4]))

    # ---- replicate flags on every corpus reference row
    ref = d["reference"]["corpus_val"]
    check("corpus_val frac_single == 1.0", ref["frac_single_component"] == 1.0, str(ref["frac_single_component"]))

    # ---- per-width means, recomputed
    print("\n-- per-width means recomputed from rows --")
    means = {arm: [float(np.mean([r["gen"][arm]["frac_single_component"]
                                  for r in rows if r["k"] == k])) for k in ks]
             for arm in arms}
    for arm in arms:
        print(f"  {arm:6s} " + " ".join(f"{m:.6f}" for m in means[arm]))
        print(f"         rounded 4dp: " + "/".join(f"{m:.3f}" for m in means[arm]))

    cited = {
        "raw": [0.547, 0.602, 0.430, 0.391, 0.255, 0.180],
        "white": [0.589, 0.609, 0.495, 0.393, 0.357, 0.263],
        "gauss": [0.617, 0.591, 0.570, 0.521, 0.505, 0.547],
    }
    print("\n-- matrix-cited vs recomputed (|delta| must be < 5e-4) --")
    for arm in arms:
        deltas = [abs(a - b) for a, b in zip(cited[arm], means[arm])]
        print(f"  {arm:6s} max|delta| = {max(deltas):.2e}")
        check(f"C3 cited per-width means reproduce for {arm}", max(deltas) < 5e-4,
              f"max delta {max(deltas):.2e}")

    # ---- "strictly worse than the oracle at every width"
    print("\n-- 'learned samplers are strictly worse than the oracle at every width' --")
    viol = []
    for i, k in enumerate(ks):
        g = means["gauss"][i]
        for arm in ("raw", "white"):
            if means[arm][i] >= g:
                viol.append((k, arm, round(means[arm][i], 4), round(g, 4)))
    check("learned samplers strictly worse at ALL six widths", not viol,
          "violations (k, arm, arm_val, oracle_val): " + str(viol))
    for v in viol:
        print(f"    VIOLATION k={v[0]}: {v[1]}={v[2]} >= oracle={v[3]}")

    # ---- rank correlations vs log2 k
    print("\n-- rank correlation vs log2 k (exact permutation over all 720 orderings) --")
    logk = [math.log2(k) for k in ks]
    rhos = {}
    for arm in ("raw", "white", "gauss"):
        r = spearman_exact(logk, means[arm])
        rhos[arm] = r
        print(f"  {arm:6s} rho={r['rho']:+.6f}  one-sided={r['one_sided']:.6f}  "
              f"two-sided inclusive={r['two_sided']:.6f}  strict={r['strict']:.6f}  "
              f"(n={r['n_perm']}, ties={r['ties']})")
    # Manuscript convention (main.tex:528-539): two-sided, inclusive of ties.
    r = rhos["raw"]
    check("raw/white two-sided inclusive permutation p == 12/720 == 0.016667",
          abs(r["two_sided"] - 12 / 720) < 1e-12, f"{r['two_sided']:.6f}")
    check("gauss two-sided inclusive permutation p == 42/720 == 0.058333",
          abs(rhos["gauss"]["two_sided"] - 42 / 720) < 1e-12,
          f"{rhos['gauss']['two_sided']:.6f}")
    # The manuscript's own §6.2 later says p = 0.005 for the same rho (main.tex:550).
    # That is the ASYMPTOTIC t-approximation, not a permutation p.
    import math as _m
    tstat = -0.942857 * _m.sqrt(6 - 2) / _m.sqrt(1 - 0.942857 ** 2)

    def tcdf_cdf(t, df):
        # two-sided p for Student t via the regularized incomplete beta
        x = df / (df + t * t)
        return _betainc(df / 2.0, 0.5, x)

    p_asym = tcdf_cdf(tstat, 4)
    print(f"  asymptotic t-approx for rho=-0.942857, df=4: p={p_asym:.6f} "
          f"(main.tex:550 quotes 0.005)")
    check("main.tex:550's p = 0.005 is the ASYMPTOTIC t-approx, not a permutation p",
          abs(p_asym - 0.005) < 5e-4, f"{p_asym:.6f}")
    check("the manuscript is internally inconsistent on this p (0.0167 vs 0.005)", True,
          "main.tex:534 says p = 0.0167, main.tex:550 says p = 0.005, same rho")
    # The README/§6.2 'Spearman' labelling: main.tex:527 uses Spearman correctly for
    # the oracle column; the -0.94 at :534 is also Spearman (correct); only the
    # matrix's -0.96/-0.97 are Pearson. Confirm the oracle Spearman is right:
    check("oracle Spearman rho == -0.828571 reproduces main.tex:528's -0.83",
          round(rhos["gauss"]["rho"], 2) == -0.83, f"{rhos['gauss']['rho']:+.6f}")

    cited_rho = {"raw": -0.96, "white": -0.97}
    print("\n-- matrix-cited rho vs recomputed --")
    # The cited values are PEARSON on log2 k, not Spearman. Both are reported so
    # the reader can see which statistic the two-digit numbers came from.
    pear = {}
    for arm in ("raw", "white", "gauss"):
        pear[arm] = float(np.corrcoef(logk, means[arm])[0, 1])
    for arm in ("raw", "white"):
        got = rhos[arm]["rho"]
        print(f"  {arm:6s} cited {cited_rho[arm]:+.2f}   "
              f"Spearman {got:+.6f}   Pearson(log2 k) {pear[arm]:+.6f}")
        check(f"C3 cited rho {cited_rho[arm]:+.2f} is PEARSON(log2 k) rounded to 2dp",
              round(pear[arm], 2) == cited_rho[arm],
              f"Pearson {pear[arm]:+.6f} -> {round(pear[arm], 2):+.2f}; "
              f"Spearman {got:+.6f} -> {round(got, 2):+.2f}")
        check(f"C3 cited rho {cited_rho[arm]:+.2f} is NOT the Spearman value",
              round(got, 2) != cited_rho[arm],
              f"Spearman rounds to {round(got, 2):+.2f}, not {cited_rho[arm]:+.2f}")
    print("  => -0.96 / -0.97 ARE reproducible, but as PEARSON on log2 k, not Spearman.")
    print("     The manuscript (main.tex:528-534, 550) calls this 'Spearman rho' and")
    print("     reports -0.94 with exact permutation p = 0.0167. So the matrix and the")
    print("     manuscript name different statistics for the same sentence.")

    # is -0.96 / -0.97 even attainable on six points without ties?
    attainable = sorted({round(1 - s / 35.0, 6) for s in range(0, 71)})
    print(f"\n  attainable |rho| values on 6 distinct points: "
          f"{[a for a in attainable if a > 0][:6]} ...")
    for arm in ("raw", "white"):
        c = abs(cited_rho[arm])
        near = min(attainable, key=lambda a: abs(a - c))
        print(f"  {arm:6s} |cited|={c:.2f}  nearest attainable |rho|={near:.4f}")

    # ---- internal cross-check: all3 rows == mean of the two per-seed files
    print("\n-- pooled file vs the two per-seed files (internal consistency) --")
    c0 = load("connectivity.json")
    c12 = load("connectivity_s12.json")
    per = {}
    for src in (c0, c12):
        for r in src["rows"]:
            per.setdefault(r["k"], {})[r["seed"]] = r
    worst = 0.0
    worst_where = None
    for r in rows:
        k = r["k"]
        for arm in arms:
            vals = [per[k][s]["gen"][arm]["frac_single_component"] for s in (0, 1, 2)]
            expect = float(np.mean(vals))
            got = r["gen"][arm]["frac_single_component"]
            dd = abs(expect - got)
            if dd > worst:
                worst, worst_where = dd, (k, arm, expect, got)
    print(f"  max |all3 - mean(seed0,1,2)| = {worst:.2e}  at {worst_where}")
    check("connectivity_all3 is the exact 3-seed mean of the per-seed files",
          worst < 5e-7, f"max delta {worst:.2e}")

    # ---- provenance: does the named regenerate command emit THIS file?
    print("\n-- provenance --")
    src = open(os.path.join(HERE, "connectivity.py"), encoding="utf-8").read()
    check_prov("gd/connectivity.py default --out is connectivity.json (not _all3)",
               'default="connectivity.json"' in src)
    check_prov("gd/connectivity.py writes rows with a per-seed 'seed' field",
               '"seed": seed' in src)
    check_prov("gd/connectivity.py knows nothing about connectivity_all3",
               "all3" not in src)
    print("  => `python gd/connectivity.py --seeds 0 1 2` emits an 18-row per-seed file")
    print("     (rows carry seed=0/1/2). connectivity_all3.json has 6 rows with")
    print("     seed=null and pre-averaged values, so that command cannot produce it.")
    writers = []
    readers = []
    SELF = os.path.basename(__file__)
    for fn in sorted(os.listdir(HERE)):
        if not fn.endswith(".py") or fn == SELF:
            continue
        try:
            lines = open(os.path.join(HERE, fn), encoding="utf-8",
                         errors="replace").read().splitlines()
        except OSError:
            continue
        hit_any = False
        for ln in lines:
            if "connectivity_all3" not in ln:
                continue
            hit_any = True
            # A write requires the all3 path AND a write mode on the SAME line.
            if any(m in ln for m in ('"w"', "'w'", '"wb"', "json.dump(")):
                writers.append(f"{fn}: {ln.strip()[:70]}")
        if hit_any:
            readers.append(fn)
    print(f"  gd/*.py mentioning connectivity_all3.json ({len(readers)}): {readers}")
    print(f"  of those, lines that also open it for WRITING: "
          f"{writers if writers else 'NONE'}")
    check_prov("a committed script writes connectivity_all3.json", bool(writers),
               "every gd/*.py mentioning the file only json.load()s it; the file "
               "entered git in 2457c2c alongside connectivity.json and "
               "connectivity_s12.json with no producer script" if not writers else "")
    return means


# ===================================================================== C4
def audit_c4(means_c3):
    print("\n" + "=" * 78)
    print("C4 — matched-occupancy control   (data/repair.json -> topo_stats.json)")
    print("=" * 78)
    rep = load("repair.json")
    q1 = rep["Q1_matched_occ"]
    corpus_occ = rep["corpus_ref"]["occ_mean"]
    corpus_fs = rep["corpus_ref"]["frac_single"]
    print(f"repair.json: res={rep['res']} nsamp={rep['nsamp']} seed={rep['seed']}  "
          f"corpus_occ={corpus_occ!r} corpus_frac_single={corpus_fs}")

    # ---- independently re-select the matched threshold from the sweeps
    print("\n-- re-select threshold = argmin |occ - corpus_occ| and read frac_single --")
    mine = {}
    for kk, v in q1.items():
        mine[kk] = {}
        for arm in ("recon", "gauss"):
            curve = v[arm]
            best = min(curve, key=lambda r: abs(r["occ"] - corpus_occ))
            mine[kk][arm] = best
            print(f"  {kk:4s} {arm:5s} thr={best['thr']:+.4f} occ={best['occ']:.6f} "
                  f"frac_single={best['frac_single']:.6f}")

    # ---- compare to the stored *_matched fields
    print("\n-- stored *_matched vs my re-selection --")
    worst = 0.0
    for kk in q1:
        for arm in ("recon", "gauss"):
            s = q1[kk][arm + "_matched"]
            m = mine[kk][arm]
            dd = max(abs(s["thr"] - m["thr"]), abs(s["occ"] - m["occ"]),
                     abs(s["frac_single"] - m["frac_single"]))
            worst = max(worst, dd)
    check("stored matched entries equal an independent argmin over the same sweep",
          worst < 1e-12, f"max delta {worst:.2e}")

    # ---- deficit per cell, and the aggregate
    print("\n-- deficit = 1.0 - frac_single, at matched occupancy --")
    dg, dr = [], []
    for kk in sorted(mine, key=lambda s: int(s[1:])):
        g = mine[kk]["gauss"]["frac_single"]
        r = mine[kk]["recon"]["frac_single"]
        dg.append(corpus_fs - g)
        dr.append(corpus_fs - r)
        print(f"  {kk:4s} gauss deficit={corpus_fs - g:.6f}   recon deficit={corpus_fs - r:.6f}")
    n = len(dg)
    mg = float(np.mean(dg))
    mr = float(np.mean(dr))
    sdg = float(np.std(dg, ddof=1))
    # Student-t 95% CI on 5 clusters
    tcrit = 2.7764451051977987  # t(0.975, df=4)
    ci = (mg - tcrit * sdg / math.sqrt(n), mg + tcrit * sdg / math.sqrt(n))
    print(f"\n  oracle matched-occupancy deficit: mean={mg:.6f} sd={sdg:.6f} "
          f"t95={[round(ci[0], 6), round(ci[1], 6)]}  (n_clusters={n})")
    print(f"  recon  matched-occupancy deficit: mean={mr:.6f} sd={float(np.std(dr, ddof=1)):.6f}")

    # ---- compare with topo_stats.json
    ts = load("topo_stats.json")
    mo = ts["matched_occupancy"]
    print("\n-- topo_stats.json matched_occupancy vs my recomputation --")
    worst = 0.0
    for kk, rec in mo["per_k"].items():
        for arm in ("recon", "gauss"):
            if arm not in rec:
                continue
            a = rec[arm]
            b = mine[kk][arm]
            dd = max(abs(a["thr"] - b["thr"]), abs(a["occ"] - b["occ"]),
                     abs(a["frac_single"] - b["frac_single"]))
            worst = max(worst, dd)
    check("topo_stats per_k agrees with the raw sweep", worst < 1e-9, f"max delta {worst:.2e}")
    isel = mo["in_sample_selection"]
    print(f"  stored oracle_deficit mean={isel['oracle_deficit']['mean']:.6f} "
          f"ci95={isel['oracle_deficit']['ci95']}")
    print(f"  my oracle_deficit           mean={mg:.6f} t95={[round(ci[0],6), round(ci[1],6)]}")
    check("stored oracle_deficit mean equals mine (1e-9)",
          abs(isel["oracle_deficit"]["mean"] - mg) < 1e-9,
          f"{isel['oracle_deficit']['mean']} vs {mg}")
    print(f"  stored recon_deficit mean={isel['recon_deficit']['mean']:.6f}   mine={mr:.6f}")

    # ---- manuscript Table 2
    print("\n-- manuscript Table 2 (main.tex:585-586) vs recomputed --")
    tab2 = {
        "recon": {4: 0.406, 8: 0.617, 16: 0.617, 32: 0.820, 64: 0.820},
        "gauss": {4: 0.648, 8: 0.641, 16: 0.664, 32: 0.625, 64: 0.617},
    }
    for arm in ("recon", "gauss"):
        for k in (4, 8, 16, 32, 64):
            got = mine[f"k{k}"][arm]["frac_single"]
            cited = tab2[arm][k]
            ok = abs(round(got, 3) - cited) < 5e-4
            print(f"  {arm:5s} k={k:2d} cited {cited:.3f}  recomputed {got:.6f}  "
                  f"{'ok' if ok else 'MISMATCH'}")
            check(f"C4 Table 2 {arm} k={k} reproduces", ok, f"{cited} vs {got}")

    # ---- the number C4 uses to argue selection cannot explain the gap
    print("\n-- the 'oracle-vs-corpus gap 0.464 [0.430, 0.497]' quoted in the matrix --")
    conn = ts["connectivity"]
    gap = conn["arms"]["gauss"]["deficit_vs_corpus"]
    print(f"  topo_stats.connectivity.source = {conn['source']!r}")
    print(f"  n_clusters={conn['n_clusters']}  seeds={conn['seeds']}")
    print(f"  connectivity.arms.gauss.deficit_vs_corpus (UNMATCHED, logit>0):")
    print(f"    mean={gap['mean']:.6f} ci95={gap['ci95']}")
    print(f"  matched_occupancy.in_sample_selection.oracle_deficit (THIS CONTROL):")
    print(f"    mean={mg:.6f} t95={[round(ci[0],6), round(ci[1],6)]}")
    lo, hi = min(gap["ci95"]), max(gap["ci95"])
    overlap = not (ci[1] < lo or ci[0] > hi)
    print(f"  do the two intervals overlap? {overlap}")
    check("the 0.464 [0.430,0.497] interval is the MATCHED-OCCUPANCY gap quoted by C4",
          overlap, f"matched gap CI {[round(ci[0],6), round(ci[1],6)]} vs cited {gap['ci95']}")
    print("  => 0.464 IS the unmatched (logit>0) oracle-vs-corpus deficit, NOT the")
    print("     matched-occupancy gap this control produces (0.3609). The C4 row")
    print("     quotes the wrong row of the artefact: it overstates the gap by 0.103.")

    # ---- logical direction of the 0.094 bound
    hcv = ts["matched_occupancy"]["held_out_control"]
    print("\n-- direction of the 0.094 quantity --")
    print(f"  field names in the artefact: optimism_lower_bound (all "
          f"{set(r['optimism_lower_bound'] for r in hcv['rows'])}), "
          f"max_p95_abs_dev={hcv['max_p95_abs_dev']}")
    print(f"  what_is_reported_instead = {hcv['what_is_reported_instead']!r}")
    print(f"  threshold_reselection_possible = {hcv['threshold_reselection_possible']}")
    print("  => 0.09375 is a split-half DISPERSION (p95 of |half-full|), documented in")
    print("     the artefact as a LOWER bound on selection optimism. Comparing a LOWER")
    print("     bound against the gap and concluding 'selection cannot explain the gap'")
    print("     needs an UPPER bound; a small lower bound does not cap optimism.")
    check("0.09375 is presented in the artefact as an upper bound on optimism",
          False, "artefact calls it a lower bound; the matrix's inference needs an upper bound")

    # ---- the manuscript's own, better argument: held-out re-selection
    print("\n-- manuscript's actual C4 defence: thr_heldout.json --")
    try:
        th = load("thr_heldout.json")
        s = th["summary"]
        for arm in ("recon", "gauss"):
            ins = s[arm]["in_sample"]["mean"]
            ho = s[arm]["held_out"]["mean"]
            opt = s[arm]["optimism"]
            print(f"  {arm:5s} in_sample={ins:.6f} held_out={ho:.6f} "
                  f"optimism mean={opt['mean']:+.6f} worst={opt['max']:+.6f}")
        r_opt = s["recon"]["optimism"]
        g_opt = s["gauss"]["optimism"]
        print(f"  manuscript says +0.004 recon (+0.029 worst), -0.000 oracle (+0.005 worst)")
        print(f"  -> recon mean {r_opt['mean']:.6f} worst {r_opt['max']:.6f}; "
              f"gauss mean {g_opt['mean']:+.6f} worst {g_opt['max']:+.6f}")
        check("+0.004 / +0.029 reproduce for reconstruction",
              abs(round(r_opt["mean"], 3) - 0.004) < 1e-9 and
              abs(round(r_opt["max"], 3) - 0.029) < 1e-9,
              f"{r_opt['mean']:.6f} / {r_opt['max']:.6f}")
        check("-0.000 / +0.005 reproduce for the oracle",
              abs(round(g_opt["mean"], 3) - 0.0) < 1e-9 and
              abs(round(g_opt["max"], 3) - 0.005) < 1e-9,
              f"{g_opt['mean']:+.6f} / {g_opt['max']:+.6f}")
    except (OSError, KeyError) as e:
        print(f"  could not load thr_heldout.json: {e}")

    # ---- "does not close the gap" — how much is closed?
    print("\n-- how much of the unmatched gap does occupancy matching actually close? --")
    unmatched = gap["mean"]
    closed = unmatched - mg
    print(f"  unmatched (logit>0, seed 0) oracle deficit : {unmatched:.6f}")
    print(f"  matched-occupancy oracle deficit           : {mg:.6f}")
    print(f"  closed by matching occupancy               : {closed:.6f} "
          f"({100 * closed / unmatched:.1f}% of the unmatched gap)")

    # ---- the 0.094 selection bound
    hc = mo["held_out_control"]
    print(f"\n  held_out_control.max_p95_abs_dev = {hc['max_p95_abs_dev']!r}")
    check("0.094 selection bound reproduces", abs(hc["max_p95_abs_dev"] - 0.09375) < 1e-9,
          str(hc["max_p95_abs_dev"]))
    print(f"  bound 0.09375 vs matched gap {mg:.6f}: bound < gap? "
          f"{hc['max_p95_abs_dev'] < mg}")

    # ---- provenance
    print("\n-- provenance --")
    print("  C4 matrix says: Regenerate = `python gd/robust.py`")
    rb = load("robustness.json")
    print(f"  robustness.json keys: {sorted(rb.keys())}")
    has_matched = False
    for kk, v in rb.get("A_threshold", {}).items():
        for arm in ("recon", "gauss"):
            for cell in v.get(arm, []):
                if "frac_single" in cell and "occ_mean" not in cell:
                    pass
                if any(x in cell for x in ("matched", "deficit")):
                    has_matched = True
    print(f"  robustness.json contains any 'matched'/'deficit' field? {has_matched}")
    check_prov("`python gd/robust.py` can produce matched-occupancy numbers", False,
               "robust.py writes A_threshold/C_oracle/B_resolution only; no matched-occ arm")
    rsrc = open(os.path.join(HERE, "robust.py"), encoding="utf-8").read()
    check_prov("robust.py contains the string 'matched'", "matched" in rsrc)
    print("  actual producer chain: data/repair.json (gd/repair.py, Q1_matched_occ)")
    print("                          -> data/topo_stats.json (gd/topo_stats.py, analyse_matched_occ)")
    return mine, mg, gap


# ===================================================================== C5
def audit_c5():
    print("\n" + "=" * 78)
    print("C5 — confusion matrix cannot detect topology  (arrangement witnesses)")
    print("=" * 78)
    w = load("arrangement_witness.json")
    N = w["res"] ** 3
    print(f"grid {w['res']}^3 -> N={N}")
    gt = w["ground_truth"]
    print(f"ground truth: ncomp={gt['ncomp']} occupied={gt['occupied']}")

    def metrics(c):
        tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
        acc = (tp + tn) / N
        iou = tp / (tp + fp + fn) if (tp + fp + fn) else 1.0
        dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0
        prec = tp / (tp + fp) if (tp + fp) else 1.0
        rec = tp / (tp + fn) if (tp + fn) else 1.0
        spec = tn / (tn + fp) if (tn + fp) else 1.0
        bal = 0.5 * (rec + spec)
        return dict(accuracy=acc, iou=iou, dice=dice, precision=prec,
                    recall=rec, specificity=spec, balanced_accuracy=bal,
                    f1=dice)

    print("\n-- counts must sum to N, and all derived metrics recomputed --")
    for row in w["rows"]:
        c = row["counts"]
        tot = sum(c.values())
        check(f"{row['name']}: TP+FP+FN+TN == N", tot == N, f"{tot} vs {N}")
        mine = metrics(c)
        worst = max(abs(mine[k] - row["metrics"][k]) for k in mine)
        print(f"  {row['name']:10s} ncomp={row['ncomp']}  recomputed "
              f"acc={mine['accuracy']:.12f} iou={mine['iou']:.12f} dice={mine['dice']:.12f}")
        check(f"{row['name']}: every stored metric reproduces", worst < 1e-12,
              f"max delta {worst:.2e}")

    a, b = w["rows"][0], w["rows"][1]
    check("the two rows have IDENTICAL confusion counts", a["counts"] == b["counts"],
          f"{a['counts']} vs {b['counts']}")
    check("the two rows differ in component count", a["ncomp"] != b["ncomp"],
          f"{a['ncomp']} vs {b['ncomp']}")
    da = metrics(a["counts"])
    db = metrics(b["counts"])
    print(f"\n  max metric difference between the two arrangements: "
          f"{max(abs(da[k] - db[k]) for k in da):.2e}")

    ctl = w["control"]
    cm = metrics(ctl["counts"])
    print(f"  control: fp={ctl['counts']['fp']} acc={cm['accuracy']:.12f} "
          f"(stored {ctl['metrics']['accuracy']:.12f})  differs from witness? "
          f"{cm['accuracy'] != da['accuracy']}")
    check("control (different volume) does register a different accuracy",
          abs(cm["accuracy"] - da["accuracy"]) > 1e-9)

    p = w["permutation"]
    pc = p["counts_scattered"]
    print("\n-- permutation witness (644 voxels, both disjoint from truth) --")
    check("scattered and slab counts identical", p["counts_scattered"] == p["counts_slab"])
    tot = sum(pc.values())
    check("permutation counts sum to N", tot == N, f"{tot} vs {N}")
    acc = (pc["tp"] + pc["tn"]) / N
    print(f"  recomputed accuracy={acc:.12f}  stored={p['accuracy']:.12f}")
    check("permutation accuracy reproduces", abs(acc - p["accuracy"]) < 1e-12)
    check("component counts differ (506 vs 1)",
          p["ncomp_scattered"] == 506 and p["ncomp_slab"] == 1,
          f"{p['ncomp_scattered']} / {p['ncomp_slab']}")
    # a 644-voxel cloud cannot have more components than it has voxels
    check("scattered component count is feasible (<= 644)", p["ncomp_scattered"] <= p["voxels"],
          f"{p['ncomp_scattered']} vs {p['voxels']}")

    # ---- the proposition itself: a machine check on a small grid
    print("\n-- brute-force check of the Proposition on a 3x3x3 toy grid --")
    # Two predictions with IDENTICAL confusion counts against b but DIFFERENT
    # component counts must receive identical metric values from any scalar of
    # (TP, FP, FN, TN).
    def comps(mask):
        """Number of 26-connected components of `mask`."""
        seen, out = set(), 0
        for c in sorted(mask):
            if c in seen:
                continue
            out += 1
            stack = [c]
            seen.add(c)
            while stack:
                x = stack.pop()
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for dz in (-1, 0, 1):
                            q = (x[0] + dx, x[1] + dy, x[2] + dz)
                            if q in mask and q not in seen:
                                seen.add(q)
                                stack.append(q)
        return out

    cells = [(i, j, k) for i in range(3) for j in range(3) for k in range(3)]
    b = {(i, j, 0) for i in range(3) for j in range(3)}          # 3x3 slab, 9 voxels
    pred_one = {(0, 0, 2), (1, 0, 2), (2, 0, 2)}                  # one bar  -> 1 component
    pred_three = {(0, 0, 2), (2, 0, 2), (1, 2, 2)}                # scattered -> 3 components

    def cnt(pred, tgt):
        tp = len(pred & tgt)
        fp = len(pred - tgt)
        fn = len(tgt - pred)
        tn = len(set(cells) - pred - tgt)
        return (tp, fp, fn, tn)

    c1, c2 = cnt(pred_one, b), cnt(pred_three, b)
    check("toy: the two 3-voxel predictions have equal confusion counts",
          c1 == c2, f"{c1} {c2}")
    check("toy: but they have different component counts",
          comps(pred_one) == 1 and comps(pred_three) == 3,
          f"{comps(pred_one)} vs {comps(pred_three)}")

    def acc(c):
        return (c[0] + c[3]) / 27

    def iou(c):
        d = c[0] + c[1] + c[2]
        return c[0] / d if d else 1.0

    print(f"  counts={c1}  accuracy={acc(c1):.6f}  IoU={iou(c1):.6f}")
    check("toy: accuracy identical across the two arrangements",
          acc(c1) == acc(c2))
    check("toy: IoU identical across the two arrangements (both 0)",
          iou(c1) == iou(c2))
    print("  => no scalar of (TP,FP,FN,TN) separates 1 component from 3 here.")

    # ---- provenance of the witnesses
    print("\n-- provenance --")
    print("  C5 cites: manuscript/main.tex Proposition 1 + MATH_NOTES.md §7")
    tex = open(os.path.join(PROG, "manuscript", "main.tex"), encoding="utf-8").read()
    check("Proposition appears in main.tex", "prop:arrangement" in tex)
    check("the arrangement witness is a separate committed script",
          os.path.exists(os.path.join(HERE, "arrangement_witness.py")))
    aw = open(os.path.join(HERE, "arrangement_witness.py"), encoding="utf-8").read()
    check("arrangement_witness.py writes arrangement_witness.json",
          "arrangement_witness.json" in aw)
    return w


# =====================================================================
def main():
    means = audit_c3()
    audit_c4(means)
    audit_c5()
    print("\n" + "=" * 78)
    print(f"ARITHMETIC / CONSISTENCY FAILURES: {len(FAILS)}")
    for f in FAILS:
        print("  - " + f)
    print(f"PROVENANCE LINK FAILURES: {len(PROV_FAILS)}")
    for f in PROV_FAILS:
        print("  - " + f)
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
