r"""Stage A analysis: pre-registered adjudication of the identifiability-gap thesis.

Implements research_programme/ANALYSIS_PLAN.md, which was signed before any
result existed. Every threshold below is transcribed from that plan; none is
chosen from the data. If this file and the plan disagree, the plan wins and the
code is wrong.

Inputs   : data/stage_a_full.jsonl   (one JSON object per line; three record kinds)
Outputs  : data/analysis_results.json
           data/analysis_tables/*.tex   (booktabs, no \usepackage)
           stdout: per-falsifier verdict WITH the numbers that produced it

Design constraints that the code enforces rather than hopes for:
  * the independent unit is the (k, seed) CONFIGURATION, not the generated sample;
  * predictors are cluster-level constants, so no observation-level fixed-effects
    regression on them is performed (it would be singular);
  * a missing column is an error naming the record, never a silent default;
  * a partial JSONL produces a partial, honest report, not a crash and not a
    fabricated full table;
  * only the five pre-registered verdict strings may be emitted, and each
    falsifier carries its status vocabulary defined in the plan.

Run:  python -m gd.analyze --selftest        (synthetic, known truth)
      python -m gd.analyze                   (real sweep)
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import tempfile
import time
from dataclasses import dataclass, field

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
DATA = os.path.join(PROG, "data")

PLAN_VERSION = "1.0 (signed 2026-11-28, before results)"

# ---------------------------------------------------------------------------
# Pre-registered constants. Transcribed from ANALYSIS_PLAN.md. Do not tune.
# ---------------------------------------------------------------------------
G_FLOOR = 1.0                       # logit units; §3.1
G_FLOOR_GRID = (0.25, 0.5, 1.0, 2.0, 4.0)   # §9.1 sensitivity
D_M_TRIPLE = (3.1419829974679803, 5.932219303074105, 19.0)  # §3.4 central, PR, PCA99
D_M_CENTRAL = D_M_TRIPLE[0]
CANONICAL_K = (2, 4, 8, 16, 32, 64)
PRIMARY_SAMPLER = "white"           # §2.3
REPLICATION_SAMPLER = "raw"
ORACLE_SAMPLER = "gauss"
FLOOR_SAMPLER = "mean"
TRUNC_ON = 64
TRUNC_RS = (4, 8, 16, 32)
DELTA_WIN = 0.10                    # §5.4
DELTA_F2 = 0.05                     # §5.5
FOLD_WIN = 5                        # of 6
RHO_MIN = 0.30                      # §6 F1
F3_RATIO = 0.50                     # §6 F3
F3_FLOOR_C = 0.10                   # §6 F3 degenerate guard
N_BOOT = 2000
BOOT_SEED = 20261128
FWER_ALPHA = 0.05
MIN_K_LEVELS = 4        # plan §10: below this every verdict is NOT ADJUDICABLE
MIN_CLUSTERS = 6        # plan §10: below this correlations are not computed
# C is a probability-scale quantity averaged over n=128 samples per population.
# Near p~0 the binomial standard error of static_frac is sqrt(p(1-p)/128) ~ 0.006,
# so two populations whose C differs by less than ~0.01 are indistinguishable at
# the population level. If C's own spread across clusters is below that, no
# association can be estimated and the outcome is NOT INTERPRETABLE.
OUTCOME_MIN_SD = 0.01

SAMPLERS = (FLOOR_SAMPLER, ORACLE_SAMPLER, REPLICATION_SAMPLER, PRIMARY_SAMPLER)
TRUNC_SAMPLERS = tuple("trunc%d" % r for r in TRUNC_RS)

VERDICTS = ("CONFIRMED", "FALSIFIED", "INCONCLUSIVE", "NOT ADJUDICABLE",
            "NOT INTERPRETABLE")
FSTATUS = ("FIRES", "DOES_NOT_FIRE", "INCONCLUSIVE", "NOT_ADJUDICABLE",
           "NOT_INTERPRETABLE")

POP_REQUIRED = [
    "tag", "k", "seed", "sampler", "n",
    "distinct_frac", "static_frac", "mean_pair_iou", "frac_pairs_iou_gt_098",
    "occ_mean", "occ_cv", "arms_entropy", "memorised_frac",
    "nn_val_iou_mean", "frac_nn_val_gt_095",
]
POP_OPTIONAL = [
    "distinct_arrays", "p95_pair_iou", "occ_std", "ncomp_mean",
    "frac_single_component", "solidity_mean", "flatness_mean",
    "nn_train_iou_mean", "frac_nn_train_gt_095", "arms_hist",
]
SPEC_REQUIRED = ["eigvals", "sigma", "j_rms", "gain", "participation_ratio",
                 "n_for_90pct", "top1_share"]
VAE_REQUIRED = ["tag", "k", "seed", "res", "beta",
                "recon_iou_mean", "recon_acc_mean", "latent_spectrum"]


class AnalysisError(RuntimeError):
    """Raised for any malformed input. Never caught to substitute a default."""


# ---------------------------------------------------------------------------
# Loading and validation
# ---------------------------------------------------------------------------
@dataclass
class Dataset:
    pops: dict = field(default_factory=dict)        # (k,seed,sampler) -> rec
    vaes: dict = field(default_factory=dict)        # (k,seed) -> rec
    truncs: list = field(default_factory=list)      # trunc_summary records
    grammar: list = field(default_factory=list)     # Stage B grammar-arm records
    n_lines: int = 0
    n_bad: int = 0
    skipped: list = field(default_factory=list)

    @property
    def clusters(self):
        return sorted(set(self.vaes) | {(k, s) for (k, s, _m) in self.pops})

    @property
    def k_levels(self):
        return sorted({k for (k, _s) in self.clusters})

    @property
    def seeds(self):
        return sorted({s for (_k, s) in self.clusters})


def _need(rec, keys, kind, where):
    miss = [k for k in keys if k not in rec]
    if miss:
        raise AnalysisError(
            f"record {where}: kind={kind!r} tag={rec.get('tag')!r} is missing "
            f"required key(s) {miss}. The pre-registered analysis will not "
            f"substitute a default for these. Fix the producer (gd/stage_a.py) "
            f"or exclude the record deliberately.")


def _finite(x, what, where):
    if not isinstance(x, (int, float)) or not math.isfinite(float(x)):
        raise AnalysisError(f"record {where}: {what}={x!r} is not a finite number")
    return float(x)


def _validate_spectrum(spec, k, where):
    _need(spec, SPEC_REQUIRED, "latent_spectrum", where)
    for key in ("eigvals", "sigma", "j_rms", "gain"):
        v = spec[key]
        if not isinstance(v, list):
            raise AnalysisError(f"record {where}: latent_spectrum.{key} is not a list")
        if len(v) != k:
            raise AnalysisError(
                f"record {where}: latent_spectrum.{key} has length {len(v)} but "
                f"k={k}. The spectrum must be per-latent-dimension.")
        arr = np.asarray(v, dtype=float)
        if not np.all(np.isfinite(arr)):
            raise AnalysisError(f"record {where}: latent_spectrum.{key} has non-finite entries")
    lam = np.asarray(spec["eigvals"], float)
    if np.any(lam < -1e-12):
        raise AnalysisError(f"record {where}: negative eigenvalue in spectrum")
    if np.any(np.diff(lam) > 1e-9):
        raise AnalysisError(f"record {where}: eigvals are not non-increasing")
    sig = np.asarray(spec["sigma"], float)
    # stage_a stores sigma = sqrt(eigvals) both clamped at 0
    if not np.allclose(sig, np.sqrt(np.clip(lam, 0, None)), rtol=1e-4, atol=1e-6):
        raise AnalysisError(f"record {where}: sigma != sqrt(eigvals)")
    gain = np.asarray(spec["gain"], float)
    j = np.asarray(spec["j_rms"], float)
    if not np.allclose(gain, sig * j, rtol=1e-5, atol=1e-8):
        raise AnalysisError(f"record {where}: gain != sigma*j_rms")
    return lam, sig, j, gain


def load(path):
    ds = Dataset()
    if not os.path.exists(path):
        raise AnalysisError(f"input not found: {path}")
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            ds.n_lines += 1
            try:
                rec = json.loads(line)
            except Exception as e:
                ds.n_bad += 1
                ds.skipped.append((i, f"unparseable JSON: {e}"))
                continue
            kind = rec.get("kind")
            where = f"line {i} (tag={rec.get('tag')!r})"
            if kind == "trunc_summary":
                try:
                    _need(rec, ["tag", "k", "seed", "trunc_r", "latent_spectrum"],
                          kind, where)
                    ds.truncs.append(rec)
                except AnalysisError as e:
                    ds.n_bad += 1
                    ds.skipped.append((i, str(e)))
                continue
            # ---- Stage B grammar arm (from data/stage_b.jsonl). Schema differs:
            # k is the literal string "grammar" and the metrics are nested.
            if str(rec.get("sampler")) == "grammar" or str(rec.get("k")) == "grammar":
                try:
                    if "metrics" not in rec:
                        raise AnalysisError(f"record {where}: grammar record has no 'metrics' key")
                    met = rec["metrics"]
                    _need(met, POP_REQUIRED[4:], "grammar-population", where)
                    out = dict(met)
                    out.update({"tag": rec.get("tag"), "sampler": "grammar",
                                "seed": int(rec.get("seed", 0)),
                                "dim": rec.get("dim")})
                    out.update({c: _finite(met[c], c, where) for c in POP_REQUIRED[4:]})
                    ds.grammar.append(out)
                except AnalysisError as e:
                    ds.n_bad += 1
                    ds.skipped.append((i, str(e)))
                continue
            if kind is not None and kind != "vae_summary":
                ds.n_bad += 1
                ds.skipped.append((i, f"unknown kind={kind!r}"))
                continue
            if kind == "vae_summary":
                try:
                    _need(rec, VAE_REQUIRED, kind, where)
                    k = int(rec["k"]); s = int(rec["seed"])
                    _validate_spectrum(rec["latent_spectrum"], k, where)
                    if "latent_spectrum_val" in rec and rec["latent_spectrum_val"]:
                        _validate_spectrum(rec["latent_spectrum_val"], k, where + " [val]")
                    ds.vaes[(k, s)] = rec
                except AnalysisError as e:
                    ds.n_bad += 1
                    ds.skipped.append((i, str(e)))
                continue
            # population record
            try:
                _need(rec, POP_REQUIRED, "population", where)
                key = (int(rec["k"]), int(rec["seed"]), str(rec["sampler"]))
                vals = {c: _finite(rec[c], c, where) for c in POP_REQUIRED[4:]}
                out = dict(rec)
                out.update(vals)
                ds.pops[key] = out
            except AnalysisError as e:
                ds.n_bad += 1
                ds.skipped.append((i, str(e)))
    return ds


# ---------------------------------------------------------------------------
# Outcomes (plan §2)
# ---------------------------------------------------------------------------
def outcomes(rec):
    """Return the primary outcome C and the named secondaries for one population."""
    st = rec["static_frac"]
    pr = rec["frac_pairs_iou_gt_098"]
    o = {
        "C": 0.5 * st + 0.5 * pr,
        "S_stat": st,
        "S_pair": pr,
        "S_dup": 1.0 - rec["distinct_frac"],
        "S_iou": rec["mean_pair_iou"],
        "S_mem": rec["memorised_frac"],
        "n": rec["n"],
        "occ_mean": rec["occ_mean"],
        "occ_cv": rec["occ_cv"],
        "nn_val_iou_mean": rec["nn_val_iou_mean"],
        "frac_nn_val_gt_095": rec["frac_nn_val_gt_095"],
    }
    hist = rec.get("arms_hist") or {}
    if sum(hist.values()) > 0:
        p = np.asarray([c for c in hist.values() if c > 0], float)
        p = p / p.sum()
        H = float(-(p * np.log(p)).sum())
        o["S_mode"] = 1.0 - H / math.log(len(p)) if len(p) > 1 else 1.0
    else:
        o["S_mode"] = None          # not computable; reported as null, never 0
    return o


# ---------------------------------------------------------------------------
# Diagnostics (plan §3) — computed from the trained VAE alone, no samples
# ---------------------------------------------------------------------------
def _rig(lam, gain, gfloor):
    tot = float(lam.sum())
    if tot <= 0:
        return float("nan")
    return float(lam[gain < gfloor].sum() / tot)


def _nsr_prefix(lam, gain, gfloor):
    """Plan §3.3 variant (b): contiguous leading block that stays above gfloor."""
    rstar = 0
    for i in range(len(gain)):
        if gain[i] >= gfloor:
            rstar = i + 1
        else:
            break
    tot = float(lam.sum())
    if tot <= 0:
        return float("nan")
    return float(lam[rstar:].sum() / tot), rstar


def diagnostics(vae_rec, gfloor=G_FLOOR, d_m=D_M_CENTRAL):
    k = int(vae_rec["k"])
    spec = vae_rec["latent_spectrum"]
    lam, sig, j, gain = _validate_spectrum(spec, k, f"k={k} vae")
    pr = float(spec["participation_ratio"])
    nsr, rstar = _nsr_prefix(lam, gain, gfloor)
    return {
        "k": k, "seed": int(vae_rec["seed"]),
        "RIG": _rig(lam, gain, gfloor),
        "NSR_prefix": nsr,
        "r_star": rstar,
        "Gamma": (d_m / pr) if pr > 0 else float("inf"),
        "top1_share": float(spec["top1_share"]),
        "n90": float(spec["n_for_90pct"]) / k if k else float("nan"),
        "PR_frac": pr / k if k else float("nan"),
        "PR": pr,
        "rec_err_iou": 1.0 - float(vae_rec["recon_iou_mean"]),
        "rec_err_acc": 1.0 - float(vae_rec["recon_acc_mean"]),
        "recon_iou_mean": float(vae_rec["recon_iou_mean"]),
        "recon_acc_mean": float(vae_rec["recon_acc_mean"]),
        "recon_occ_mean": vae_rec.get("recon_occ_mean"),
        "gain_lt_1_count": int(np.sum(gain < gfloor)),
        "gain_max": float(gain.max()) if len(gain) else float("nan"),
        "gain_min": float(gain.min()) if len(gain) else float("nan"),
        "gain_median": float(np.median(gain)) if len(gain) else float("nan"),
        "lambda_l1": float(lam[0] / lam.sum()) if lam.sum() > 0 else float("nan"),
        # MATH_NOTES 5.3(e): if log gain is collinear with log sigma within a
        # checkpoint, the decoder-Jacobian term adds nothing and the diagnostic
        # degenerates into plain spectrum truncation. Required output, not optional.
        "corr_log_gain_log_sigma": _safe_corr(np.log(np.clip(gain, 1e-12, None)),
                                               np.log(np.clip(sig, 1e-12, None))),
        "j_rms_median": float(np.median(j)) if len(j) else float("nan"),
        "j_rms_cv": (float(np.std(j) / np.mean(j))
                      if len(j) and np.mean(j) > 0 else float("nan")),
        "RIG_saturated": bool(_rig(lam, gain, gfloor) in (0.0, 1.0)),
    }


def _safe_corr(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def rankdata(x):
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), float)
    r[order] = np.arange(len(x), dtype=float)
    # mid-ranks for ties
    sx = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = 0.5 * (i + j)
        i = j + 1
    return r


def spearman(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    if len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return float("nan")
    rx, ry = rankdata(x), rankdata(y)
    rx = rx - rx.mean(); ry = ry - ry.mean()
    den = math.sqrt(float((rx * rx).sum() * (ry * ry).sum()))
    if den <= 0:
        return float("nan")
    return float((rx * ry).sum() / den)


def ols_fit_predict(xtr, ytr, xte):
    """Univariate OLS on ranks. Returns predictions for xte."""
    xtr = np.asarray(xtr, float); ytr = np.asarray(ytr, float)
    xte = np.asarray(xte, float)
    xm, ym = xtr.mean(), ytr.mean()
    sxx = float(((xtr - xm) ** 2).sum())
    if sxx <= 0:
        return np.full(len(xte), ym)
    b = float(((xtr - xm) * (ytr - ym)).sum()) / sxx
    return ym + b * (xte - xm)


def loco_k_predict(kv, pv, yv):
    """Leave-one-k-out predictions. Returns (pred, folds) where folds is a list of
    (k_heldout, idx_heldout)."""
    kv = np.asarray(kv); pv = np.asarray(pv, float); yv = np.asarray(yv, float)
    pred = np.full(len(yv), np.nan)
    folds = []
    for kk in np.unique(kv):
        te = np.where(kv == kk)[0]
        tr = np.where(kv != kk)[0]
        if len(tr) < 3:
            continue
        pred[te] = ols_fit_predict(pv[tr], yv[tr], pv[te])
        folds.append((int(kk), te))
    return pred, folds


def r2_cv(y, pred, train_mean_per_fold, folds):
    """R2 against the fold's own training mean (plan §5.2)."""
    num = 0.0; den = 0.0
    for (_kk, te), mu in zip(folds, train_mean_per_fold):
        num += float(((y[te] - pred[te]) ** 2).sum())
        den += float(((y[te] - mu) ** 2).sum())
    if den <= 0:
        return float("nan")
    return 1.0 - num / den


def horse_race(kv, yv):
    """Plan §5: ranks + leave-one-k-out CV R2 for two predictors."""
    out = {}
    folds_ref = None
    train_means = []
    for name in ("RIG", "rec_err_iou"):
        pv = np.asarray(kv[name], float)
        pv = rankdata(pv)
        pred, folds = loco_k_predict(kv["_k"], pv, yv)
        if folds_ref is None:
            folds_ref = folds
        tm = [float(yv[tr].mean()) for (_kk, te) in folds
              for tr in [np.where(np.asarray(kv["_k"]) != _kk)[0]]]
        if name == "RIG":
            train_means = tm
        out[name] = {
            "pred": pred, "folds": folds, "r2cv": r2_cv(yv, pred, tm, folds),
        }
    # per-fold advantage in SSE: positive means RIG predicted that fold better
    adv = {}
    for (kk, te) in folds_ref:
        sse_rig = float(((yv[te] - out["RIG"]["pred"][te]) ** 2).sum())
        sse_rec = float(((yv[te] - out["rec_err_iou"]["pred"][te]) ** 2).sum())
        adv[int(kk)] = sse_rec - sse_rig
    out["delta"] = out["RIG"]["r2cv"] - out["rec_err_iou"]["r2cv"]
    out["fold_advantage"] = adv
    out["n_folds_rig_better"] = int(sum(1 for v in adv.values() if v > 0))
    out["n_folds"] = len(adv)
    return out


def cluster_bootstrap(kv, yv, seeds, B=N_BOOT, seed=BOOT_SEED):
    """Plan §7.2: resample the SEEDS with replacement (the independent unit block)."""
    rng = np.random.default_rng(seed)
    kv = np.asarray(kv); yv = np.asarray(yv, float); seeds = np.asarray(seeds)
    uniq = np.unique(seeds)
    vals = []
    for _ in range(B):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([np.where(seeds == p)[0] for p in pick])
        r = spearman(kv[idx], yv[idx])
        if math.isfinite(r):
            vals.append(r)
    if len(vals) < 20:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return (float(lo), float(hi))


def perm_test_klevel(kv, yv, kv_raw=None, n_max_exact=5040, n_perm=20000, seed=BOOT_SEED):
    """Plan §7.3: permute predictor labels ACROSS k-LEVELS (exact when feasible).

    The permutation unit is the k-level because that is the level at which the
    predictor varies; permuting the 18 observations individually would assume
    independence that the design does not have.
    """
    kv = np.asarray(kv, float); yv = np.asarray(yv, float)
    raw = np.asarray(kv_raw if kv_raw is not None else kv, float)
    obs = spearman(kv, yv)
    if not math.isfinite(obs):
        return float("nan"), 0, "undefined"
    levels = np.unique(raw)
    if len(levels) < 3:
        return float("nan"), 0, "fewer than 3 k-levels"
    # predictor value per level (mean rank within level; levels are homogeneous)
    lev_val = {lv: float(np.mean(kv[raw == lv])) for lv in levels}
    block_idx = [np.where(raw == lv)[0] for lv in levels]
    n = len(levels)
    total = math.factorial(n)
    perms = itertools.permutations(range(n))
    exact = total <= n_max_exact
    count = 0; hits = 0
    for pi, perm in enumerate(perms):
        if not exact and pi >= n_perm:
            break
        val = np.empty(len(yv))
        for a, b in enumerate(perm):
            val[block_idx[a]] = lev_val[levels[b]]
        r = spearman(val, yv)
        if math.isfinite(r):
            count += 1
            if abs(r) >= abs(obs) - 1e-12:
                hits += 1
    if count == 0:
        return float("nan"), 0, "no valid permutations"
    p = (hits + 1) / (count + 1)
    return p, count, "exact" if exact else f"monte-carlo({count})"


def holm(pvals):
    """Holm-Bonferroni. pvals: dict name->p. Returns dict name->adjusted p."""
    items = [(n, p) for n, p in pvals.items() if p is not None and math.isfinite(p)]
    items.sort(key=lambda t: t[1])
    m = len(items); out = {}
    running = 0.0
    for i, (n, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        out[n] = min(1.0, running)
    return out


# ---------------------------------------------------------------------------
# Falsifier adjudication (plan §6)
# ---------------------------------------------------------------------------
def _fstat_1sided(p, positive=True):
    return p


def adjudicate(ds, gfloor=G_FLOOR, d_m=D_M_CENTRAL, primary_sampler=PRIMARY_SAMPLER,
               weight_mode="balanced"):
    clusters = ds.clusters
    diags = {c: diagnostics(ds.vaes[c], gfloor, d_m)
             for c in clusters if c in ds.vaes}
    have_vae = set(diags)
    # ---- outcome table
    out_rows = {}
    for (k, s, m), rec in ds.pops.items():
        out_rows[(k, s, m)] = outcomes(rec)

    def C(k, s, m):
        r = out_rows.get((k, s, m))
        return None if r is None else r["C"]

    # clusters usable for the primary analysis: have both a VAE and the sampler
    usable = [c for c in sorted(have_vae) if (c[0], c[1], primary_sampler) in out_rows]
    notes = []

    # ---- assemble the cluster table
    kv = {"_k": [], "RIG": [], "Gamma": [], "NSR_prefix": [], "top1_share": [],
          "rec_err_iou": [], "rec_err_acc": []}
    yv = []
    seeds_used = []
    for (k, s) in usable:
        d = diags[(k, s)]
        kv["_k"].append(k); kv["RIG"].append(d["RIG"]); kv["Gamma"].append(d["Gamma"])
        kv["NSR_prefix"].append(d["NSR_prefix"]); kv["top1_share"].append(d["top1_share"])
        kv["rec_err_iou"].append(d["rec_err_iou"]); kv["rec_err_acc"].append(d["rec_err_acc"])
        yv.append(C(k, s, primary_sampler)); seeds_used.append(s)
    yv = np.asarray(yv, float)
    n_clu = len(yv)
    n_k = len(set(kv["_k"]))

    res = {
        "meta": {}, "diagnostics": {}, "outcomes": {}, "coverage": {},
        "primary": {}, "falsifiers": {}, "h3_ordering": {}, "sensitivity": {},
        "tables": [],
    }
    res["meta"].update({
        "plan_version": PLAN_VERSION,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "input_path": getattr(ds, "path", None),
        "n_lines": ds.n_lines, "n_bad_records": ds.n_bad,
        "clusters_present": [list(c) for c in clusters],
        "clusters_missing": _missing(ds),
        "k_levels": ds.k_levels, "seeds": ds.seeds,
        "samplers_present": sorted({m for (_k, _s, m) in ds.pops}),
        "gfloor": gfloor, "d_M_triple": list(D_M_TRIPLE),
        "primary_sampler": primary_sampler,
        "n_clusters_analysed": n_clu, "n_k_levels_analysed": n_k,
        "warnings": notes,
        "skipped_records": ds.skipped[:50],
    })
    res["diagnostics"] = {f"k{c[0]}_s{c[1]}": diags[c] for c in sorted(diags)}
    res["outcomes"] = {f"k{k}_s{s}_{m}": o for (k, s, m), o in sorted(out_rows.items())}

    # ---- harness sanity: the degenerate emitter must collapse (§10)
    floors = [(k, s, C(k, s, FLOOR_SAMPLER)) for (k, s) in usable
              if (k, s, FLOOR_SAMPLER) in out_rows]
    floor_vals = [c for (_k, _s, c) in floors if c is not None]
    floor_mean = float(np.mean(floor_vals)) if floor_vals else float("nan")
    suspect = sum(1 for c in floor_vals if c < 0.9) > 1
    res["coverage"] = {
        "floor_C_mean_sampler": floor_mean,
        "floor_C_by_cluster": {f"k{k}_s{s}": c for (k, s, c) in floors},
        "harness_suspect": bool(suspect),
    }
    if suspect:
        notes.append("HARNESS SUSPECT: the degenerate 'mean' emitter failed to "
                     "collapse (C<0.9) in >1 cluster; all verdicts downgraded.")

    # ---- global admissibility gates (plan §10). Applied BEFORE any statistic, so
    # that a partial sweep cannot produce a confident-looking number.
    gate_reasons = []
    if n_k < MIN_K_LEVELS:
        gate_reasons.append(
            f"only {n_k} k-level(s) present; plan §10 requires >= {MIN_K_LEVELS} "
            f"for adjudication (k={sorted(set(kv['_k']))})")
    if n_clu < MIN_CLUSTERS:
        gate_reasons.append(f"only {n_clu} analysable clusters; plan §10 requires "
                            f">= {MIN_CLUSTERS}")
    y_sd = float(np.std(yv)) if n_clu else 0.0
    floor_mean_tmp = float(np.mean([C(k, s, FLOOR_SAMPLER) for (k, s) in usable
                                    if (k, s, FLOOR_SAMPLER) in out_rows] or [float('nan')]))
    if y_sd < OUTCOME_MIN_SD:
        # Distinguish the two very different worlds that both give a flat outcome.
        legible = [C(k, s, m) for (k, s) in usable
                   for m in (PRIMARY_SAMPLER, REPLICATION_SAMPLER, ORACLE_SAMPLER)
                   if (k, s, m) in out_rows]
        no_collapse = bool(legible) and max(legible) < 0.10
        if no_collapse:
            # The spread must be taken over the SAME population as the maximum. `y_sd` is
            # the sd of the primary sampler alone (C(k,s,primary)), while `max(legible)`
            # spans all three legitimate samplers -- reporting them together mixes
            # cohorts, and the resulting sentence ("max 0.016, spread sd 0.0025") implies
            # a population spread four times wider than the one it measured. The
            # white-only sd is 0.0025 and the 54-arm sd is 0.0030; the second is the
            # honest companion to the 0.016 maximum. This is the same mixed-cohort defect
            # the blindness and topology sections retract, so it is fixed here at the
            # producer rather than in the prose that quotes it.
            spread_sd = float(np.std(np.asarray(legible, float))) if len(legible) > 1 else 0.0
            gate_reasons.append(
                f"NO COLLAPSE OBSERVED: every legitimate sampler at every analysable "
                f"cluster has C < 0.10 (max {max(legible):.3f} over {len(legible)} arms, "
                f"spread sd={spread_sd:.4f} over the same arms); "
                f"the degenerate floor sampler still has C={floor_mean_tmp:.2f}, so the "
                f"metric works but there is no collapse gradient to predict. Sensitivity "
                f"to collapse is NOT TESTABLE in this configuration (plan §10)")
            res.setdefault("_no_collapse", True)
            res.setdefault("_no_collapse_stats", {
                "n_arms": len(legible),
                "max": max(legible),
                "sd_over_same_arms": spread_sd,
                "sd_primary_only": float(y_sd),
            })
        else:
            gate_reasons.append(
                f"outcome C({primary_sampler}) is degenerate (sd={y_sd:.4f} < "
                f"{OUTCOME_MIN_SD}); rho and R2 are undefined")
    # ---- predictor degeneracy gate (MATH_NOTES 5.3(e) + saturation admission).
    # RIG is a share in [0,1]; if it hits 0 or 1 in most clusters it cannot rank
    # anything, and if it is collinear with log sigma the Jacobian term is idle.
    diag_used = [diags[c] for c in usable if c in diags]
    sat_frac = float(np.mean([d["RIG_saturated"] for d in diag_used])) if diag_used else 0.0
    coll = [d["corr_log_gain_log_sigma"] for d in diag_used]
    coll = [x for x in coll if x is not None and math.isfinite(x)]
    coll_med = float(np.median(coll)) if coll else float("nan")
    n_distinct_rig = len({round(float(v), 9) for v in kv["RIG"]})
    if sat_frac > 0.5:
        gate_reasons.append(
            f"RIG is SATURATED at g_floor={gfloor}: {sat_frac*100:.0f}% of clusters "
            f"have RIG exactly 0 or 1 ({n_distinct_rig} distinct values over "
            f"{n_clu} clusters). A share pinned at its bound carries no ranking "
            f"information; the g_floor is below the bulk of the decoded gains. "
            f"See the g_floor sweep in sensitivity.gfloor_grid.")
    if math.isfinite(coll_med) and coll_med > 0.95 and sat_frac <= 0.5:
        gate_reasons.append(
            f"decoder-Jacobian term is IDLE: median corr(log gain, log sigma) = "
            f"{coll_med:.3f} within checkpoints, so g_i is proportional to "
            f"sigma_i and RIG reduces to plain spectrum truncation (MATH_NOTES "
            f"5.3(e)). Report as a spectrum statistic, not as a decoder statistic.")
    admissible = not gate_reasons
    # ---- primary: H1 and H2
    prim = {"sampler": primary_sampler, "n_clusters": n_clu, "n_k_levels": n_k,
            "admissible": admissible}
    if gate_reasons:
        prim["error"] = "NOT ADJUDICABLE: " + "; ".join(gate_reasons)
    elif len(set(kv["RIG"])) >= 2 and n_clu >= MIN_CLUSTERS:
        rho_rig = spearman(kv["RIG"], yv)
        rho_gam = spearman(kv["Gamma"], yv)
        ci_rig = cluster_bootstrap(kv["RIG"], yv, seeds_used)
        ci_gam = cluster_bootstrap(kv["Gamma"], yv, seeds_used)
        p_rig, np_rig, mode_rig = perm_test_klevel(kv["RIG"], yv, kv["_k"])
        p_gam, np_gam, mode_gam = perm_test_klevel(kv["Gamma"], yv, kv["_k"])
        race = horse_race(kv, yv)
        prim.update({
            "rho_RIG_vs_C": rho_rig, "rho_RIG_ci": list(ci_rig),
            "p_perm_RIG": p_rig, "perm_info_RIG": [np_rig, mode_rig],
            "rho_Gamma_vs_C": rho_gam, "rho_Gamma_ci": list(ci_gam),
            "p_perm_Gamma": p_gam, "perm_info_Gamma": [np_gam, mode_gam],
            "r2cv_RIG": race["RIG"]["r2cv"], "r2cv_rec": race["rec_err_iou"]["r2cv"],
            "delta_r2cv": race["delta"],
            "fold_advantage": race["fold_advantage"],
            "n_folds_rig_better": race["n_folds_rig_better"],
            "n_folds": race["n_folds"],
            "y_C": yv.tolist(), "x_RIG": list(map(float, kv["RIG"])),
            "x_Gamma": list(map(float, kv["Gamma"])),
            "x_rec_err_iou": list(map(float, kv["rec_err_iou"])),
            "cluster_labels": [f"k{k}_s{s}" for (k, s) in usable],
        })
    else:
        prim.update({"error": f"predictor is constant across clusters "
                              f"(distinct RIG values={len(set(kv['RIG']))}); "
                              f"no correlation is defined"})
    res["primary"] = prim

    # ---- F1
    f1 = {}
    for tag, key, rho_key, ci_key, p_key in (
            ("F1_gamma", "Gamma", "rho_Gamma_vs_C", "rho_Gamma_ci", "p_perm_Gamma"),
            ("F1_rig", "RIG", "rho_RIG_vs_C", "rho_RIG_ci", "p_perm_RIG")):
        if not admissible:
            f1[tag] = {"status": "NOT_ADJUDICABLE", "statistic": "spearman",
                       "value": None, "threshold_abs_rho": RHO_MIN,
                       "detail": prim.get("error", "not admissible")}
            continue
        rho = prim[rho_key]; lo, hi = prim[ci_key]; p = prim[p_key]
        # thesis predicts POSITIVE rho (higher diagnostic => higher severity)
        small = (abs(rho) < RHO_MIN) if math.isfinite(rho) else True
        ci_spans0 = (not math.isfinite(lo)) or (lo <= 0.0 <= hi)
        fires = bool(small or ci_spans0)
        f1[tag] = {
            "status": "FIRES" if fires else "DOES_NOT_FIRE",
            "statistic": "spearman", "value": rho, "ci95": [lo, hi],
            "p_perm": p, "threshold_abs_rho": RHO_MIN,
            "predicted_sign": "positive",
            "n_clusters": n_clu, "n_k_levels": n_k,
            "detail": (f"|rho|={abs(rho):.3f} vs floor {RHO_MIN}; "
                       f"95% CI [{lo:.3f},{hi:.3f}]; p_perm={p:.4f}"),
        }
        if rho < 0 and not small:
            f1[tag]["detail"] += ("; NOTE sign is NEGATIVE, opposite to the "
                                  "preregistered prediction — reported as a "
                                  "sign reversal, not as support")
    res["falsifiers"].update(f1)

    # ---- F2
    if not admissible:
        f2 = {"status": "NOT_ADJUDICABLE",
              "statistic": "delta R2cv (leave-one-k-out)",
              "threshold": [DELTA_F2, DELTA_WIN],
              "detail": prim.get("error", "not admissible")}
    else:
        delta = prim["delta_r2cv"]; nb = prim["n_folds_rig_better"]
        nf = prim["n_folds"]
        rho_rec = spearman(kv["rec_err_iou"], yv)
        lo, hi = cluster_bootstrap(kv["rec_err_iou"], yv, seeds_used)
        win = bool(delta >= DELTA_WIN and nb >= FOLD_WIN)
        if win:
            st = "DOES_NOT_FIRE"; det = (f"RIG wins the race: delta R2cv={delta:+.3f} "
                                         f">= {DELTA_WIN} and RIG better in {nb}/{nf} folds")
        elif delta < DELTA_F2:
            st = "FIRES"
            det = (f"reconstruction error predicts collapse at least as well: "
                   f"delta R2cv={delta:+.3f} < {DELTA_F2}; RIG better in {nb}/{nf} folds")
        else:
            st = "INCONCLUSIVE"
            det = (f"delta R2cv={delta:+.3f} lies in the pre-registered "
                   f"inconclusive band [{DELTA_F2},{DELTA_WIN}); folds {nb}/{nf}")
        # the stronger anti-thesis result: recon error ANTICORRELATED with collapse
        anticorr = (math.isfinite(rho_rec) and rho_rec < 0 and abs(rho_rec) >= RHO_MIN)
        if anticorr and st != "FIRES":
            st = "FIRES"
            det += (f"; ALSO rho(rec_err,C)={rho_rec:+.3f} is significantly negative "
                    f"(|rho|>={RHO_MIN}) — recon error is anticorrelated with collapse")
        f2 = {"status": st, "statistic": "delta R2cv (leave-one-k-out)",
              "value": delta, "threshold": [DELTA_F2, DELTA_WIN],
              "folds_rig_better": [nb, nf],
              "rho_rec_err_vs_C": rho_rec, "rho_rec_err_ci": [lo, hi],
              "r2cv_RIG": prim["r2cv_RIG"], "r2cv_rec": prim["r2cv_rec"],
              "detail": det}
    res["falsifiers"]["F2"] = f2

    # ---- F3
    f3 = {"statistic": "ratio of mean collapse severity, wide-k / k=2",
          "threshold": F3_RATIO, "status": "NOT_ADJUDICABLE"}
    if admissible:
        def meanC(kk, m=primary_sampler):
            v = [C(k, s, m) for (k, s) in usable if k == kk and C(k, s, m) is not None]
            return (float(np.mean(v)), len(v)) if v else (None, 0)
        c2, n2 = meanC(2)
        ratios = {}
        for kk in (32, 64):
            cw, nw = meanC(kk)
            if c2 is not None and cw is not None and c2 > 0:
                ratios[kk] = {"ratio": cw / c2, "C_wide": cw, "C_2": c2,
                              "n_wide": nw, "n_2": n2}
        if not ratios or c2 is None:
            f3["detail"] = "k=2 or a wide-k level absent; ratio undefined"
        elif c2 < F3_FLOOR_C:
            f3["status"] = "NOT_INTERPRETABLE"
            f3["detail"] = (f"floor C(k=2)={c2:.3f} < {F3_FLOOR_C}: the narrow "
                            f"model does not collapse either, so the ratio of "
                            f"severities carries no information")
        else:
            best_k = max(ratios, key=lambda kk: ratios[kk]["ratio"])
            r = ratios[best_k]["ratio"]
            fires = bool(r >= F3_RATIO)
            f3.update({"status": "FIRES" if fires else "DOES_NOT_FIRE",
                       "value": r, "wide_k": best_k, "ratios": ratios,
                       "detail": (f"max ratio C(k={best_k})/C(k=2) = "
                                  f"{ratios[best_k]['C_wide']:.3f}/{c2:.3f} = {r:.3f} "
                                  f"vs threshold {F3_RATIO}")})
    else:
        f3["detail"] = prim.get("error", "not admissible")
    res["falsifiers"]["F3"] = f3

    # ---- F4 (plan s6 F4 rule, pre-registered before stage_b existed)
    if not ds.grammar:
        res["falsifiers"]["F4"] = {
            "status": "NOT_ADJUDICABLE",
            "statistic": "grammar-vs-latent diversity/novelty",
            "threshold": "preregistered rule in plan s6 F4",
            "detail": ("no grammar-arm records found (data/stage_b.jsonl absent or "
                       "empty). F4 is a different experiment and is NOT adjudicated "
                       "here. This is reported, not silently skipped."),
        }
    else:
        gm = ds.grammar
        g_distinct = max(o["S_dup"] for o in (outcomes(r) for r in gm))
        g_distinct = 1.0 - g_distinct            # max distinct_frac over grammar seeds
        g_nn = min(float(r["frac_nn_val_gt_095"]) for r in gm)
        # latent side: over the legitimate samplers only (never the floor/oracle)
        lat_m = [m for m in (PRIMARY_SAMPLER, REPLICATION_SAMPLER, ORACLE_SAMPLER)
                 if any(mm == m for (_k, _s, mm) in ds.pops)]
        lat_distinct = {m: max(1.0 - outcomes(r)["S_dup"] for (kk, ss, mm), r
                               in ds.pops.items() if mm == m) for m in lat_m}
        lat_nn = {m: min(float(r["frac_nn_val_gt_095"]) for (kk, ss, mm), r
                         in ds.pops.items() if mm == m) for m in lat_m}
        fires = bool(lat_distinct and
                     g_distinct <= max(lat_distinct.values()) and
                     g_nn >= min(lat_nn.values()))
        # A conjunction of two one-sided comparisons is satisfied VACUOUSLY when both
        # sides sit on the metric's bound (distinct_frac=1 is the ceiling; 0 is the
        # floor of frac_nn_val_gt_095). Then the rule cannot discriminate and its
        # verdict carries no evidence. Detect that explicitly rather than report a
        # falsification that is an artefact of ties at the bound.
        tie_bound = bool(
            lat_distinct and
            min(g_distinct, max(lat_distinct.values())) >= 0.999 and
            max(g_nn, min(lat_nn.values())) <= 0.001)
        res["falsifiers"]["F4"] = {
            "status": ("NOT_INTERPRETABLE" if tie_bound
                        else ("FIRES" if fires else "DOES_NOT_FIRE")),
            "preregistered_status": "FIRES" if fires else "DOES_NOT_FIRE",
            "tie_at_bound": tie_bound,
            "statistic": "max distinct_frac (grammar) vs max (latent); min frac_nn_val_gt_095",
            "threshold": "plan s6 F4 conjunction",
            "grammar_distinct_frac_max": g_distinct,
            "grammar_nn_val_gt_095_min": g_nn,
            "latent_distinct_frac_max": lat_distinct,
            "latent_nn_val_gt_095_min": lat_nn,
            "grammar_n": len(gm), "grammar_dim": [r.get("dim") for r in gm],
            "grammar_occ_mean": [round(float(r["occ_mean"]), 4) for r in gm],
            "latent_occ_mean": {m: round(float(np.mean([r["occ_mean"] for
                                    (kk, ss, mm), r in ds.pops.items() if mm == m])), 4)
                                 for m in lat_m},
            "occupancy_warning": (
                "grammar occupancy is far from the corpus value (~0.013); the "
                "grammar is feasible-by-construction geometrically but NOT "
                "distributionally, so its diversity is achieved by producing a "
                "different (denser) class of object. F4 must be read with this."
                if any(float(r["occ_mean"]) > 0.05 for r in gm) else ""),
            "detail": (f"grammar distinct_frac={g_distinct:.3f} vs latent best "
                       f"{max(lat_distinct.values()):.3f}; grammar "
                       f"frac_nn_val>0.95={g_nn:.3f} vs latent min "
                       f"{min(lat_nn.values()):.3f}. Fires iff the grammar is no "
                       f"more diverse AND at least as derivative."
                       + (" BOTH comparisons are ties at the metric bound, so the "
                          "conjunction is satisfied vacuously and carries no "
                          "evidence: every arm is at distinct_frac=1 and "
                          "frac_nn_val>0.95=0, i.e. the metrics are saturated for "
                          "BOTH arms and cannot separate them. F4 is therefore NOT "
                          "INTERPRETABLE from these columns."
                          if tie_bound else "")),
        }

    # ---- H3 ordering (descriptive, no verdict)
    h3 = {"contrasts": [], "note": "descriptive only; not multiplicity-corrected"}
    pairs = [(FLOOR_SAMPLER, REPLICATION_SAMPLER), (REPLICATION_SAMPLER, PRIMARY_SAMPLER),
             (PRIMARY_SAMPLER, ORACLE_SAMPLER)]
    for a, b in pairs:
        d = []
        for (k, s) in usable:
            ca, cb = C(k, s, a), C(k, s, b)
            if ca is not None and cb is not None:
                d.append(ca - cb)
        if d:
            d = np.asarray(d)
            h3["contrasts"].append({
                "a": a, "b": b, "n": int(len(d)),
                "mean_diff": float(d.mean()),
                "median_diff": float(np.median(d)),
                "frac_positive": float((d > 0).mean()),
            })
    res["h3_ordering"] = h3

    # ---- sensitivity (§9)
    sens = {}
    sens["gfloor_grid"] = _gfloor_sensitivity(ds, usable, out_rows)
    sens["weight_sensitivity"] = _weight_sensitivity(ds, usable, out_rows)
    sens["train_val_pr"] = _train_val_check(ds)
    sens["loso"] = _loso(ds, usable, out_rows, diags)
    pr_var = _variance_decomp(diags, "RIG", usable)
    sens["variance_decomp_RIG"] = pr_var
    if pr_var["within_share"] is not None and pr_var["within_share"] < 0.10:
        notes.append(f"UNDERPOWERED for within-k claims: within-k share of RIG "
                     f"variance is {pr_var['within_share']:.3f} < 0.10 (plan §8.4).")
    sens["nsr_vs_rig"] = {
        "note": "NSR_prefix and RIG coincide only if the gains are monotone "
                "non-increasing; they are not in general.",
        "per_cluster": {f"k{k}_s{s}": {"RIG": diags[(k, s)]["RIG"],
                                       "NSR_prefix": diags[(k, s)]["NSR_prefix"],
                                       "r_star": diags[(k, s)]["r_star"]}
                        for (k, s) in usable if (k, s) in diags},
        "spearman_RIG_vs_NSR": None,
    }
    if len(usable) >= 3:
        sens["nsr_vs_rig"]["spearman_RIG_vs_NSR"] = spearman(
            [diags[c]["RIG"] for c in usable], [diags[c]["NSR_prefix"] for c in usable])
    res["sensitivity"] = sens

    # ---- truncation ablation
    res["truncation"] = _truncation(ds, out_rows, diags)
    return res


def _missing(ds):
    present = set(ds.clusters)
    k_obs = ds.k_levels or list(CANONICAL_K[:1])
    seeds = ds.seeds or [0]
    kk = sorted(set(CANONICAL_K) | set(k_obs))
    return [f"k{k}_s{s}" for k in kk for s in seeds if (k, s) not in present]


def _gfloor_sensitivity(ds, usable, out_rows):
    rows = []
    for gf in G_FLOOR_GRID:
        d = {(k, s): diagnostics(ds.vaes[(k, s)], gf) for (k, s) in usable}
        x = [d[c]["RIG"] for c in usable]
        y = [out_rows[(k, s, PRIMARY_SAMPLER)]["C"] for (k, s) in usable]
        rows.append({"gfloor": gf, "rho": spearman(x, y),
                     "n_quantised_at_0": int(sum(1 for v in x if v <= 0)),
                     "n_quantised_at_1": int(sum(1 for v in x if v >= 1))})
    rhos = [r["rho"] for r in rows if r["rho"] is not None and math.isfinite(r["rho"])]
    signs = {np.sign(r) for r in rhos}
    # a single finite rho cannot establish stability: the check must have power
    enough = len(rhos) >= 2
    return {"rows": rows, "n_finite": len(rhos),
            "sign_stable": bool(enough and len(signs) == 1),
            "verdict_stable": bool(enough and len(signs) == 1 and len(rhos) == len(rows)),
            "note": ("fewer than 2 finite rho values: the g_floor grid is "
                     "quantised at this k, so sensitivity cannot be assessed"
                     if not enough else "")}


def _weight_sensitivity(ds, usable, out_rows):
    out = {}
    for name, fn in (("static_only", lambda o: o["S_stat"]),
                     ("pair_only", lambda o: o["S_pair"]),
                     ("mean_pair_iou", lambda o: o["S_iou"])):
        y = [fn(out_rows[(k, s, PRIMARY_SAMPLER)]) for (k, s) in usable]
        x = [diagnostics(ds.vaes[(k, s)])["RIG"] for (k, s) in usable]
        out[name] = spearman(x, y)
    return out


def _train_val_check(ds):
    rows = []
    for (k, s), rec in sorted(ds.vaes.items()):
        v = rec.get("latent_spectrum_val")
        if not v:
            continue
        pr_t = float(rec["latent_spectrum"]["participation_ratio"])
        pr_v = float(v["participation_ratio"])
        g_t = np.asarray(rec["latent_spectrum"]["gain"], float)
        g_v = np.asarray(v["gain"], float)
        rel = float(np.linalg.norm(g_v - g_t) / max(np.linalg.norm(g_t), 1e-12))
        rows.append({"cluster": f"k{k}_s{s}", "PR_train": pr_t, "PR_val": pr_v,
                     "PR_ratio": pr_v / pr_t if pr_t else None, "gain_rel_l2": rel})
    ratios = [r["PR_ratio"] for r in rows if r["PR_ratio"] is not None]
    flagged = [r for r in ratios if abs(r - 1.0) > 0.30]
    return {"rows": rows,
            "n_flagged": len(flagged),
            "sample_dependent": bool(len(flagged) > 0),
            "note": ("if sample_dependent, the spectrum is a property of the "
                     "specific aggregate-posterior sample, not of the model per se")}


def _loso(ds, usable, out_rows, diags):
    seeds = sorted({s for (_k, s) in usable})
    if len(seeds) < 3:
        return {"folds": [], "note": "fewer than 3 seeds"}
    folds = []
    for s_out in seeds:
        keep = [c for c in usable if c[1] != s_out]
        if len(keep) < 6:
            continue
        x = [diags[c]["RIG"] for c in keep]
        y = [out_rows[(k, s, PRIMARY_SAMPLER)]["C"] for (k, s) in keep]
        folds.append({"held_out_seed": s_out, "n": len(keep), "rho": spearman(x, y)})
    signs = {np.sign(f["rho"]) for f in folds if f["rho"] is not None and math.isfinite(f["rho"])}
    return {"folds": folds, "direction_stable": bool(len(signs) == 1)}


def _variance_decomp(diags, key, usable):
    ks = sorted({k for (k, _s) in usable})
    grand = float(np.mean([diags[c][key] for c in usable]))
    between = 0.0; within = 0.0
    for k in ks:
        v = [diags[(kk, s)][key] for (kk, s) in usable if kk == k]
        between += len(v) * (float(np.mean(v)) - grand) ** 2
        within += float(((np.asarray(v) - np.mean(v)) ** 2).sum())
    tot = between + within
    return {"between_k": between, "within_k": within,
            "total": tot,
            "within_share": (within / tot) if tot > 0 else None}


def _truncation(ds, out_rows, diags):
    """The k=TRUNC_ON ablation: does pinning low-gain directions help?"""
    res = {"trunc_on": TRUNC_ON, "rows": [], "available": False}
    ks = sorted({_k for (_k, _s, _m) in out_rows})
    if TRUNC_ON not in ks:
        res["note"] = f"no k={TRUNC_ON} populations in the input yet"
        return res
    have = [m for m in TRUNC_SAMPLERS if any(mm == m for (_k, _s, mm) in out_rows)]
    if not have:
        res["note"] = f"k={TRUNC_ON} present but no trunc-r populations yet"
        return res
    res["available"] = True
    for r in TRUNC_RS:
        m = "trunc%d" % r
        rows = [(k, s) for (k, s, mm) in out_rows if mm == m and k == TRUNC_ON]
        if not rows:
            continue
        for (k, s) in sorted(rows):
            d = diags.get((k, s), {})
            res["rows"].append({
                "cluster": f"k{k}_s{s}", "r": r,
                "C_trunc": out_rows[(k, s, m)]["C"],
                "C_white": out_rows.get((k, s, PRIMARY_SAMPLER), {}).get("C"),
                "C_gauss": out_rows.get((k, s, ORACLE_SAMPLER), {}).get("C"),
                "C_raw": out_rows.get((k, s, REPLICATION_SAMPLER), {}).get("C"),
                "RIG": d.get("RIG"), "k": k,
            })
    if res["rows"]:
        by_r = {}
        for row in res["rows"]:
            by_r.setdefault(row["r"], []).append(row["C_trunc"])
        res["mean_C_by_r"] = {str(r): float(np.mean(v)) for r, v in sorted(by_r.items())}
    return res


# ---------------------------------------------------------------------------
# LaTeX tables
# ---------------------------------------------------------------------------
def _f(x, nd=3):
    if x is None:
        return "--"
    if isinstance(x, float):
        if not math.isfinite(x):
            return "--"
        return f"{x:.{nd}f}"
    return str(x)


def _tex_escape(s):
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def write_tables(res, outdir):
    os.makedirs(outdir, exist_ok=True)
    written = []

    def dump(name, body):
        p = os.path.join(outdir, name)
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(body)
        written.append(name)

    # --- severity
    L = ["% generated by gd/analyze.py -- do not edit",
         "\\begin{tabular}{rr" + "c" * 4 + "}", "\\toprule",
         "k & seed & mean & gauss & raw & white \\\\", "\\midrule"]
    key = {}
    for kk, o in res["outcomes"].items():
        parts = kk.split("_")
        k, s, m = parts[0][1:], parts[1][1:], "_".join(parts[2:])
        key.setdefault((k, s), {})[m] = o["C"]
    for (k, s) in sorted(key, key=lambda t: (int(t[0]), int(t[1]))):
        row = key[(k, s)]
        L.append(f"{k} & {s} & " + " & ".join(
            _f(row.get(m)) for m in (FLOOR_SAMPLER, ORACLE_SAMPLER,
                                     REPLICATION_SAMPLER, PRIMARY_SAMPLER)) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    dump("table_severity.tex", "\n".join(L) + "\n")

    # --- diagnostics
    L = ["% generated by gd/analyze.py -- do not edit",
         "\\begin{tabular}{rrrrrrrr}", "\\toprule",
         "k & seed & RIG & $\\Gamma$ & NSR$_{\\text{prefix}}$ & top1 & $n_{90}/k$ & rec.err \\\\",
         "\\midrule"]
    for cname in sorted(res["diagnostics"], key=lambda c: (int(c.split("_")[0][1:]),
                                                          int(c.split("_")[1][1:]))):
        d = res["diagnostics"][cname]
        L.append(f"{d['k']} & {d['seed']} & {_f(d['RIG'])} & {_f(d['Gamma'])} & "
                 f"{_f(d['NSR_prefix'])} & {_f(d['top1_share'])} & {_f(d['n90'])} & "
                 f"{_f(d['rec_err_iou'])} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    dump("table_diagnostics.tex", "\n".join(L) + "\n")

    # --- horse race
    p = res["primary"]
    L = ["% generated by gd/analyze.py -- do not edit",
         "\\begin{tabular}{lrrrrrr}", "\\toprule",
         "predictor & $\\rho_s$ & 95\\% CI & $p_{\\text{perm}}$ & "
         "$R^2_{\\text{cv}}$ & folds won & \\\\", "\\midrule"]
    if "error" not in p:
        L.append(f"RIG & {_f(p['rho_RIG_vs_C'])} & "
                 f"[{_f(p['rho_RIG_ci'][0])}, {_f(p['rho_RIG_ci'][1])}] & "
                 f"{_f(p['p_perm_RIG'],4)} & {_f(p['r2cv_RIG'])} & "
                 f"{p['n_folds_rig_better']}/{p['n_folds']} \\\\")
        L.append(f"$\\Gamma$ & {_f(p['rho_Gamma_vs_C'])} & "
                 f"[{_f(p['rho_Gamma_ci'][0])}, {_f(p['rho_Gamma_ci'][1])}] & "
                 f"{_f(p['p_perm_Gamma'],4)} & -- & -- \\\\")
        L.append(f"recon error & {_f(p.get('rho_rec_err_vs_C', float('nan')))} & -- & -- & "
                 f"{_f(p['r2cv_rec'])} & -- \\\\")
        L.append("\\midrule")
        L.append(f"$\\Delta R^2_{{\\text{{cv}}}}=R^2_{{\\text{{cv}}}}(\\text{{RIG}})-"
                 f"R^2_{{\\text{{cv}}}}(\\text{{recon}})$ & \\multicolumn{{5}}{{l}}"
                 f"{{{_f(p['delta_r2cv'], 4)}}} \\\\")
    else:
        L.append(f"\\multicolumn{{7}}{{l}}{{{_tex_escape(p['error'])}}} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    dump("table_horserace.tex", "\n".join(L) + "\n")

    # --- falsifiers
    L = ["% generated by gd/analyze.py -- do not edit",
         "\\begin{tabular}{llll}", "\\toprule",
         "falsifier & status & statistic & value \\\\", "\\midrule"]
    for name in ("F1_gamma", "F1_rig", "F2", "F3", "F4"):
        f = res["falsifiers"].get(name, {})
        L.append(f"{_tex_escape(name)} & {_tex_escape(f.get('status', '--'))} & "
                 f"{_tex_escape(f.get('statistic', '--'))} & "
                 f"{_f(f.get('value'))} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    dump("table_falsifiers.tex", "\n".join(L) + "\n")

    # --- truncation
    tr = res.get("truncation", {})
    L = ["% generated by gd/analyze.py -- do not edit",
         "\\begin{tabular}{rrrrrr}", "\\toprule",
         "r & $C(\\text{trunc}_r)$ & $C(\\text{white})$ & $C(\\text{gauss})$ & "
         "$C(\\text{raw})$ & RIG \\\\", "\\midrule"]
    if tr.get("rows"):
        for row in tr["rows"]:
            L.append(f"{row['r']} & {_f(row['C_trunc'])} & {_f(row['C_white'])} & "
                     f"{_f(row['C_gauss'])} & {_f(row['C_raw'])} & {_f(row['RIG'])} \\\\")
    else:
        L.append("\\multicolumn{6}{l}{" + _tex_escape(tr.get("note", "not available")) + "} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    dump("table_truncation.tex", "\n".join(L) + "\n")
    return written


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def print_report(res, stream=sys.stdout):
    w = stream.write
    m = res["meta"]
    w("=" * 78 + "\n")
    w("STAGE A ANALYSIS — pre-registered plan %s\n" % m["plan_version"])
    w("=" * 78 + "\n")
    w(f"input           : {m['input_path']}\n")
    w(f"records read    : {m['n_lines']}  (malformed/ skipped: {m['n_bad_records']})\n")
    w(f"k levels        : {m['k_levels']}\n")
    w(f"seeds           : {m['seeds']}\n")
    w(f"samplers        : {m['samplers_present']}\n")
    w(f"clusters present: {len(m['clusters_present'])} -> "
      + ", ".join("%s" % "_".join(map(str, c)) for c in m["clusters_present"]) + "\n")
    if m["clusters_missing"]:
        w(f"clusters MISSING: {len(m['clusters_missing'])} -> "
          + ", ".join(m["clusters_missing"]) + "\n")
    else:
        w("clusters missing: none (full grid)\n")
    w(f"g_floor         : {m['gfloor']} logit units   d_M central: {D_M_CENTRAL:.3f}\n")
    if m["warnings"]:
        for x in m["warnings"]:
            w(f"WARNING: {x}\n")
    if m["skipped_records"]:
        w("skipped records (first 5):\n")
        for i, why in m["skipped_records"][:5]:
            w(f"  line {i}: {why}\n")

    w("\n---- descriptive: mean collapse severity C by sampler ----\n")
    by = {}
    for kk, o in res["outcomes"].items():
        parts = kk.split("_")
        mname = "_".join(parts[2:])
        by.setdefault(mname, []).append(o["C"])
    for mname in sorted(by):
        v = np.asarray(by[mname], float)
        w(f"  {mname:9s} n={len(v):3d}  mean C={v.mean():.3f}  "
          f"min={v.min():.3f}  max={v.max():.3f}\n")

    # ---- validity / off-manifold panel. Added because on the first partial data
    # the collapse outcome was flat while the populations were visibly wrong in a
    # DIFFERENT way (occupancy and novelty), and that distinction must be visible.
    w("\n---- validity: occupancy and novelty by sampler ----\n")
    w("  (corpus occupancy is ~0.013; a sampler whose occ_mean is far from it is "
      "producing off-manifold mass, not collapsed mass)\n")
    val = {}
    for kk, o in res["outcomes"].items():
        parts = kk.split("_")
        val.setdefault("_".join(parts[2:]), []).append(o)
    for mname in sorted(val):
        rows = val[mname]
        occ = [o["occ_mean"] for o in rows if o.get("occ_mean") is not None]
        nnv = [o["nn_val_iou_mean"] for o in rows if o.get("nn_val_iou_mean") is not None]
        mm = [o["S_mem"] for o in rows]
        w(f"  {mname:9s} n={len(rows):3d}  occ_mean={np.mean(occ):.4f}  "
          f"nn_val_iou={np.mean(nnv):.3f}  memorised_frac={np.mean(mm):.3f}\n")

    p = res["primary"]
    w("\n---- primary (sampler=%s, n=%d clusters, %d k-levels) ----\n"
      % (p.get("sampler"), p.get("n_clusters", 0), p.get("n_k_levels", 0)))
    if "error" in p:
        w(f"  NOT COMPUTED: {p['error']}\n")
    else:
        w(f"  rho_s(RIG, C)      = {p['rho_RIG_vs_C']:+.3f}  "
          f"CI95 [{p['rho_RIG_ci'][0]:+.3f},{p['rho_RIG_ci'][1]:+.3f}]  "
          f"p_perm={p['p_perm_RIG']:.4f} ({p['perm_info_RIG'][1]})\n")
        w(f"  rho_s(Gamma, C)    = {p['rho_Gamma_vs_C']:+.3f}  "
          f"CI95 [{p['rho_Gamma_ci'][0]:+.3f},{p['rho_Gamma_ci'][1]:+.3f}]  "
          f"p_perm={p['p_perm_Gamma']:.4f}\n")
        w(f"  R2cv(RIG)          = {p['r2cv_RIG']:+.3f}\n")
        w(f"  R2cv(recon error)  = {p['r2cv_rec']:+.3f}\n")
        w(f"  delta R2cv         = {p['delta_r2cv']:+.3f}  "
          f"(RIG better in {p['n_folds_rig_better']}/{p['n_folds']} folds)\n")

    w("\n---- other predictors vs C (exploratory, not corrected) ----\n")
    for kk in ("rec_err_acc", "rec_err_iou", "NSR_prefix", "top1_share"):
        r = spearman([res["diagnostics"][c][kk] for c in sorted(res["diagnostics"])],
                     [res["outcomes"].get("_".join(c.split("_")) + "_" + PRIMARY_SAMPLER, {})
                      .get("C") for c in sorted(res["diagnostics"])])
        w(f"  rho_s({kk:12s}, C) = {r:+.3f}\n")

    w("\n---- FALSIFIER VERDICTS (THEORY.md §5) ----\n")
    for name in ("F1_gamma", "F1_rig", "F2", "F3", "F4"):
        f = res["falsifiers"].get(name, {})
        w(f"\n  {name}: {str(f.get('status')).replace('_', ' ')}\n")
        w(f"    statistic : {f.get('statistic')}\n")
        if f.get("value") is not None:
            w(f"    value     : {f['value']:.4f}   threshold: {f.get('threshold')}\n")
        w(f"    detail    : {f.get('detail')}\n")
        if f.get("status") not in FSTATUS:
            w(f"    !! status outside the pre-registered vocabulary: {f.get('status')}\n")

    w("\n---- H3 ordering (descriptive) ----\n")
    for c in res["h3_ordering"]["contrasts"]:
        w(f"  C({c['a']}) - C({c['b']}) = {c['mean_diff']:+.3f}  "
          f"(positive in {c['frac_positive']*100:.0f}% of {c['n']} clusters)\n")
    if not res["h3_ordering"]["contrasts"]:
        w("  no pairs available\n")

    s = res["sensitivity"]
    w("\n---- sensitivity ----\n")
    g = s["gfloor_grid"]
    w("  g_floor grid: " + "  ".join(f"{r['gfloor']}:{_f(r['rho'])}" for r in g["rows"])
      + f"   sign_stable={g['sign_stable']} (n_finite={g['n_finite']})\n")
    if g.get("note"):
        w(f"    {g['note']}\n")
    if s["train_val_pr"]["rows"]:
        w(f"  train/val PR flagged: {s['train_val_pr']['n_flagged']} clusters"
          f" (>30% shift) sample_dependent={s['train_val_pr']['sample_dependent']}\n")
    vd = s["variance_decomp_RIG"]
    w(f"  RIG variance: between-k {vd['between_k']:.4g}, within-k {vd['within_k']:.4g}, "
      f"within share {vd['within_share'] if vd['within_share'] is None else round(vd['within_share'],4)}\n")
    if s["loso"]["folds"]:
        w("  leave-one-seed-out rho: "
          + "  ".join(f"s{f['held_out_seed']}:{_f(f['rho'])}" for f in s["loso"]["folds"])
          + f"  direction_stable={s['loso']['direction_stable']}\n")
    else:
        w(f"  leave-one-seed-out: {s['loso'].get('note')}\n")

    tr = res.get("truncation", {})
    w("\n---- truncation ablation (k=%d) ----\n" % tr.get("trunc_on", TRUNC_ON))
    if tr.get("rows"):
        for row in tr["rows"]:
            w(f"  r={row['r']:2d}  C_trunc={_f(row['C_trunc'])}  "
              f"C_white={_f(row['C_white'])}  C_gauss={_f(row['C_gauss'])}  "
              f"C_raw={_f(row['C_raw'])}\n")
    else:
        w(f"  {tr.get('note')}\n")
    w("\n" + "=" * 78 + "\n")


# ---------------------------------------------------------------------------
# Synthetic data with known truth (--selftest)
# ---------------------------------------------------------------------------
def _zipf_eigvals(k, alpha):
    """Non-increasing normalised spectrum lam_j ~ j^-alpha, j=1..k."""
    j = np.arange(1, k + 1, dtype=float)
    w = j ** (-alpha)
    return w / w.sum()


def _synth_spectrum(rng, k, target_rig, jitter):
    """Build (eigvals, sigma, j_rms, gain) whose RECOMPUTED RIG equals a planted value.

    The construction has to satisfy three constraints simultaneously: the recorded
    eigvals must be non-increasing (the analyzer asserts it), the gains below the
    floor must be the SMALL eigenvalues (that is the physical story), and the mass
    of those small eigenvalues must equal the planted RIG. A fixed geometric tail
    cannot do all three when the tail is short, so the exponent of a Zipf profile
    is bisected until the bottom-`j` mass hits the target.
    """
    tri = float(np.clip(target_rig + rng.normal(0, jitter), 0.0, 0.95))
    best = None
    for j_tail in range(1, k):
        lo, hi = 0.0, 12.0
        # bottom-mass is decreasing in alpha; bisect for mass == tri
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lam = _zipf_eigvals(k, mid)
            mb = float(lam[-j_tail:].sum())
            if mb > tri:
                lo = mid
            else:
                hi = mid
        lam = _zipf_eigvals(k, 0.5 * (lo + hi))
        err = abs(float(lam[-j_tail:].sum()) - tri)
        if best is None or err < best[0]:
            best = (err, lam, j_tail)
        if err < 1e-6:
            break
    _err, lam, n_tail = best
    n_tail = max(1, min(n_tail, k - 1))
    lam = np.maximum(lam, 1e-9)
    gain = np.empty(k)
    gain[:k - n_tail] = rng.uniform(2.0, 5.0, k - n_tail)   # resolved
    gain[k - n_tail:] = rng.uniform(0.05, 0.90, n_tail)     # sub-resolution
    sig = np.sqrt(lam)
    j = gain / sig
    pr = float(lam.sum() ** 2 / (lam ** 2).sum())
    cum = np.cumsum(lam) / lam.sum()
    n90 = int(np.searchsorted(cum, 0.90) + 1)
    return {
        "eigvals": lam.tolist(), "sigma": sig.tolist(), "j_rms": j.tolist(),
        "gain": gain.tolist(), "participation_ratio": pr,
        "n_for_90pct": n90, "n_for_95pct": int(np.searchsorted(cum, 0.95) + 1),
        "n_for_99pct": int(np.searchsorted(cum, 0.99) + 1),
        "top1_share": float(lam[0] / lam.sum()),
    }


def make_synthetic(path, driver, n_seeds=3, jitter=0.06, noise=0.02, seed=7):
    """Write a synthetic stage_a JSONL with a KNOWN driver of collapse.

    driver='rig'   : C rises with RIG; reconstruction error independent of C
    driver='recon' : C rises with reconstruction error; RIG independent of C
    driver='null'  : C independent of both
    """
    rng = np.random.default_rng(seed)
    K = list(CANONICAL_K)
    # planted RIG profile: decreasing in k (wide latents have better-resolved dirs)
    rig_profile = {2: 0.80, 4: 0.62, 8: 0.38, 16: 0.20, 32: 0.10, 64: 0.06}
    rec_profile = {2: 0.38, 4: 0.34, 8: 0.30, 16: 0.27, 32: 0.25, 64: 0.24}
    recs = []
    for k in K:
        for s in range(n_seeds):
            spec = _synth_spectrum(rng, k, rig_profile[k], jitter)
            rig_actual = float(np.sum(np.asarray(spec["eigvals"])[
                np.asarray(spec["gain"]) < G_FLOOR]) / np.sum(spec["eigvals"]))
            rec_err = rec_profile[k] + rng.normal(0, noise)
            rec_iou = 1.0 - rec_err
            if driver == "rig":
                C = 0.15 + 0.75 * rig_actual + rng.normal(0, noise)
            elif driver == "recon":
                C = 0.10 + 1.6 * (rec_err - 0.24) + rng.normal(0, noise)
            else:
                C = 0.45 + rng.normal(0, 0.15)
            C = float(np.clip(C, 0.0, 1.0))
            # invert C = .5*static + .5*pair, split with a small offset
            pair = float(np.clip(C + rng.normal(0, 0.01), 0.0, 1.0))
            static = float(np.clip(2 * C - pair, 0.0, 1.0))
            tag = f"syn_k{k}_s{s}"
            for m in SAMPLERS:
                cc = C if m == PRIMARY_SAMPLER else (
                    0.98 if m == FLOOR_SAMPLER else
                    0.55 * C if m == ORACLE_SAMPLER else 1.25 * C)
                cc = float(np.clip(cc, 0.0, 1.0))
                pp = float(np.clip(cc + rng.normal(0, 0.01), 0.0, 1.0))
                ss = float(np.clip(2 * cc - pp, 0.0, 1.0))
                recs.append({
                    "n": 128, "distinct_arrays": int(128 * (1 - cc)),
                    "distinct_frac": float(np.clip(1 - cc, 0, 1)),
                    "mean_pair_iou": float(np.clip(0.5 + 0.49 * cc, 0, 1)),
                    "p95_pair_iou": float(np.clip(0.6 + 0.39 * cc, 0, 1)),
                    "frac_pairs_iou_gt_098": pp, "static_frac": ss,
                    "occ_mean": 0.015, "occ_std": 0.002, "occ_cv": 0.13,
                    "ncomp_mean": 1.0, "frac_single_component": 1.0,
                    "arms_hist": {"4": 64, "6": 64}, "arms_entropy": 0.6931,
                    "solidity_mean": 0.7, "solidity_std": 0.01,
                    "flatness_mean": 0.26, "nn_train_iou_mean": 0.8,
                    "nn_train_iou_p50": 0.8, "frac_nn_train_gt_095": 0.0,
                    "nn_val_iou_mean": 0.63, "frac_nn_val_gt_095": 0.0,
                    "memorised_frac": 0.0, "tag": tag, "k": k, "seed": s,
                    "sampler": m,
                })
            if k == TRUNC_ON:
                for r in TRUNC_RS:
                    cc = float(np.clip(C * (1.0 - 0.02 * (r / 32.0)), 0, 1))
                    recs.append({
                        "n": 128, "distinct_arrays": 100,
                        "distinct_frac": float(np.clip(1 - cc, 0, 1)),
                        "mean_pair_iou": float(np.clip(0.5 + 0.49 * cc, 0, 1)),
                        "p95_pair_iou": 0.9, "frac_pairs_iou_gt_098": cc,
                        "static_frac": cc, "occ_mean": 0.015, "occ_std": 0.002,
                        "occ_cv": 0.13, "ncomp_mean": 1.0,
                        "frac_single_component": 1.0, "arms_hist": {"4": 128},
                        "arms_entropy": 0.0, "solidity_mean": 0.7,
                        "solidity_std": 0.01, "flatness_mean": 0.26,
                        "nn_train_iou_mean": 0.8, "nn_train_iou_p50": 0.8,
                        "frac_nn_train_gt_095": 0.0, "nn_val_iou_mean": 0.63,
                        "frac_nn_val_gt_095": 0.0, "memorised_frac": 0.0,
                        "tag": tag, "k": k, "seed": s, "sampler": "trunc%d" % r,
                    })
            recs.append({
                "tag": tag, "res": 32, "k": k, "seed": s, "beta": 0.01,
                "base": 12, "epochs": 60, "train_sec": 1.0,
                "recon_iou_mean": rec_iou, "recon_iou_p05": rec_iou - 0.05,
                "recon_acc_mean": 1.0 - 0.02, "recon_occ_mean": 0.015,
                "latent_spectrum": spec, "latent_spectrum_val": spec,
                "final_bce": 0.02, "final_kld": 0.5, "kind": "vae_summary",
            })
            if k == TRUNC_ON:
                recs.append({**{"tag": tag, "k": k, "seed": s, "trunc_r": 4,
                                "latent_spectrum": spec}, "kind": "trunc_summary"})
    with open(path, "w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    return path


def run_selftest(verbose=True):
    checks = []
    N_NULL = 20

    def check(name, cond, detail=""):
        checks.append((name, bool(cond), detail))
        if verbose:
            print(f"  [{'PASS' if cond else 'FAIL'}] {name}"
                  + (f"  — {detail}" if detail else ""))

    tmp = tempfile.mkdtemp(prefix="stage_a_selftest_")
    print("=" * 78)
    print("SELFTEST — synthetic JSONL with planted relationships")
    print(f"temp dir: {tmp}")
    print("=" * 78)

    # ---------------- case 1: collapse driven by RIG (thesis true)
    print("\nCASE 1: C planted as a function of RIG; recon error independent")
    p1 = make_synthetic(os.path.join(tmp, "planted_rig.jsonl"), "rig")
    ds = load(p1); ds.path = p1
    r1 = adjudicate(ds)
    print(f"  loaded {ds.n_lines} records, {ds.n_bad} bad, "
          f"{len(ds.vaes)} vae_summary, {len(ds.pops)} populations")
    check("case1: no malformed records", ds.n_bad == 0)
    check("case1: full 6x3 cluster grid", len(ds.vaes) == 18, f"{len(ds.vaes)}")
    check("case1: mean sampler collapses (C>0.9)",
          r1["coverage"]["floor_C_mean_sampler"] > 0.9,
          f"C_mean={r1['coverage']['floor_C_mean_sampler']:.3f}")
    check("case1: harness not suspect", not r1["coverage"]["harness_suspect"])
    pr = r1["primary"]
    check("case1: H1 rho(RIG,C) strongly positive", pr["rho_RIG_vs_C"] > 0.7,
          f"rho={pr['rho_RIG_vs_C']:+.3f}")
    check("case1: H2 delta R2cv >= 0.10", pr["delta_r2cv"] >= DELTA_WIN,
          f"delta={pr['delta_r2cv']:+.3f}")
    check("case1: H2 RIG better in >=5/6 folds", pr["n_folds_rig_better"] >= FOLD_WIN,
          f"{pr['n_folds_rig_better']}/{pr['n_folds']}")
    check("case1: F1_rig does not fire (relation recovered)",
          r1["falsifiers"]["F1_rig"]["status"] == "DOES_NOT_FIRE",
          r1["falsifiers"]["F1_rig"]["status"])
    check("case1: F2 does not fire (recon error does NOT win)",
          r1["falsifiers"]["F2"]["status"] == "DOES_NOT_FIRE",
          r1["falsifiers"]["F2"]["status"])
    check("case1: F3 does not fire (wide-k healthy)",
          r1["falsifiers"]["F3"]["status"] == "DOES_NOT_FIRE",
          (r1["falsifiers"]["F3"].get("detail") or "")[:70])
    check("case1: F4 NOT_ADJUDICABLE (no grammar arm)",
          r1["falsifiers"]["F4"]["status"] == "NOT_ADJUDICABLE")
    check("case1: truncation table populated",
          bool(r1["truncation"].get("rows")), f"{len(r1['truncation'].get('rows', []))} rows")

    # ---------------- case 2: null, tested as CALIBRATION over replicates
    # A single null draw is not a test of the procedure: with only 6 effective
    # k-levels a null realisation can show |rho|~0.6 by chance, which is exactly
    # the power limitation recorded in the plan (§8.1). The defensible assertion
    # is that the inference procedure is CALIBRATED: unbiased on average and with
    # a false-positive rate near nominal across independent null replicates.
    print("\nCASE 2: NULL -- C independent of RIG and of recon error")
    print("        (testing the PROCEDURE's calibration over "
          f"{N_NULL} independent null replicates)")
    rho_null, p_null, delta_null, win_null, folds_null = [], [], [], [], []
    single = None
    for rep in range(N_NULL):
        pth = os.path.join(tmp, f"null_{rep}.jsonl")
        make_synthetic(pth, "null", seed=1000 + 37 * rep)
        _ds = load(pth); _ds.path = pth
        _r = adjudicate(_ds)
        _p = _r["primary"]
        rho_null.append(_p["rho_RIG_vs_C"]); p_null.append(_p["p_perm_RIG"])
        delta_null.append(_p["delta_r2cv"])
        folds_null.append(_p["n_folds_rig_better"])
        win_null.append(_p["delta_r2cv"] >= DELTA_WIN
                        and _p["n_folds_rig_better"] >= FOLD_WIN)
        if rep == 0:
            single = _r
    rho_null = np.asarray(rho_null, float)
    p_null = np.asarray(p_null, float)
    delta_null = np.asarray(delta_null, float)
    win_null = np.asarray(win_null, bool)
    fpr = float(np.nanmean(p_null < 0.05))
    win_rate = float(win_null.mean())
    pr2 = single["primary"]
    print(f"  null distribution of rho: mean={rho_null.mean():+.4f} "
          f"sd={rho_null.std(ddof=1):.4f} "
          f"mean|rho|={np.nanmean(np.abs(rho_null)):.4f}")
    print(f"  permutation p<0.05 in {fpr*100:.0f}% of null replicates (nominal 5%)")
    print(f"  delta R2cv under the null: mean={delta_null.mean():+.4f} "
          f"max={delta_null.max():+.4f} (R2cv is unstable at this n - reported, not hidden)")
    print(f"  FULL H2 win rule (delta>={DELTA_WIN} AND >={FOLD_WIN}/{6} folds) fires in "
          f"{win_rate*100:.0f}% of null replicates")
    check("case2: rho is unbiased under the null (|mean rho| < 0.15)",
          abs(rho_null.mean()) < 0.15, f"mean rho={rho_null.mean():+.4f}")
    check("case2: permutation test is calibrated (FPR <= 0.20)",
          fpr <= 0.20, f"FPR={fpr:.3f} over {N_NULL} replicates")
    check("case2: H2 win rule rarely fires under the null (<= 0.15)",
          win_rate <= 0.15,
          f"win rate={win_rate:.3f} over {N_NULL} replicates "
          f"(max delta {delta_null.max():+.4f} yet fold condition saves it)")
    check("case2: no verdict is CONFIRMED anywhere",
          all(f.get("status") != "CONFIRMED" for f in single["falsifiers"].values()))
    print(f"  (single null draw for illustration: rho={pr2['rho_RIG_vs_C']:+.4f}, "
          f"p_perm={pr2['p_perm_RIG']:.4f}, F1_rig={single['falsifiers']['F1_rig']['status']})")
    print("  NOTE: a single null draw showing |rho|>0.3 is EXPECTED at this sample size;")
    print("        that is the power limitation of plan section 8.1, not a code fault.")

    # ---------------- case 3: reverse world
    print("\nCASE 3: reverse world — C driven by RECONSTRUCTION ERROR, RIG irrelevant")
    p3 = make_synthetic(os.path.join(tmp, "planted_recon.jsonl"), "recon", seed=23)
    ds3 = load(p3); ds3.path = p3
    r3 = adjudicate(ds3)
    pr3 = r3["primary"]
    check("case3: recon error wins the race (F2 fires)",
          r3["falsifiers"]["F2"]["status"] == "FIRES",
          f"delta={pr3['delta_r2cv']:+.3f}, "
          f"rho_rec={r3['falsifiers']['F2'].get('rho_rec_err_vs_C'):+.3f}")
    check("case3: RIG does NOT win", pr3["delta_r2cv"] < DELTA_WIN,
          f"delta={pr3['delta_r2cv']:+.3f}")

    # ---------------- case 4: partial data (interrupted sweep)
    print("\nCASE 4: PARTIAL — only k in {2,4,8} present, one malformed line")
    lines = open(p1, encoding="utf-8").read().splitlines()
    keep = [l for l in lines
            if json.loads(l)["k"] in (2, 4, 8)]
    keep.insert(3, "{this is not valid json")
    p4 = os.path.join(tmp, "partial.jsonl")
    open(p4, "w", encoding="utf-8").write("\n".join(keep) + "\n")
    ds4 = load(p4); ds4.path = p4
    r4 = adjudicate(ds4)
    check("case4: runs on partial input", len(ds4.vaes) > 0, f"{len(ds4.vaes)} clusters")
    check("case4: malformed line counted, not fatal", ds4.n_bad == 1)
    check("case4: reports the missing configurations",
          len(r4["meta"]["clusters_missing"]) > 0,
          f"{len(r4['meta']['clusters_missing'])} missing")
    check("case4: k=2 seed-level floor still evaluated",
          r4["coverage"]["floor_C_mean_sampler"] > 0.9)
    tables = write_tables(r4, os.path.join(tmp, "tables4"))
    check("case4: tables written", len(tables) == 5, ",".join(tables))
    tex = open(os.path.join(tmp, "tables4", "table_severity.tex"), encoding="utf-8").read()
    check("case4: table is booktabs and has no preamble",
          "\\toprule" in tex and "\\usepackage" not in tex)

    # ---------------- case 5: missing column must raise, never substitute
    print("\nCASE 5: missing required column must raise a clear error")
    bad = json.loads(lines[0]); bad.pop("static_frac")
    p5 = os.path.join(tmp, "bad.jsonl")
    open(p5, "w", encoding="utf-8").write(json.dumps(bad) + "\n")
    ds5 = load(p5)
    check("case5: record rejected, not defaulted", ds5.n_bad == 1,
          ds5.skipped[0][1][:100] if ds5.skipped else "")
    check("case5: error names the missing key and the tag",
          ds5.skipped and "static_frac" in ds5.skipped[0][1]
          and "syn_k" in ds5.skipped[0][1])

    # ---------------- case 6: spectrum invariant violation must raise
    print("\nCASE 6: spectrum invariant violations must be caught")
    for name, mutate, token in (
            ("gain != sigma*j", lambda sp: sp["gain"].__setitem__(0, 99.0), "gain"),
            ("sigma != sqrt(eigvals)",
             lambda sp: sp["sigma"].__setitem__(1, 5.0), "sigma"),
            ("wrong length", lambda sp: sp["eigvals"].pop(), "length"),
    ):
        v = [json.loads(l) for l in lines if json.loads(l).get("kind") == "vae_summary"][0]
        v = json.loads(json.dumps(v))
        mutate(v["latent_spectrum"])
        pth = os.path.join(tmp, f"bad_{token}.jsonl")
        open(pth, "w", encoding="utf-8").write(json.dumps(v) + "\n")
        d = load(pth)
        check(f"case6: {name} rejected", d.n_bad == 1
              and token in d.skipped[0][1], d.skipped[0][1][:90] if d.skipped else "")

    # ---------------- case 7: determinism
    print("\nCASE 7: determinism (same input -> same numbers)")
    r1b = adjudicate(load(p1))
    check("case7: rho reproducible", r1b["primary"]["rho_RIG_vs_C"] == pr["rho_RIG_vs_C"])
    check("case7: delta reproducible",
          r1b["primary"]["delta_r2cv"] == pr["delta_r2cv"])

    n_fail = sum(1 for (_n, ok, _d) in checks if not ok)
    print("\n" + "-" * 78)
    print(f"SELFTEST RESULT: {len(checks) - n_fail}/{len(checks)} checks passed, "
          f"{n_fail} failed")
    # show the rescued numbers so the reviewer can see they are not vacuous
    print("\nRecovered numbers (case 1, planted RIG driver):")
    print(f"  rho_s(RIG,C)   = {pr['rho_RIG_vs_C']:+.4f}   "
          f"rho_s(Gamma,C) = {pr['rho_Gamma_vs_C']:+.4f}")
    print(f"  R2cv RIG       = {pr['r2cv_RIG']:+.4f}   "
          f"R2cv recon = {pr['r2cv_rec']:+.4f}   delta = {pr['delta_r2cv']:+.4f}")
    print("Recovered numbers (case 2, null, 20 replicates):")
    print(f"  mean rho       = {rho_null.mean():+.4f}   mean|rho| = "
          f"{np.nanmean(np.abs(rho_null)):.4f}   perm FPR = {fpr:.3f}")
    print(f"  H2 win rate under null = {win_rate:.3f}   "
          f"max delta = {delta_null.max():+.4f}")
    print("Recovered numbers (case 3, recon driver):")
    print(f"  delta = {pr3['delta_r2cv']:+.4f}   "
          f"F2={r3['falsifiers']['F2']['status']}")
    print("-" * 78)
    if n_fail:
        for n, ok, d in checks:
            if not ok:
                print(f"  FAILED: {n}  {d}")
    return 0 if n_fail == 0 else 1


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=None,
                    help="JSONL path (default: data/stage_a_full.jsonl if present, "
                         "else data/stage_a.jsonl)")
    ap.add_argument("--out", default=os.path.join(DATA, "analysis_results.json"))
    ap.add_argument("--tables", default=os.path.join(DATA, "analysis_tables"))
    ap.add_argument("--grammar", default=os.path.join(DATA, "stage_b.jsonl"),
                    help="Stage B grammar-arm JSONL merged in for F4 (optional)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--gfloor", type=float, default=G_FLOOR)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    if args.selftest:
        return run_selftest()

    path = args.input
    if path is None:
        full = os.path.join(DATA, "stage_a_full.jsonl")
        part = os.path.join(DATA, "stage_a.jsonl")
        path = full if os.path.exists(full) else part
    try:
        ds = load(path)
        ds.path = path
    except AnalysisError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    # Stage B grammar arm lives in a separate file with a different schema. Merge it
    # when present so that F4 becomes adjudicable; its absence is not an error.
    gpath = args.grammar
    if gpath and os.path.exists(gpath):
        try:
            gds = load(gpath)
            ds.grammar = gds.grammar
            ds.n_lines += gds.n_lines
            ds.n_bad += gds.n_bad
            ds.skipped.extend(gds.skipped)
            print(f"grammar arm: {len(ds.grammar)} record(s) from {gpath}")
        except AnalysisError as e:
            print(f"WARNING: grammar file {gpath} unreadable: {e}", file=sys.stderr)
    if not ds.pops and not ds.vaes:
        print(f"ERROR: {path} contains no usable records "
              f"({ds.n_lines} lines, {ds.n_bad} malformed). Nothing written.",
              file=sys.stderr)
        for i, why in ds.skipped[:10]:
            print(f"  line {i}: {why}", file=sys.stderr)
        return 2

    res = adjudicate(ds, gfloor=args.gfloor)
    res["tables"] = write_tables(res, args.tables)
    # dirname can be empty for a bare filename; makedirs('') raises on Windows
    outdir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(outdir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, default=float)
    if not args.quiet:
        print_report(res)
        print(f"wrote {args.out}")
        print(f"wrote {len(res['tables'])} tables in {args.tables}")
    return 0


if __name__ == "__main__":
    sys.exit(main())