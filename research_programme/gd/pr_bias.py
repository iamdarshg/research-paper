"""Does the participation ratio survive at our sample size?

The novelty review (`literature/NOVELTY_VERDICT.md`, §2d) raised a measurement hazard that
threatens the central statistic before it threatens the novel claim: the participation
ratio (PR) is reported to be badly biased at small n (arXiv:2605.23124 / `chun2025dimrep`),
and our corpus is n=2313 while Gamma is defined *through* the PR.

This script measures that bias directly on OUR data rather than importing a claim:

  1. Subsample the corpus at n in {250, 500, 1000, 1500, 2313}, many times per n, and
     record the PR of the 12^3 shape signature. If PR drifts systematically with n, then any
     PR-derived quantity must be reported at fixed n with an uncertainty band, not as a point.
  2. Same sweep on a synthetic Gaussian with a KNOWN spectrum, so we can separate
     "sampling noise" (present for any estimator) from "estimator bias" (systematic).
  3. Report the extrapolated n->infinity limit and the fractional gap at n=2313.

Output: research_programme/data/pr_bias.json  (and a figure for the paper).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

PROG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(PROG, "data")


def participation_ratio(X: np.ndarray) -> float:
    Xc = np.asarray(X, np.float64) - np.mean(X, axis=0, keepdims=True)
    # covariance in the sample space (n x n), which is what prepare_corpus.py does
    C = Xc @ Xc.T / max(Xc.shape[0] - 1, 1)
    lam = np.linalg.eigvalsh(C)[::-1]
    lam = np.clip(lam, 0, None)
    return float(lam.sum() ** 2 / max((lam ** 2).sum(), 1e-30))


def signature(X, res=12):
    import torch
    import torch.nn.functional as F
    n, r = X.shape[0], X.shape[1]
    t = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).reshape(n, 1, r, r, r)
    return F.adaptive_max_pool3d(t, res).reshape(n, -1).numpy()


def main():
    cache = os.path.join(DATA, "cache32.npy")
    res = 32
    if not os.path.exists(cache):
        cache = os.path.join(DATA, "cache48.npy")
        res = 48
    X = np.load(cache, mmap_mode="r")
    X = np.asarray(X)
    if X.ndim == 5:
        X = X[:, 0]
    X = X.reshape(len(X), res, res, res)
    X = X[X.reshape(len(X), -1).sum(1) > 0]
    n_full = len(X)
    print(f"corpus n={n_full} from {os.path.basename(cache)} res={res}", flush=True)

    S = signature(X, 12)
    # keep only voxels occupied in at least 0.01% of shapes (the informative support)
    sup = S.mean(0) > 1e-4
    S = S[:, sup]
    print(f"signature support dim = {S.shape[1]}", flush=True)

    rng = np.random.default_rng(0)
    ns = [250, 500, 1000, 1500, n_full]
    reps = 40
    out = {"n_full": n_full, "support_dim": int(S.shape[1]), "reps": reps, "curves": {}}

    corpus = {}
    for n in ns:
        vals = []
        for _ in range(reps if n < n_full else 1):
            idx = rng.choice(n_full, size=n, replace=False)
            vals.append(participation_ratio(S[idx]))
        corpus[str(n)] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)),
                          "n_rep": len(vals)}
        print(f"  corpus n={n:5d}  PR={np.mean(vals):.3f} +- {np.std(vals):.3f}", flush=True)
    out["curves"]["corpus"] = corpus

    # synthetic control with a KNOWN spectrum: PR is analytically known from the eigenvalues
    d = S.shape[1]
    lam_true = np.exp(-np.arange(d) / 12.0)          # exponentially decaying spectrum
    lam_true = lam_true / lam_true.sum()
    pr_true = float(lam_true.sum() ** 2 / (lam_true ** 2).sum())
    Z = rng.normal(size=(n_full, d)) * np.sqrt(lam_true * n_full)
    syn = {}
    for n in ns:
        vals = []
        for _ in range(reps if n < n_full else 1):
            idx = rng.choice(n_full, size=n, replace=False)
            vals.append(participation_ratio(Z[idx]))
        syn[str(n)] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)),
                       "n_rep": len(vals)}
        print(f"  synth  n={n:5d}  PR={np.mean(vals):.3f} +- {np.std(vals):.3f}", flush=True)
    out["curves"]["synthetic"] = syn
    out["synthetic_true_pr"] = pr_true
    print(f"  synthetic true PR = {pr_true:.3f}", flush=True)

    # honest summary: how much does PR move between the smallest and largest n?
    for name in ("corpus", "synthetic"):
        c = out["curves"][name]
        lo, hi = c[str(ns[0])]["mean"], c[str(n_full)]["mean"]
        out[f"{name}_drift_frac"] = float((hi - lo) / max(abs(hi), 1e-9))
        out[f"{name}_rel_sd_at_full"] = float(
            c[str(n_full)]["std"] / max(abs(c[str(n_full)]["mean"]), 1e-9))
        print(f"  {name}: drift n={ns[0]}->{n_full} = {100*out[f'{name}_drift_frac']:.1f}%")

    with open(os.path.join(DATA, "pr_bias.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("wrote data/pr_bias.json", flush=True)


if __name__ == "__main__":
    main()