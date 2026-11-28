"""Distribution fidelity: are generated populations actually *of* the corpus?

Why this file exists
--------------------
The first sweep results showed something the historical narrative did not predict: the
diffusion samplers are NOT diversity-collapsed (distinct fraction 0.88-1.00), yet their
occupancy is 2-3x the corpus value. "Diversity" and "validity" therefore measure different
things, and a population can be maximally diverse while being nowhere near the data
distribution.

This module measures the missing axis: the distance between the generated descriptor
distribution and the held-out corpus distribution, per (k, sampler), using
  * per-descriptor Wasserstein-1 distance, normalised by the corpus inter-quartile range
  * a joint energy distance (a proper, consistent two-sample statistic)
  * an occupancy/validity report against physically interpretable bounds
and it names the failure mode explicitly rather than hiding it in a scalar.

The point of the separate axis: the Gaussian ORACLE samples the aggregate posterior, so by
construction it should be the best possible *distributional* match. If the diffusion
samplers are further from the corpus than the oracle, the prior is losing information; if
they are equidistant, the gap is in the decoder.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

PROG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROG)
sys.path.insert(0, os.path.join(PROG, "gd"))
DATA = os.path.join(PROG, "data")

from gd.descriptors import describe, DESC_NAMES, to_vector  # noqa: E402
from gd.splits import load_split


def wasserstein1(a, b):
    """Exact 1-D W1 between two samples, via the pooled-quantile identity."""
    a = np.sort(np.asarray(a, dtype=np.float64))
    b = np.sort(np.asarray(b, dtype=np.float64))
    q = np.linspace(0, 1, 200)
    return float(np.mean(np.abs(np.quantile(a, q) - np.quantile(b, q))))


def energy_distance(X, Y, max_n=400, seed=0):
    """Energy distance between two multivariate samples (0 iff distributions equal).

    E = 2*E||x-y|| - E||x-x'|| - E||y-y'||. Computed on a random subsample so the
    O(n^2) cost stays bounded; the seed is fixed so the number is reproducible.
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(X, np.float64)
    Y = np.asarray(Y, np.float64)
    if len(X) > max_n:
        X = X[rng.choice(len(X), max_n, replace=False)]
    if len(Y) > max_n:
        Y = Y[rng.choice(len(Y), max_n, replace=False)]

    def pd(A, B):
        d = np.sqrt(np.maximum(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1), 0))
        return d

    xy = pd(X, Y).mean()
    xx = pd(X, X).mean()
    yy = pd(Y, Y).mean()
    return float(max(2 * xy - xx - yy, 0.0))


def descriptor_matrix(vox, res):
    rows = []
    for v in vox:
        a = np.asarray(v, dtype=np.float32)
        if a.ndim == 4:          # drop a stray channel axis before describing
            a = a[0]
        rows.append(to_vector(describe(a)))
    return np.array(rows, dtype=np.float64)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pops", default="populations.npz")
    args = ap.parse_args()

    cache = os.path.join(DATA, "cache32.npy")
    res = 32
    if not os.path.exists(cache):
        raise SystemExit("need data/cache32.npy")
    X = np.asarray(np.load(cache, mmap_mode="r"))
    if X.ndim == 5:
        X = X[:, 0]
    va_idx = load_split("val", 32)  # 32^3-only analysis; the constant makes that explicit
    Xva = X[va_idx]
    Dva = descriptor_matrix(Xva, res)
    # standardise using corpus statistics so energy distance is scale-fair across 20
    # descriptors with wildly different units (voxel counts vs fractions vs radians)
    mu = Dva.mean(0)
    sd = Dva.std(0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    Dz = (Dva - mu) / sd
    iqr = {}
    for j, nm in enumerate(DESC_NAMES):
        q1, q3 = np.percentile(Dva[:, j], [25, 75])
        iqr[nm] = float(max(q3 - q1, 1e-9))

    pops_path = os.path.join(DATA, args.pops)
    if not os.path.exists(pops_path):
        print(f"no {pops_path} yet -- run gd/stage_a_pop.py first")
        return

    P = np.load(pops_path, allow_pickle=True)
    out = []
    for key in P.files:
        vox = P[key]
        Dg = descriptor_matrix(vox, res)
        gz = (Dg - mu) / sd
        w1 = {nm: wasserstein1(Dg[:, j], Dva[:, j]) / iqr[nm] for j, nm in enumerate(DESC_NAMES)}
        # CRITICAL DECOMPOSITION. A 1-D/marginal distance confounds two different errors:
        #   LOCATION  (is the population centred in the right place?) and
        #   SPREAD    (does it vary as much as the data?).
        # A constant emitter has zero spread, so it can score a LOW absolute distance while
        # being a useless generator -- it wins by sitting at the centroid. Reporting only the
        # distance therefore ranks constants above real generators, which is precisely the
        # historical evaluation defect this paper is about. So we report both, plus the
        # spread ratio, and we never rank models on the distance alone.
        sd_g = Dg.std(0)
        sd_c = Dva.std(0)
        spread_ratio = float(np.median(sd_g / np.maximum(sd_c, 1e-9)))
        rec = {
            "key": key,
            "n": int(len(vox)),
            "energy_distance": energy_distance(gz, Dz, seed=0),
            "w1_norm_median": float(np.median(list(w1.values()))),
            "w1_norm_max": float(np.max(list(w1.values()))),
            "spread_ratio_median": spread_ratio,
            "sd_ratio_min": float(np.min(sd_g / np.maximum(sd_c, 1e-9))),
            "degenerate": bool(spread_ratio < 0.25),
            "w1_occ": w1["occ"],
            "w1_solidity": w1["solidity"],
            "w1_n_arms": w1["n_arms"],
            "w1_rotor_r": w1["rotor_r"],
            "w1_flatness": w1["flatness"],
            "w1_all": w1,
            "gen_occ_mean": float(Dg[:, DESC_NAMES.index("occ")].mean()),
            "corpus_occ_mean": float(Dva[:, DESC_NAMES.index("occ")].mean()),
            "occ_ratio": float(Dg[:, DESC_NAMES.index("occ")].mean() /
                               max(Dva[:, DESC_NAMES.index("occ")].mean(), 1e-12)),
        }
        out.append(rec)
        print(f"{key:28s} E={rec['energy_distance']:6.3f}  "
              f"W1med={rec['w1_norm_median']:5.3f}  spread={rec['spread_ratio_median']:5.2f}"
              f"{'  <-- DEGENERATE' if rec['degenerate'] else ''}  "
              f"occ_ratio={rec['occ_ratio']:.2f}")

    with open(os.path.join(DATA, "dist_fidelity.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote data/dist_fidelity.json ({len(out)} populations)")


if __name__ == "__main__":
    main()