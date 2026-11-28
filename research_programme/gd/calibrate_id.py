"""Calibration of intrinsic-dimension estimators on manifolds of KNOWN dimension.

Findings this script exists to establish, before any corpus number is quoted:

1. Which estimators are unbiased on ideal (continuous, uniform) manifolds.
2. How badly they degrade on DISCRETE binary data, which is what the aircraft
   corpus actually is. kNN estimators see ties and duplicate points there, and a
   thresholded binary vector can sit at a Hamming distance that overstates the
   local dimensionality of the underlying continuous shape family.

The corpus estimate is therefore reported as a bracket, never a point value.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_corpus import mle_dim, participation_ratio  # noqa: E402


def two_nn(X: np.ndarray) -> float:
    """TwoNN (Facco et al. 2017), MLE form: d = 1 / mean(ln mu), mu = r2/r1.

    TwoNN assumes the sampling density is locally uniform on the manifold, so it
    is only trustworthy on the uniform cases below; it is reported as a
    cross-check, not as the primary estimator.
    """
    from scipy.spatial import cKDTree

    X = np.asarray(X, np.float64)
    tree = cKDTree(X)
    dist, _ = tree.query(X, k=3, workers=-1)
    r1, r2 = dist[:, 1], dist[:, 2]
    ok = r1 > 1e-12
    mu = r2[ok] / r1[ok]
    mu = mu[np.isfinite(mu) & (mu > 1.0)]
    if mu.size < 50:
        return float("nan")
    return float(1.0 / np.log(mu).mean())


def ball_uniform(n, d, rng):
    """Uniform samples in the unit d-ball: the assumption TwoNN/MLE actually need."""
    X = rng.normal(size=(n, d))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    r = rng.random(n) ** (1.0 / d)
    return X * r[:, None]


def embed(Z, ambient):
    A = np.random.default_rng(11).normal(size=(Z.shape[1], ambient))
    return Z @ A


def main():
    rng = np.random.default_rng(7)
    rows = []

    def add(name, true_d, X):
        rows.append({
            "manifold": name, "true_d": true_d,
            "two_nn": two_nn(X), "mle_k10": mle_dim(X, 10),
            "pr": participation_ratio(X), "n": int(X.shape[0]),
            "discrete": False,
        })

    # ---- ideal case: uniform in a d-ball, linearly embedded ---------------
    for d in (2, 3, 5, 8, 12, 20):
        add(f"uniform_ball_d{d}", d, embed(ball_uniform(2000, d, rng), 3 * d))

    # ---- sphere S^{d-1}, intrinsic dimension d-1 --------------------------
    for d in (3, 6, 11):
        Z = rng.normal(size=(2000, d))
        Z /= np.linalg.norm(Z, axis=1, keepdims=True)
        add(f"sphere_S{d-1}", d - 1, Z)

    # ---- swiss roll: canonical curved 2-manifold --------------------------
    n = 2000
    t = 1.5 * np.pi * (1 + 2 * rng.random(n))
    h = 21 * rng.random(n)
    add("swiss_roll", 2, np.stack([t * np.cos(t), h, t * np.sin(t)], axis=1))

    # ---- discrete: binary grids thresholded from a d-dim latent -----------
    # This is the regime of the aircraft corpus: binary occupancy vectors whose
    # variation is driven by a much lower-dimensional continuous design family.
    S = 16
    for d in (2, 4, 8):
        L = ball_uniform(1500, d, rng)
        W = rng.normal(size=(d, S * S * S)) * 0.5
        Xb = (L @ W > 0).astype(np.float64)
        support = Xb.mean(axis=0) > 2e-3
        rows.append({
            "manifold": f"binary_thresh_d{d}", "true_d": d,
            "two_nn": two_nn(Xb[:, support]), "mle_k10": mle_dim(Xb[:, support], 10),
            "pr": participation_ratio(Xb[:, support]), "n": int(Xb.shape[0]),
            "discrete": True,
        })

    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "id_calibration.json"), "w") as fh:
        json.dump(rows, fh, indent=1)

    print(f"{'manifold':22s} {'true':>5s} {'twoNN':>8s} {'MLE10':>8s} {'PR':>8s}   ratio MLE/true")
    for r in rows:
        print(f"{r['manifold']:22s} {r['true_d']:5d} {r['two_nn']:8.2f} "
              f"{r['mle_k10']:8.2f} {r['pr']:8.2f}   {r['mle_k10']/r['true_d']:.2f}")

    cont = [r for r in rows if not r["discrete"] and r["manifold"].startswith("uniform")]
    disc = [r for r in rows if r["discrete"]]

    # Validity domain, stated explicitly rather than assumed. kNN estimators need
    # a number of samples exponential in d, so at n=2000 they starve above d~12;
    # below that they agree with truth to within ~20 %.
    low = [r for r in cont if r["true_d"] <= 12]
    high = [r for r in cont if r["true_d"] > 12]
    lo_err = [abs(r["mle_k10"] - r["true_d"]) / r["true_d"] for r in low]
    hi_ratio = [r["mle_k10"] / r["true_d"] for r in high]
    bias = [r["mle_k10"] / r["true_d"] for r in disc]
    two_lo = [abs(r["two_nn"] - r["true_d"]) / r["true_d"] for r in low]

    print(f"\nMLE, d<=12 (n=2000, continuous): max rel err {max(lo_err):.3f}")
    print(f"TwoNN, d<=12 (continuous):       max rel err {max(two_lo):.3f}")
    print(f"MLE, d>12 (continuous): under-estimates, ratio {min(hi_ratio):.2f}-"
          f"{max(hi_ratio):.2f}  [sample starvation, not a code defect]")
    print(f"MLE on DISCRETE binary data:     over-estimates, bias {min(bias):.2f}-"
          f"{max(bias):.2f}")

    # The paper must quote corpus dimension as a bracket and must say which
    # regime each bound comes from. Encode the two facts that justify that.
    assert max(lo_err) < 0.20, f"MLE outside stated domain on d<=12: {lo_err}"
    assert all(b > 1.0 for b in bias), "expected kNN to OVERestimate on discrete data"
    assert all(r < 1.0 for r in hi_ratio), "expected kNN to UNDERestimate under sample starvation"


if __name__ == "__main__":
    main()