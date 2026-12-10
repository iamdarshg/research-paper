"""Corpus preparation and manifold measurement.

Produces, from the 2313 AircraftVerse occupancy grids:
  1. descriptors for every shape          -> corpus_descriptors.json
  2. a 48^3 training cache (uint8 memmap) -> cache48.npy
  3. intrinsic-dimension estimates        -> manifold.json

Intrinsic dimension is estimated with three independent estimators so that the
central quantity of the paper does not rest on one method:
  - TwoNN (Facco et al. 2017): ratio of 2nd to 1st nearest-neighbour distances
  - MLE (Levina & Bickel 2005): maximum-likelihood dimension from k-NN distances
  - PCA participation ratio / effective rank on the centred data
Each is computed on several representations to test estimator stability.
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gd.descriptors import describe, DESC_NAMES, to_vector  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VOX = os.path.join(ROOT, "data", "aircraftverse_2k", "voxels")
OUT = os.path.join(ROOT, "research_programme", "data")
os.makedirs(OUT, exist_ok=True)


# ---------------------------------------------------------------- estimators
def two_nn_correct(X: np.ndarray) -> float:
    """Correct TwoNN: d = -ln(N)/mean(ln mu) with mu = r2/r1."""
    from scipy.spatial import cKDTree

    X = np.asarray(X, np.float64)
    tree = cKDTree(X)
    dist, _ = tree.query(X, k=3, workers=-1)
    r1, r2 = dist[:, 1], dist[:, 2]
    ok = r1 > 1e-12
    mu = r2[ok] / r1[ok]
    mu = mu[mu > 1.0]
    keep = np.argsort(mu)[: max(int(np.floor(0.9 * mu.size)), 10)]
    mu = mu[keep]
    if mu.size < 10:
        return float("nan")
    return float(-np.log(len(mu)) / np.log(mu).mean())


def mle_dim(X: np.ndarray, k: int = 10) -> float:
    """Levina-Bickel MLE intrinsic dimension."""
    from scipy.spatial import cKDTree

    X = np.asarray(X, np.float64)
    tree = cKDTree(X)
    dist, _ = tree.query(X, k=k + 1, workers=-1)
    d = dist[:, 1:]
    ok = d[:, -1] > 1e-12
    d = d[ok]
    if d.shape[0] < 10:
        return float("nan")
    T = d[:, -1][:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = np.log(d / T)
    m = logs[:, :-1].mean(axis=1)
    m = m[np.isfinite(m) & (m < 0)]
    if m.size < 10:
        return float("nan")
    return float(1.0 / (-m).mean())


def participation_ratio(X: np.ndarray) -> float:
    """Effective rank: (sum lambda)^2 / sum lambda^2 of the covariance spectrum."""
    Xc = np.asarray(X, np.float64) - np.mean(X, axis=0, keepdims=True)
    C = Xc @ Xc.T / max(Xc.shape[0] - 1, 1)
    lam = np.linalg.eigvalsh(C)[::-1]
    lam = np.clip(lam, 0, None)
    return float(lam.sum() ** 2 / max((lam ** 2).sum(), 1e-30))


def spectrum(X: np.ndarray, n: int = 40):
    Xc = np.asarray(X, np.float64) - np.mean(X, axis=0, keepdims=True)
    C = Xc @ Xc.T / max(Xc.shape[0] - 1, 1)
    lam = np.linalg.eigvalsh(C)[::-1]
    lam = np.clip(lam, 0, None)
    var = lam.sum()
    cum = np.cumsum(lam) / var if var > 0 else np.zeros_like(lam)
    return {
        "eigenvalues_top": lam[:n].tolist(),
        "cumvar_top": cum[:n].tolist(),
        "n_for_90pct": int(np.searchsorted(cum, 0.90) + 1),
        "n_for_95pct": int(np.searchsorted(cum, 0.95) + 1),
        "n_for_99pct": int(np.searchsorted(cum, 0.99) + 1),
    }


def main():
    fs = sorted(glob.glob(os.path.join(VOX, "*.npy")))
    print(f"files={len(fs)}", flush=True)

    # ---- 1. descriptors + 48^3 cache -------------------------------------
    descs, names = [], []
    cache = np.lib.format.open_memmap(
        os.path.join(OUT, "cache48.npy"), mode="w+", dtype=np.uint8, shape=(len(fs), 48, 48, 48)
    )
    t0 = time.time()
    for i, f in enumerate(fs):
        v = np.load(f)
        descs.append(describe(v))
        names.append(os.path.splitext(os.path.basename(f))[0])
        # 2x2x2 max-pool to 48^3; max preserves thin features better than mean
        g = v.reshape(48, 2, 48, 2, 48, 2).max(axis=(1, 3, 5))
        cache[i] = (g > 0.5).astype(np.uint8)
        if i % 200 == 0:
            print(f"  {i}/{len(fs)}  {time.time()-t0:.1f}s", flush=True)
    cache.flush()
    del cache
    print(f"cache48 done in {time.time()-t0:.1f}s", flush=True)

    with open(os.path.join(OUT, "corpus_descriptors.json"), "w") as fh:
        json.dump({"names": names, "desc_names": DESC_NAMES, "rows": descs}, fh)

    D = np.array([to_vector(d) for d in descs])
    np.save(os.path.join(OUT, "desc_matrix.npy"), D)
    print(f"descriptors {D.shape}", flush=True)

    # ---- 2. intrinsic dimension on several representations ---------------
    C = np.load(os.path.join(OUT, "cache48.npy"), mmap_mode="r")
    Xgrid = np.asarray(C, dtype=np.float32).reshape(len(fs), -1)
    keep = Xgrid.sum(axis=1) > 0
    Xgrid = Xgrid[keep]
    # centre on the bounding box and use only informative voxels to reduce noise
    support = Xgrid.mean(axis=0) > 1e-4
    Xsup = Xgrid[:, support]
    print(f"grid repr keep={keep.sum()} support={support.sum()}", flush=True)

    # descriptor representation: z-scored, drop constant columns
    Dk = D[keep]
    sd = Dk.std(axis=0)
    Dz = (Dk - Dk.mean(axis=0)) / np.where(sd > 1e-9, sd, 1.0)
    Dz = Dz[:, sd > 1e-9]

    # a compact geometric representation: 16^3 downsample
    X16 = np.asarray(C, dtype=np.float32)
    X16 = X16.reshape(len(fs), 16, 3, 16, 3, 16, 3).max(axis=(2, 4, 6)).reshape(len(fs), -1)[keep]
    s16 = X16.mean(axis=0) > 1e-4
    X16 = X16[:, s16]

    # coarse 8^3 for a very denoised view
    X8 = np.asarray(C, dtype=np.float32)
    X8 = X8.reshape(len(fs), 8, 6, 8, 6, 8, 6).max(axis=(2, 4, 6)).reshape(len(fs), -1)[keep]

    reps = {
        "descriptors": Dz.astype(np.float64),
        "grid16_support": X16.astype(np.float64),
        "grid8": X8.astype(np.float64),
    }
    # PCA-reduce the large reps to 200 dims before kNN (metric-preserving, removes
    # pure noise directions and makes the estimators tractable)
    out = {"n": int(keep.sum()), "estimators": {}}
    for name, R in reps.items():
        Rc = R - R.mean(axis=0, keepdims=True)
        if Rc.shape[1] > 200:
            U, S, Vt = np.linalg.svd(Rc, full_matrices=False)
            Rr = U[:, :200] * S[:200]
        else:
            Rr = Rc
        e = {
            "two_nn": two_nn_correct(Rr),
            "mle_k10": mle_dim(Rr, 10),
            "mle_k20": mle_dim(Rr, 20),
            "participation_ratio": participation_ratio(Rr),
            "dim_after_pca": int(Rr.shape[1]),
        }
        out["estimators"][name] = e
        print(name, json.dumps(e), flush=True)

    out["spectrum_grid16"] = spectrum(X16)
    out["spectrum_descriptors"] = spectrum(Dz)
    with open(os.path.join(OUT, "manifold.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote manifold.json", flush=True)

    # descriptor summary statistics for the paper
    summ = {}
    for j, nm in enumerate(DESC_NAMES):
        col = D[:, j]
        summ[nm] = {
            "mean": float(np.mean(col)), "std": float(np.std(col)),
            "p05": float(np.percentile(col, 5)), "p50": float(np.percentile(col, 50)),
            "p95": float(np.percentile(col, 95)),
            "min": float(col.min()), "max": float(col.max()),
        }
    with open(os.path.join(OUT, "descriptor_summary.json"), "w") as fh:
        json.dump(summ, fh, indent=1)
    # arm-count histogram: the topological signature of the corpus
    arms = D[:, DESC_NAMES.index("n_arms")]
    hist = {str(int(k)): int((arms == k).sum()) for k in np.unique(arms)}
    with open(os.path.join(OUT, "arm_histogram.json"), "w") as fh:
        json.dump(hist, fh, indent=1)
    print("arm histogram", hist, flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()