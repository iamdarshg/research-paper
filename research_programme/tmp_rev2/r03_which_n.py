"""Which population produced data/blindness_full.json?  And is 1-acc == m/N an identity?

blindness.py averages accuracy PER SHAPE (mean over shapes of 1 - removed_i/N) and computes
vol as a GLOBAL ratio (1 - sum(sev)/sum(clean)).  For a deletion-only corruption those are
algebraically the same number:
    mean_i(1 - r_i/N) = 1 - mean_i(r_i)/N
    (1 - vol) * occ = [sum r / sum c] * [sum c /(n N)] = mean_i(r_i)/N
so "accuracy loss equals the removed cell fraction" is a tautology, not a measurement.
This script checks that, and which n the committed artefact came from.
"""
import json
import os

import numpy as np
from scipy import ndimage

PROG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(PROG, "data")
CONN26 = np.ones((3, 3, 3), dtype=bool)


def ncomp(v):
    b = np.asarray(v) > 0
    return 0 if b.sum() == 0 else int(ndimage.label(b, structure=CONN26)[1])


def sever(v, width):
    v = v.astype(bool).copy()
    if not v.any():
        return v
    ext = [v.any(axis=tuple(a for a in range(3) if a != d)).sum() for d in range(3)]
    ax = int(np.argmax(ext))
    prof = v.sum(axis=tuple(d for d in range(3) if d != ax))
    nz = np.nonzero(prof)[0]
    if len(nz) < 2:
        return v
    lo, hi = int(nz.min()), int(nz.max())
    inner = np.arange(lo + max(1, width), hi - max(1, width))
    if len(inner) == 0:
        return v
    waist = int(inner[np.argmin(prof[inner])])
    sl = [slice(None)] * 3
    sl[ax] = slice(max(0, waist - width // 2), max(1, waist - width // 2) + max(1, width))
    v[tuple(sl)] = False
    return v


def attempt(res, n):
    X = np.asarray(np.load(os.path.join(DATA, f"cache{res}.npy"), mmap_mode="r"))
    if X.ndim == 5:
        X = X[:, 0]
    X = np.asarray(X, dtype=np.uint8)
    scoped = os.path.join(DATA, f"split_val_{res}.npy")
    va = np.load(scoped if os.path.exists(scoped) else os.path.join(DATA, "split_val.npy"))
    Xv = (X[va][:n] > 0)
    N = res ** 3
    occ = float(Xv.mean())
    row = {}
    for w in (1, 2, 3, 5, 8, 10):
        sev = np.stack([sever(b, w) for b in Xv])
        acc_per_shape = np.mean([(a == b).mean() for a, b in zip(Xv, sev)])
        vol = float(sev.sum() / Xv.sum())
        row[w] = dict(acc=float(acc_per_shape),  # blindness.py's aggregation
                      vol=float(vol),
                      # blindness_full.json's own aggregation
                      acc_global=float((sev == Xv).mean()),
                      m_over_N=float((Xv.sum() - sev.sum()) / (len(Xv) * N)),
                      acc_loss=float(1 - acc_per_shape))
    print(f"\n--- res={res} n={len(Xv)} occ={occ:.8f}")
    print(f"{'w':>3} {'1-acc(per-shape)':>17} {'1-acc(global)':>14} {'m/N':>12} "
          f"{'vol':>10} {'(1-vol)*occ':>13}")
    for w, d in row.items():
        print(f"{w:>3} {d['acc_loss']:>17.9f} {1-d['acc_global']:>14.9f} {d['m_over_N']:>12.9f} "
              f"{d['vol']:>10.7f} {(1-d['vol'])*occ:>13.9f}")
    print("artefact:", json.dumps(json.load(open(os.path.join(DATA, "blindness_full.json"))),
                                  indent=0)[:400] if res == 32 else "see blindness_full_48.json")
    return {str(k): v for k, v in row.items()}, occ


if __name__ == "__main__":
    a96, occ96 = attempt(32, 96)
    a831, occ831 = attempt(32, 831)
    A = json.load(open(os.path.join(DATA, "blindness_full.json")))
    print("\n=== which n matches data/blindness_full.json ? ===")
    for w in A:
        print(f"w={w:>2} artefact acc_loss={A[w]['acc_loss']:.9f} vol={A[w]['vol']:.7f} "
              f"| n96 loss={a96[w]['acc_loss']:.9f} | n831 loss={a831[w]['acc_loss']:.9f}")
    print("\noccupancies: n96 %.8f  n831 %.8f   paper Table3 32^3 = 0.03009" % (occ96, occ831))