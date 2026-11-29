"""Independent recomputation of the blindness-law numbers straight from cache32/cache48.

Rebuilds the slit corruption from scratch (not importing gd/blindness.py) and checks
whether  (1 - per-voxel accuracy)  is *numerically identical* to  m/N  because the
prediction is a strict subset of the ground truth, in which case the paper's headline
"ratio 0.996 / 1.000" cannot have been falsified by that experiment.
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
    if b.sum() == 0:
        return 0
    return int(ndimage.label(b, structure=CONN26)[1])


def sever(v, width):
    """Byte-for-byte reimplementation of gd/blindness.py::sever (independent copy)."""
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


def run(res, n, artefact, key_widths):
    X = np.asarray(np.load(os.path.join(DATA, f"cache{res}.npy"), mmap_mode="r"))
    if X.ndim == 5:
        X = X[:, 0]
    X = np.asarray(X, dtype=np.uint8)
    scoped = os.path.join(DATA, f"split_val_{res}.npy")
    va = np.load(scoped if os.path.exists(scoped) else os.path.join(DATA, "split_val.npy"))
    Xv = (X[va][:n] > 0)
    N = res ** 3
    clean_occ = float(Xv.mean())
    print(f"\n=== res {res}  n={len(Xv)}  N={N}  clean_occ={clean_occ:.8f} "
          f"clean_single={np.mean([ncomp(b) == 1 for b in Xv]):.6f}")
    print(f"{'w':>3} {'removed':>9} {'m/N exact':>12} {'1-acc':>12} {'ratio':>8} "
          f"{'iou':>8} {'vol':>8} {'single':>7} {'FP?':>4}")
    for w in key_widths:
        sev = np.stack([sever(b, w) for b in Xv])
        m = int(Xv.sum()) - int(sev.sum())
        # is the corrupted volume a strict subset of the clean one?  i.e. are there
        # any false positives at all?
        fp = int((sev & ~Xv).sum())
        acc = float((sev == Xv).mean())
        inter = int((sev & Xv).sum())
        union = int((sev | Xv).sum())
        iou = inter / union
        m_over_N = m / (len(Xv) * N)
        loss = 1 - acc
        print(f"{w:>3} {m:>9} {m_over_N:>12.9f} {loss:>12.9f} {loss/m_over_N:>8.4f} "
              f"{iou:>8.5f} {sev.sum()/Xv.sum():>8.6f} "
              f"{np.mean([ncomp(b) == 1 for b in sev]):>7.3f} {fp:>4}")
    # compare against the committed artefact
    p = os.path.join(DATA, artefact)
    if os.path.exists(p):
        A = json.load(open(p))
        print("artefact:", {k: (round(v, 8) if isinstance(v, float) else v) for k, v in A.items()})


if __name__ == "__main__":
    run(32, 96, "blindness_full.json", [1, 2, 3, 5, 8, 10])
    run(48, 347, "blindness_full_48.json", [1, 2, 3, 5, 8, 10])