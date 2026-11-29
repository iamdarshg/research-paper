"""PROBE E part 2: the 50% quota loophole in the (topo_yield, nn-IoU) gate.

The novelty arm is  `frac(sample with nn IoU > 0.95) > 0.5`.  The cut is a FRACTION, so an
emitter that memorises exactly half its output passes: frac = 0.5 is not > 0.5.  Combined with
distinct single-component filler (which is all topo_yield asks for), the pair accepts an
emitter that is 50% verbatim plagiarism.

Also measures the hard-coded corpus row (gd/topo_gate.py:145 sets frac_single/distinct/
topo_yield to literal 1.0 rather than computing them).
"""
import json
import os

import numpy as np
from scipy import ndimage

PROG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(PROG, "data")
CONN26 = np.ones((3, 3, 3), dtype=bool)
CUT_YIELD, CUT_IOU = 0.1, 0.95


def flat(X):
    X = np.asarray(X)
    if X.ndim == 5:
        X = X[:, 0]
    return (X > 0).reshape(len(X), -1).astype(np.float32)


def ncomp_flat(r):
    b = (np.asarray(r) > 0).reshape(32, 32, 32)
    return 0 if not b.any() else int(ndimage.label(b, structure=CONN26)[1])


def stats(S, Xtr, Xva):
    Sf = flat(S)
    n = len(Sf)
    keys = [np.packbits(r > 0).tobytes() for r in Sf]
    single = [ncomp_flat(r) == 1 for r in Sf]
    seen = {k for k, s in zip(keys, single) if s}
    i1 = Sf @ Xtr.T
    nn_tr = (i1 / np.maximum(Sf.sum(1)[:, None] + Xtr.sum(1)[None, :] - i1, 1.0)).max(1)
    i2 = Sf @ Xva.T
    nn_va = (i2 / np.maximum(Sf.sum(1)[:, None] + Xva.sum(1)[None, :] - i2, 1.0)).max(1)
    y = len(seen) / n
    frac95 = float(((nn_va > CUT_IOU) | (nn_tr > CUT_IOU)).mean())
    return dict(n=n, topo_yield=y, frac_single=float(np.mean(single)),
                distinct_frac=float(len(set(keys)) / n),
                nn_val_mean=float(nn_va.mean()), frac_gt_095=frac95,
                rejected_by_yield=bool(y < CUT_YIELD),
                rejected_by_novelty=bool(frac95 > 0.5),
                rejected_by_pair=bool(y < CUT_YIELD or frac95 > 0.5))


X = np.asarray(np.load(os.path.join(DATA, "cache32.npy"), mmap_mode="r"))
if X.ndim == 5:
    X = X[:, 0]
X = np.asarray(X, dtype=np.uint8)
tr = np.load(os.path.join(DATA, "split_train.npy"))
va = np.load(os.path.join(DATA, "split_val.npy"))
Xtr, Xva = flat(X[tr]), flat(X[va])
rng = np.random.default_rng(0)


def blob(rng):
    v = np.zeros((32, 32, 32), dtype=np.uint8)
    c = rng.integers(10, 22, size=3)
    r = rng.integers(3, 7, size=3)
    zz, yy, xx = np.ogrid[:32, :32, :32]
    v[(((zz - c[0]) / r[0]) ** 2 + ((yy - c[1]) / r[1]) ** 2 +
       ((xx - c[2]) / r[2]) ** 2) <= 1.0] = 1
    return v.reshape(-1)


memo = Xva[rng.choice(len(Xva), 128, replace=False)].astype(np.uint8)
print("--- A5c: blend k memorised copies with 128-k distinct ellipsoids ---")
print(f"{'k_memo':>6} {'frac_gt.95':>11} {'yield':>7} {'single':>7} {'nn_val':>7} "
      f"{'rej_yield':>9} {'rej_nov':>8} {'REJECTED':>9}")
for k in (0, 32, 63, 64, 65, 80, 96, 128):
    parts = [memo[:k]]
    nblob = 128 - k
    if nblob:
        parts.append(np.stack([blob(rng) for _ in range(nblob)]))
    S = np.concatenate(parts) if len(parts) > 1 else parts[0]
    st = stats(S, Xtr, Xva)
    print(f"{k:>6} {st['frac_gt_095']:>11.3f} {st['topo_yield']:>7.3f} "
          f"{st['frac_single']:>7.3f} {st['nn_val_mean']:>7.3f} "
          f"{int(st['rejected_by_yield']):>9} {int(st['rejected_by_novelty']):>8} "
          f"{str(st['rejected_by_pair']):>9}")

print("\n--- is the corpus row measured or hard-coded? ---")
corp = flat(Xva)
k_corp = [np.packbits(r > 0).tobytes() for r in corp]
sc = [ncomp_flat(r) == 1 for r in corp]
print(f"measured corpus: n={len(corp)} frac_single={np.mean(sc):.6f} "
      f"distinct={len(set(k_corp))/len(corp):.6f} "
      f"topo_yield={len({k for k, s in zip(k_corp, sc) if s})/len(corp):.6f}")
G = json.load(open(os.path.join(DATA, "topo_gate.json")))
print("committed corpus row:", G["corpus"])