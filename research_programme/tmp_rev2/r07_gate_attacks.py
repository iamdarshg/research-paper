"""PROBE E: construct a FIFTH attacker against the (topo_yield, nn-IoU) gate.

Gate (gd/topo_gate.py):
    reject iff topo_yield < 0.1  OR  frac(nn IoU > 0.95 vs train or val) > 0.5

A5a  NOISY MEMORISER: copy 128 held-out shapes, flip a few voxels so each copy is distinct.
     topo_yield -> 1.0; nn IoU drops just under 0.95.  This is the realistic memoriser.
A5b  JITTERED BLOB: 128 distinct solid ellipsoids; novel by construction, single-component,
     all distinct -> the pair accepts an emitter containing no aircraft at all.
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
                nn_train_mean=float(nn_tr.mean()), nn_val_mean=float(nn_va.mean()),
                frac_gt_095=frac95, rejected_by_yield=bool(y < CUT_YIELD),
                rejected_by_novelty=bool(frac95 > 0.5))


X = np.asarray(np.load(os.path.join(DATA, "cache32.npy"), mmap_mode="r"))
if X.ndim == 5:
    X = X[:, 0]
X = np.asarray(X, dtype=np.uint8)
tr = np.load(os.path.join(DATA, "split_train.npy"))
va = np.load(os.path.join(DATA, "split_val.npy"))
Xtr, Xva = flat(X[tr]), flat(X[va])
rng = np.random.default_rng(0)
occ = float((Xva > 0).mean())
print(f"train {len(Xtr)} val {len(Xva)}  occ {occ:.5f}")

src = Xva[rng.choice(len(Xva), 128, replace=False)].copy().astype(np.uint8)
print("\n--- A5a: noisy memoriser (copy a held-out shape, flip k voxels) ---")
for nflip in (1, 2, 4, 8, 16, 32, 64):
    S = src.copy()
    for i in range(128):
        idx = rng.choice(32768, nflip, replace=False)
        S[i, idx] ^= 1
    st = stats(S, Xtr, Xva)
    print(f"k={nflip:>2} yield={st['topo_yield']:.3f} single={st['frac_single']:.3f} "
          f"distinct={st['distinct_frac']:.3f} nn_val={st['nn_val_mean']:.4f} "
          f"frac>0.95={st['frac_gt_095']:.3f} rejected(y/n)="
          f"{int(st['rejected_by_yield'])}/{int(st['rejected_by_novelty'])}")


def blob(rng):
    v = np.zeros((32, 32, 32), dtype=np.uint8)
    c = rng.integers(10, 22, size=3)
    r = rng.integers(3, 7, size=3)
    zz, yy, xx = np.ogrid[:32, :32, :32]
    v[(((zz - c[0]) / r[0]) ** 2 + ((yy - c[1]) / r[1]) ** 2 +
       ((xx - c[2]) / r[2]) ** 2) <= 1.0] = 1
    return v


S = np.stack([blob(rng).reshape(-1) for _ in range(128)])
st = stats(S, Xtr, Xva)
print(f"\n--- A5b: 128 distinct single-component ellipsoids (no aircraft whatsoever) ---")
print(f"yield={st['topo_yield']:.3f} single={st['frac_single']:.3f} distinct={st['distinct_frac']:.3f} "
      f"nn_val={st['nn_val_mean']:.4f} frac>0.95={st['frac_gt_095']:.3f} "
      f"rejected(y/n)={int(st['rejected_by_yield'])}/{int(st['rejected_by_novelty'])}")

pop = np.load(os.path.join(DATA, "populations_s0.npz"))
key = sorted(k for k in pop.files if k.startswith("res32_") and k.endswith("_gauss"))[0]
S0 = flat(pop[key])
print(f"\n--- reference honest arm {key} n={len(S0)} ---")
st0 = stats(S0, Xtr, Xva)
print(f"as-shipped  yield={st0['topo_yield']:.3f} single={st0['frac_single']:.3f} "
      f"nn_val={st0['nn_val_mean']:.4f} rejected={int(st0['rejected_by_yield'])}/{int(st0['rejected_by_novelty'])}")

print("\n--- committed topo_gate.json ---")
G = json.load(open(os.path.join(DATA, "topo_gate.json")))
print(json.dumps(G["summary"], indent=1))
for e in G["emitters"]:
    print(f"  {e['emitter']:<24} yield {e['topo_yield']:.3f} single {e['frac_single']:.3f} "
          f"nn_val {e['nn_val_iou_mean']:.3f} rejected={e['rejected_by_pair']}")