"""PROBE C: independent attack on the arrangement witness.

Rebuild the witness from scratch (no import of gd/arrangement_witness.py), verify the
counts really are identical and the component counts really differ, and then test whether
the construction supports the PROPOSITION as stated or only a weaker claim.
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


def conf(pred, gt):
    p, g = pred > 0, gt > 0
    return dict(tp=int((p & g).sum()), fp=int((p & ~g).sum()),
                fn=int((~p & g).sum()), tn=int((~p & ~g).sum()))


def metrics(pred, gt):
    p, g = pred.astype(bool), gt.astype(bool)
    tp = int((p & g).sum()); fp = int((p & ~g).sum()); fn = int((~p & g).sum())
    tn = int((~p & ~g).sum())
    acc = (tp + tn) / (tp + fp + fn + tn)
    iou = tp / max(tp + fp + fn, 1)
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    dice = 2 * tp / max(2 * tp + fp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-30)
    spec = tn / max(tn + fp, 1)
    bal = 0.5 * (rec + spec)
    return dict(accuracy=acc, iou=iou, dice=dice, precision=prec, recall=rec,
                specificity=spec, balanced_accuracy=bal, f1=f1)


def build(res=32):
    gt = np.zeros((res,) * 3, dtype=bool)
    lo, hi = res // 4, 3 * res // 4
    mid = res // 2
    gt[lo:mid, lo:hi, lo:hi] = True
    gt[mid + 1:hi, lo:hi, lo:hi] = True
    return gt, lo, hi, mid


res = 32
gt, lo, hi, mid = build(res)
print("gt ncomp:", ncomp(gt), "gt voxels:", int(gt.sum()))

bridge = gt.copy(); bridge[mid, mid, mid] = True
decoy = gt.copy(); decoy[lo - 1, mid, mid] = True

for name, pred in (("bridge", bridge), ("decoy", decoy)):
    c = conf(pred, gt); m = metrics(pred, gt)
    print(f"{name}: counts={c} ncomp={ncomp(pred)} voxels={int(pred.sum())}")
    print(f"   metrics acc={m['accuracy']:.12f} iou={m['iou']:.12f} dice={m['dice']:.12f} "
          f"prec={m['precision']:.12f} rec={m['recall']:.12f} f1={m['f1']:.12f}")

cb, cd = conf(bridge, gt), conf(decoy, gt)
print("\ncounts identical:", cb == cd)
print("metrics identical to 1e-12:",
      max(abs(a - b) for a, b in zip(metrics(bridge, gt).values(), metrics(decoy, gt).values())) < 1e-12)
print("component counts:", ncomp(bridge), "vs", ncomp(decoy))
print("\ncommitted artefact:")
A = json.load(open(os.path.join(DATA, "arrangement_witness.json")))
print(json.dumps(A, indent=1)[:3000])

# ---- now the harder question: does the witness support the proposition? ----
# The proposition quantifies over "identical predictions up to a permutation of voxel
# positions".  Test that reading literally: permute a prediction and check counts/metrics
# are invariant while ncomp CHANGES.  That is the strong form.
print("\n=== literal-permutation test of the proposition ===")
rng = np.random.default_rng(0)
# take a real held-out shape, corrupt it, then permute the *prediction* voxels
X = np.asarray(np.load(os.path.join(DATA, "cache32.npy"), mmap_mode="r"))
if X.ndim == 5:
    X = X[:, 0]
X = np.asarray(X, dtype=np.uint8)
va = np.load(os.path.join(DATA, "split_val.npy"))
sh = (X[va[0]] > 0)
print("real shape ncomp:", ncomp(sh), "voxels:", int(sh.sum()))
p0 = sh.copy()
n = int(p0.sum())
# same NUMBER of voxels, different arrangement: scattered
flat = np.zeros(p0.size, dtype=bool)
idx = rng.choice(p0.size, size=n, replace=False)
flat[idx] = True
p1 = flat.reshape(p0.shape)
print("same voxel count:", int(p0.sum()) == int(p1.sum()))
print("ncomp: contiguous", ncomp(p0), "vs scattered", ncomp(p1))
print("counts vs ALL-TRUE target identical:",
      conf(p0, np.ones_like(p0)) == conf(p1, np.ones_like(p0)))
m0, m1 = metrics(p0, np.ones_like(p0)), metrics(p1, np.ones_like(p0))
print("metrics identical:", max(abs(a - b) for a, b in zip(m0.values(), m1.values())) < 1e-12)
print("=> a *permutation* of the prediction changes c from", ncomp(p0), "to", ncomp(p1),
      "while every confusion-matrix metric is bit-identical. This is the strong form and it"
      " holds; the shipped witness demonstrates only a 1-voxel-pair special case.")