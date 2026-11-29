"""Metric-blindness calibration: how much do standard voxel metrics move when
topology breaks?

The paper's central claim is not "generators produce fragmented shapes" -- that is easy to
observe. The claim is that THE STANDARD METRIC BATTERY CANNOT SEE IT. That claim is only
worth making if we quantify it, so this script does a controlled corruption injection.

Design (paired, within-shape, so no population confound):

  For each held-out corpus shape x (all of which are single-component):
    for severity s in 0.0 .. 1.0:
      x_s = sever(x, s)   -- cut a slit of increasing width through the object
      record frac_single(x_s) and every standard metric computed BOTH per-shape
      (voxel accuracy, IoU vs x) and population-level (after mixing x_s back into a
      population of otherwise-clean shapes: mean pairwise IoU, distinct-array count).

  Then: find the severity at which frac_single matches what the generators actually
  produce, and read off what the standard metrics did at that point.

The slit is the natural corruption mode: it is exactly the "one arm detached" failure we
observe, it costs almost no volume (so occupancy cannot register it), and it is
topologically decisive.

Additionally we report the same curve for DEBRIS injection (add a detached blob elsewhere
in the grid, the other observed failure mode), because that changes volume in the opposite
direction.

Writes data/blindness.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, PROG)

# Imported after sys.path is set: a bare top-level import of `gd.*` fails when this script
# is launched as `python gd/blindness.py`, because sys.path[0] is then the gd/ directory.
from gd.splits import load_split  # noqa: E402

DATA = os.path.join(PROG, "data")
CONN26 = np.ones((3, 3, 3), dtype=bool)


def ncomp(b: np.ndarray) -> int:
    if b.sum() == 0:
        return 0
    return int(ndimage.label(b, structure=CONN26)[1])


def sever(v: np.ndarray, width: int, axis_frac: float = 0.5) -> np.ndarray:
    """Cut a slab of `width` voxels through the object perpendicular to its long axis.

    Placed at the object's narrowest cross-section so that the cut actually separates the
    shape rather than shaving an end: we search along the axis for the slice position that
    minimises occupied voxels in that slab (a natural "waist"), which is where a real
    fragmentation failure occurs.
    """
    v = v.astype(bool).copy()
    filled = np.nonzero(v)
    if len(filled[0]) == 0:
        return v
    # choose the axis with the largest extent as the long axis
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
    # waist = slice with the fewest occupied voxels (narrowest neck)
    waist = int(inner[np.argmin(prof[inner])])
    sl = [slice(None)] * 3
    sl[ax] = slice(max(0, waist - width // 2), max(1, waist - width // 2) + max(1, width))
    v[tuple(sl)] = False
    return v


def debris(v: np.ndarray, nblobs: int, seed: int) -> np.ndarray:
    """Place `nblobs` small detached clusters in empty space (the other failure mode)."""
    rng = np.random.default_rng(seed)
    v = v.astype(bool).copy()
    r = v.shape[0]
    occ = int(v.sum())
    size = max(2, int(round(0.01 * occ)))     # ~1% of the object each
    placed = 0
    tries = 0
    while placed < nblobs and tries < 200:
        tries += 1
        c = rng.integers(4, r - 4, size=3)
        # must land in empty space and not touch the object (else it reconnects)
        pad = 2 + int(round(size ** (1 / 3))) + 1
        lo = np.maximum(c - pad, 0)
        hi = np.minimum(c + pad + 1, r)
        if v[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].any():
            continue
        v[c[0]:c[0] + size, c[1]:c[1] + size, c[2]:c[2] + size] = True
        placed += 1
    return v


def accuracy(a: np.ndarray, b: np.ndarray) -> float:
    return float((a == b).mean())


def iou(a: np.ndarray, b: np.ndarray) -> float:
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=32)
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="blindness.json")
    args = ap.parse_args()

    X = np.asarray(np.load(os.path.join(DATA, f"cache{args.res}.npy"), mmap_mode="r"))
    if X.ndim == 5:
        X = X[:, 0]
    X = np.asarray(X, dtype=np.uint8)
    va = load_split("val", args.res)
    Xva = (X[va][:args.n] > 0).astype(bool)

    out = {"res": args.res, "n": int(len(Xva)), "seed": args.seed,
           "clean": {}, "slit": [], "debris": []}

    # baseline: the clean held-out population
    out["clean"] = {
        "frac_single": float(np.mean([ncomp(b) == 1 for b in Xva])),
        "ncomp_mean": float(np.mean([ncomp(b) for b in Xva])),
        "occ_mean": float(Xva.mean()),
    }
    print("clean:", out["clean"], flush=True)

    # ---- slit injection -------------------------------------------------------
    for width in [1, 2, 3, 4, 5, 6, 8, 10]:
        sev = np.stack([sever(b, width) for b in Xva])
        single = float(np.mean([ncomp(b) == 1 for b in sev]))
        acc = float(np.mean([accuracy(a, b) for a, b in zip(Xva, sev)]))
        iou_ = float(np.mean([iou(a, b) for a, b in zip(Xva, sev)]))
        vol = float(sev.sum() / max(Xva.sum(), 1))
        # population-level diversity impact: mix the corrupted shapes into a clean
        # population of equal size and recompute on a 12^3 signature
        pop = np.concatenate([sev, Xva[:len(sev) // 2]])
        t = torch.from_numpy(pop.astype(np.float32))
        if t.ndim == 4:
            t = t.unsqueeze(1)
        sig = torch.nn.functional.adaptive_max_pool3d(t, 12).flatten(1)
        sig = torch.nn.functional.normalize(sig, dim=1)
        S = (sig @ sig.T).numpy()
        m = ~np.eye(len(S), dtype=bool)
        rec = {"width": int(width),
               "frac_single": single,
               "voxel_accuracy": acc,
               "iou_vs_clean": iou_,
               "volume_ratio": vol,
               "occ_mean": float(sev.mean()),
               "mean_pair_iou": float(S[m].mean()),
               "distinct_frac": float(len(np.unique(np.round(sig.numpy(), 6), axis=0)) / len(pop))}
        out["slit"].append(rec)
        print("slit", rec, flush=True)

    # ---- debris injection -----------------------------------------------------
    for nb in [1, 2, 3, 5, 8]:
        deb = np.stack([debris(b, nb, args.seed * 131 + i) for i, b in enumerate(Xva)])
        single = float(np.mean([ncomp(b) == 1 for b in deb]))
        acc = float(np.mean([accuracy(a, b) for a, b in zip(Xva, deb)]))
        iou_ = float(np.mean([iou(a, b) for a, b in zip(Xva, deb)]))
        rec = {"blobs": int(nb),
               "frac_single": single,
               "voxel_accuracy": acc,
               "iou_vs_clean": iou_,
               "volume_ratio": float(deb.sum() / max(Xva.sum(), 1)),
               "occ_mean": float(deb.mean())}
        out["debris"].append(rec)
        print("debris", rec, flush=True)

    path = os.path.join(DATA, args.out)
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()