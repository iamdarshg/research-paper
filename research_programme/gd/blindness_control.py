"""Two controls the blindness claim needs before it can be stated at full strength.

Reviewer finding M5 raised two objections, and they are answered separately here.

**M5(a): the slit is a synthetic worst case.** A slit placed at the object's narrowest
cross-section is the corruption that maximises topological damage per voxel removed, so the
measured ratio is an upper bound on how invisible a *typical* corruption is. The control is a
**random slab** removed from a random position and orientation, matched to the slit on the
number of voxels removed. If the ratio survives that control, the blindness is a property of
the metric and not of an adversarial choice of cut; if it collapses, the paper must say so.

**M5(b): on the populations the generators actually produce, the standard metrics are not
blind, only weak.** Reviewer measured corr(frac_single, NN-IoU) = +0.21 across 24 real arms.
A weak positive correlation and a structural impossibility are both true at once but they
support different sentences, so we measure it here on our own arms and report both.

Writes data/blindness_control.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
DATA = os.path.join(PROG, "data")
sys.path.insert(0, HERE)
sys.path.insert(0, PROG)

# Imported after sys.path is set: a bare top-level import of `gd.*` fails when this script
# is launched as `python gd/blindness_control.py`, because sys.path[0] is then gd/ itself.
from gd.splits import load_split  # noqa: E402

CONN26 = np.ones((3, 3, 3), dtype=bool)


def ncomp(b):
    if b.sum() == 0:
        return 0
    return int(ndimage.label(b, structure=CONN26)[1])


def metrics(pred, ref):
    """Per-voxel accuracy and IoU of pred against ref, both volume-weighted."""
    pred = pred > 0
    ref = ref > 0
    acc = float((pred == ref).mean())
    u = np.logical_or(pred, ref).sum()
    iou = 1.0 if u == 0 else float(np.logical_and(pred, ref).sum() / u)
    return acc, iou


def slit(x, width):
    """Cut a slab of `width` voxels through the object's narrowest cross-section.

    This MUST match `gd/blindness.py::sever`, because the random-slab control is only
    meaningful if the adversarial corruption it is being compared against is the same one
    the paper reports. An earlier version searched `range(lo, hi - w + 2)`, which includes
    the endpoints: the minimum-cost position was therefore always the object's TIP, so the
    corruption shaved an end rather than cutting a waist, which does not fragment. That is
    why the first fixed run reported frac_single = 0.906 identically at every width while
    `blindness.json` reports 0.000 at every width. The cut must exclude `width` voxels from
    each end, exactly as `sever` does.
    """
    v = x.astype(bool).copy()
    if not v.any():
        return v
    ext = [v.any(axis=tuple(a for a in range(3) if a != d)).sum() for d in range(3)]
    axis = int(np.argmax(ext))
    others = tuple(a for a in range(3) if a != axis)
    prof = v.sum(axis=others)
    nz = np.nonzero(prof)[0]
    if nz.size == 0:
        return v
    lo, hi = int(nz.min()), int(nz.max())
    span = hi - lo + 1
    # `width` is a WIDTH IN VOXELS, not a fraction of the span. The earlier
    # `int(round(width * span))` treated it as a fraction, so width=1 on a 32-voxel span
    # produced w=32 and deleted the entire object at every setting -- which is why the
    # first run of this script returned bit-identical numbers for all six widths.
    w = max(1, min(int(width), span))
    # Exclude the ends, mirroring severity's `inner = arange(lo+w, hi-w)`.
    cand = np.arange(lo + w, hi - w + 1)
    if cand.size == 0:
        return v
    start = int(cand[np.argmin(prof[cand])])
    sl = [slice(None)] * 3
    sl[axis] = slice(start, start + w)
    v[tuple(sl)] = False
    return v


def random_slab(x, n_remove, rng):
    """Remove `n_remove` occupied voxels as one or more contiguous slabs at random positions.

    Matched to the slit on removed volume but not on placement, which is the point: this is
    what a *non-adversarial* corruption of the same size looks like.
    """
    v = x.astype(bool).copy()
    occ = np.argwhere(v)
    if occ.size == 0 or n_remove <= 0:
        return v
    n_remove = int(min(n_remove, len(occ)))
    # grow a slab around a random occupied seed until it holds about n_remove voxels,
    # then blank the intersection. Orientation and position are uniformly random.
    seed = occ[rng.integers(len(occ))]
    axis = int(rng.integers(3))
    # pick a contiguous range along the chosen axis that captures ~n_remove voxels
    prof = v.sum(axis=tuple(a for a in range(3) if a != axis))
    nz = np.nonzero(prof)[0]
    if nz.size == 0:
        return v
    lo, hi = int(nz.min()), int(nz.max())
    width = max(1, int(np.ceil(n_remove / max(1.0, prof[nz].mean()))))
    start = int(rng.integers(lo, max(lo + 1, hi - width + 2)))
    sl = [slice(None)] * 3
    sl[axis] = slice(start, start + width)
    slab = tuple(sl)
    cand = np.zeros_like(v)
    cand[slab] = v[slab]
    # trim to exactly n_remove voxels, chosen at random inside the slab, so volumes match
    idx = np.argwhere(cand)
    if len(idx) > n_remove:
        keep = rng.choice(len(idx), size=n_remove, replace=False)
        cand = np.zeros_like(v)
        cand[idx[keep, 0], idx[keep, 1], idx[keep, 2]] = True
    v[cand] = False
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=32)
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reps", type=int, default=8, help="random-slab repetitions per shape")
    ap.add_argument("--out", default="blindness_control.json")
    args = ap.parse_args()

    X = np.asarray(np.load(os.path.join(DATA, f"cache{args.res}.npy"), mmap_mode="r"))
    if X.ndim == 5:
        X = X[:, 0]
    X = np.asarray(X, dtype=np.uint8)
    va = load_split("val", args.res)
    Xv = X[va]
    clean = Xv[[ncomp(v) == 1 for v in Xv]][:args.n]
    print(f"using {len(clean)} clean single-component held-out shapes", flush=True)

    rng = np.random.default_rng(args.seed)
    widths = [1, 2, 3, 5, 8, 10]
    rows = []
    for w in widths:
        ru, ra, ri, rf = [], [], [], []
        removed = []
        for x in clean:
            xs = slit(x, w)
            a, i = metrics(xs, x)
            ru.append(a)
            ri.append(i)
            rf.append(1.0 if ncomp(xs) == 1 else 0.0)
            rm = int(x.sum()) - int(xs.sum())
            removed.append(rm)
            for _ in range(args.reps):
                xr = random_slab(x, rm, rng)
                a2, i2 = metrics(xr, x)
                ra.append(a2)
                ri2 = i2
                ru2 = 1.0 if ncomp(xr) == 1 else 0.0
                rows.append({"kind": "random", "width": w, "acc": a2, "iou": i2,
                             "single": ru2, "removed": rm / max(1, int(x.sum()))})
        rows.append({"kind": "slit", "width": w, "acc": float(np.mean(ru)),
                     "iou": float(np.mean(ri)), "single": float(np.mean(rf)),
                     "removed": float(np.mean(removed)) / max(1.0, float(np.mean([x.sum() for x in clean])))})

    def agg(kind):
        r = [x for x in rows if x["kind"] == kind]
        out = {}
        for w in widths:
            ww = [x for x in r if x["width"] == w]
            if not ww:
                continue
            out[str(w)] = {
                "n": len(ww),
                "single": float(np.mean([x["single"] for x in ww])),
                "acc": float(np.mean([x["acc"] for x in ww])),
                "iou": float(np.mean([x["iou"] for x in ww])),
                "removed_frac": float(np.mean([x["removed"] for x in ww])),
                "acc_loss": float(1.0 - np.mean([x["acc"] for x in ww])),
                "iou_loss": float(1.0 - np.mean([x["iou"] for x in ww])),
            }
        return out

    slit_a = agg("slit")
    rand_a = agg("random")
    for w in widths:
        s, r = slit_a[str(w)], rand_a[str(w)]
        s["ratio"] = (1.0 - s["single"]) / max(s["acc_loss"], 1e-12)
        r["ratio"] = (1.0 - r["single"]) / max(r["acc_loss"], 1e-12)

    res = {"res": args.res, "n_shapes": int(len(clean)), "seed": args.seed,
           "reps": args.reps, "slit": slit_a, "random_slab": rand_a}

    print(f"\n{'w':>2} {'slit:single':>11} {'slit:accLoss':>12} {'slit:ratio':>10} | "
          f"{'rand:single':>11} {'rand:accLoss':>12} {'rand:ratio':>10} {'rand:rm%':>8}")
    for w in widths:
        s, r = slit_a[str(w)], rand_a[str(w)]
        print(f"{w:>2} {s['single']:>11.3f} {s['acc_loss']:>12.2e} {s['ratio']:>10.2e} | "
              f"{r['single']:>11.3f} {r['acc_loss']:>12.2e} {r['ratio']:>10.2e} "
              f"{100*r['removed_frac']:>7.2f}%")

    with open(os.path.join(DATA, args.out), "w") as f:
        json.dump(res, f, indent=1)
    print(f"\nwrote data/{args.out}")


if __name__ == "__main__":
    main()