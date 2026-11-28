"""Does largest-component projection cost the same on real samplers as on the oracle?

Reviewer finding M3: `gd/repair.py` evaluates Q2 on the *Gaussian oracle*, but the manuscript
described the result as applying to "generated" samples and quoted the oracle's 97.6-99.3%
volume retention. That is the wrong arm for the claim, because the oracle is the best case.
This script applies the identical operator to every arm that was actually recorded --
mean (constant), gauss (oracle), raw (DDPM on centred latents) and white (DDPM on whitened
latents) -- from `data/populations_s0.npz`, which stores the binary volumes at logit > 0.

It also reports, separately, the two things finding M4 says the original report conflated:
  * `empty_frac`     -- samples that are empty, which projection cannot repair at all;
  * `frac_single_nonempty` -- frac_single among the samples that are not empty.
`frac_single` is defined here with ncomp == 1, so an empty volume counts as NOT single, which
is the convention in `gd/connectivity.py` (and the opposite of `gd/stage_a.py`'s `ncomp <= 1`;
the two-module disagreement is finding M4 and is resolved in favour of `== 1` because an empty
volume is the worst possible output on a validity axis, not the best).

Output: data/repair_all.json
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
sys.path.insert(0, PROG)

CONN26 = np.ones((3, 3, 3), dtype=bool)


def ncomp(b):
    if b.sum() == 0:
        return 0
    _, n = ndimage.label(b > 0, structure=CONN26)
    return int(n)


def largest_component(b):
    if b.sum() == 0:
        return b.astype(np.uint8)
    lab, n = ndimage.label(b > 0, structure=CONN26)
    if n <= 1:
        return b.astype(np.uint8)
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return (lab == sizes.argmax()).astype(np.uint8)


def iou(a, b):
    a = a > 0
    b = b > 0
    u = np.logical_or(a, b).sum()
    return 1.0 if u == 0 else float(np.logical_and(a, b).sum() / u)


def census(vox):
    """vox: (n, 1, r, r, r) or (n, r, r, r) binary."""
    if vox.ndim == 5:
        vox = vox[:, 0]
    ncs = np.array([ncomp(v) for v in vox])
    vols = np.array([float(v.sum()) for v in vox])
    denom = int(np.prod(vox.shape[-3:]))
    return {
        "n": int(len(vox)),
        "frac_single": float((ncs == 1).mean()),
        "empty_frac": float((vols == 0).mean()),
        "frac_single_nonempty": float((ncs[vols > 0] == 1).mean()) if (vols > 0).any() else 0.0,
        "ncomp_mean": float(ncs.mean()),
        "ncomp_median": float(np.median(ncs)),
        "occ_mean": float(vols.mean() / denom),
        "voxels_mean": float(vols.mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pops", default="populations_s0.npz")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="repair_all.json")
    args = ap.parse_args()

    d = np.load(os.path.join(DATA, args.pops), allow_pickle=True)
    keys = sorted(d.keys(), key=lambda s: (int(s.split("_k")[1].split("_")[0]),
                                           ["mean", "gauss", "raw", "white"].index(s.split("_")[-1])))
    out = {"source": args.pops, "operator": "largest 26-connected component",
           "frac_single_convention": "ncomp == 1 (empty counts as not single)", "rows": []}

    print(f"{'arm':<34} {'before':>7} {'after':>7} {'volRet':>7} {'iouId':>7} "
          f"{'empty':>6} {'nonempty':>9} {'lose>20%':>9}")
    for key in keys:
        vox = np.asarray(d[key], dtype=np.uint8)
        if vox.ndim == 5:
            vox = vox[:, 0]
        before = census(vox)
        proj = np.stack([largest_component(v) for v in vox]).astype(np.uint8)
        after = census(proj)
        vols_b = np.array([float(v.sum()) for v in vox])
        vols_a = np.array([float(v.sum()) for v in proj])
        ok = vols_b > 0
        vol_ret = float(np.median(vols_a[ok] / vols_b[ok])) if ok.any() else 0.0
        vol_ret_min = float(np.min(vols_a[ok] / vols_b[ok])) if ok.any() else 0.0
        ious = [iou(a, b) for a, b in zip(vox, proj)]
        lose20 = float((vols_a[ok] / vols_b[ok] < 0.80).mean()) if ok.any() else 0.0
        rec = {"arm": key, "before": before, "after": after,
               "vol_retained_median": vol_ret, "vol_retained_min": vol_ret_min,
               "iou_identity_mean": float(np.mean(ious)),
               "iou_identity_min": float(np.min(ious)),
               "frac_lose_gt20pct_volume": lose20}
        out["rows"].append(rec)
        print(f"{key:<34} {before['frac_single']:>7.3f} {after['frac_single']:>7.3f} "
              f"{vol_ret:>7.3f} {float(np.mean(ious)):>7.3f} {before['empty_frac']:>6.3f} "
              f"{before['frac_single_nonempty']:>9.3f} {lose20:>9.3f}")

    # per-sampler summary -- this is what the manuscript must quote
    print("\nper-sampler summary (median over widths of the row medians):")
    summary = {}
    for s in ("mean", "gauss", "raw", "white"):
        rr = [r for r in out["rows"] if r["arm"].endswith("_" + s)]
        if not rr:
            continue
        summary[s] = {
            "frac_single_before_mean": float(np.mean([r["before"]["frac_single"] for r in rr])),
            "frac_single_after_mean": float(np.mean([r["after"]["frac_single"] for r in rr])),
            "vol_retained_median_min": float(np.min([r["vol_retained_median"] for r in rr])),
            "vol_retained_worst": float(np.min([r["vol_retained_min"] for r in rr])),
            "iou_identity_min": float(np.min([r["iou_identity_min"] for r in rr])),
            "empty_frac_max": float(np.max([r["before"]["empty_frac"] for r in rr])),
            "frac_lose_gt20pct_max": float(np.max([r["frac_lose_gt20pct_volume"] for r in rr])),
        }
        print(f"  {s:<6} {summary[s]}")
    out["summary"] = summary
    with open(os.path.join(DATA, args.out), "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote data/{args.out}")


if __name__ == "__main__":
    main()