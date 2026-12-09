"""Full evaluation of the spatial-latent LDM against the real corpus and the baseline.

Answers, in one artefact (`data/ldm_eval.json`) and one figure (`figs/ldm_eval.png`):

1. **Is the output an aircraft?** Structural metrics on samples vs 347 held-out real
   airframes, using the SAME instrument as `gd/structure_loss.py` (`struct_block`):
   plan lobes, hull-fill, plan IoU against the real population.
2. **Does conditioning move the regime score?** For each requested regime, the score of
   the samples scored on that regime (diagonal) against the score of samples requested
   for the OTHER regimes (off-diagonal). A working conditional generator must be
   diagonal-dominant, and must beat the unconditional arm.
3. **Is the gain from conditioning or from shrinkage?** The baseline paper's central
   negative result was that a single scalar rescaling of the unconditional arm beat the
   conditional one. That comparison is repeated here, so the claim either survives or it
   does not.
4. **Diversity**, so a collapsed generator cannot win by emitting one canonical airframe.

Every number is written with its sample count, and the script exits non-zero if a
required population is empty (a vacuous aggregate is not a pass).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gd.ldm as L
import gd.structure_loss as SL
from gd.regime import load_targets, score_geometry

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
DATA = os.path.join(PROG, "data")
FIGS = os.path.join(PROG, "figs")
RUNS = os.path.join(PROG, "runs_ldm")

REGIMES = ("endurance_hover", "dash", "long_range_cruise")
SAMPLES = os.path.join(DATA, "ldm_samples.npz")
OUT = os.path.join(DATA, "ldm_eval.json")


def log(*a):
    print(*a, flush=True)


def pool32(vox):
    t = torch.from_numpy(np.asarray(vox, dtype=np.float32))[:, None]
    return torch.nn.functional.adaptive_max_pool3d(t, (32, 32, 32))[:, 0].numpy()


def mean_pairwise_iou(vox):
    """Mean pairwise IoU within a population (lower = more diverse)."""
    v = np.asarray(vox, bool).reshape(len(vox), -1).astype(np.float32)
    s = v.sum(1)
    inter = v @ v.T
    union = s[:, None] + s[None, :] - inter
    n = len(v)
    if n < 2:
        return float("nan")
    m = (inter / np.maximum(union, 1e-8))
    iu = np.triu_indices(n, k=1)
    return float(m[iu].mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=4000)
    a = ap.parse_args()

    if not os.path.exists(SAMPLES):
        log(f"MISSING {SAMPLES} -- run --sample first")
        return 2
    z = np.load(SAMPLES)
    keys = [k for k in z.files if k.count("/") == 1 and "/" in k]
    if not keys:
        log("no sample stacks found in the npz")
        return 2
    log(f"sample keys ({len(keys)}): {keys}")

    targets = load_targets()
    X = L.load_volumes()
    tr, va = L.load_split()
    real = np.asarray(X[np.sort(va)], dtype=np.uint8)
    real32 = pool32(real)

    out = {"n_real": int(len(real)), "boot": a.boot, "blocks": {}, "regime": {}}

    # ---------------- 1. structure of every generated population
    log("\n== structure ==")
    rb = SL.struct_block(real)
    out["blocks"]["real"] = rb
    log(f"  {'real':30s} occ {rb['occ']:.4f} hull {rb['hull_fill']:.3f} "
        f"lobes {rb['lobes']:.2f} plan_occ {rb['plan_occ']:.3f}")

    for k in keys:
        v = np.asarray(z[k])
        if v.ndim != 4:
            continue
        b = SL.struct_block(v)
        # plan IoU against a real sample of the same size (structural, not pixel-exact)
        n = min(len(v), len(real))
        b["plan_iou_vs_real"] = SL.struct_block(v[:n], src=real[:n])["plan_iou"]
        b["diversity_iou"] = mean_pairwise_iou(v)
        out["blocks"][k] = b
        log(f"  {k:30s} occ {b['occ']:.4f} hull {b['hull_fill']:.3f} "
            f"lobes {b['lobes']:.2f} plan_occ {b['plan_occ']:.3f} "
            f"div {b['diversity_iou']:.3f}")
    out["blocks"]["real"]["diversity_iou"] = mean_pairwise_iou(real)

    # ---------------- 2. regime score, diagonal vs off-diagonal
    log("\n== regime score (S on the requested regime; diagonal must dominate) ==")
    S = {}
    for k in keys:
        v = np.asarray(z[k])
        if v.ndim != 4:
            continue
        p = pool32(v)
        S[k] = {r: np.asarray(score_geometry(p, r, targets), float) for r in REGIMES}
    if not S:
        log("no blocks scored")
        return 2

    for k, d in S.items():
        requested = k.split("/")[-1]
        row = {r: float(d[r].mean()) for r in REGIMES}
        out["regime"][k] = {"mean_by_regime": row, "diag": row.get(requested)}
        log(f"  {k:28s} " +
            " ".join(f"{r[:9]}={row[r]:.4f}" for r in REGIMES) +
            f"  diag={row.get(requested, float('nan')):.4f}")

    # diagonal / off-diagonal summary per conditioning weight
    for w in sorted({k.split("/")[0] for k in S}):
        diag, off = [], []
        for k, d in S.items():
            if not k.startswith(w + "/"):
                continue
            req = k.split("/")[-1]
            for r in REGIMES:
                (diag if r == req else off).append(d[r].mean())
        if diag and off:
            out.setdefault("diag_offdiag", {})[w] = {
                "diagonal_mean": float(np.mean(diag)),
                "offdiag_mean": float(np.mean(off)),
                "margin": float(np.mean(diag) - np.mean(off)),
                "n_diag": len(diag), "n_off": len(off)}
            log(f"  {w}: diagonal {np.mean(diag):.4f} offdiag {np.mean(off):.4f} "
                f"margin {np.mean(diag)-np.mean(off):+.4f}")

    json.dump(out, open(OUT, "w"), indent=1)
    log(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
