"""Is topological corruption a CAPACITY/TRAINING artefact, or a structural property of the
objective?

This is the decisive confound for every result so far. The k-sweep co-varies latent width
with decoder capacity, so "more k -> better reconstruction but same fragmentation" could be
read as "capacity is not the lever". That inference is only valid if capacity is varied
INDEPENDENTLY of k. This script does exactly that at fixed k=16:

    base  in {8, 12, 20, 32}     (decoder/encoder width multiplier -> parameters)
    epochs in {25, 75, 150}      (optimisation budget)

and measures, for each cell:
    - reconstruction IoU and per-voxel accuracy   (does the decoder get objectively better?)
    - reconstruction frac_single                  (does connectivity improve?)
    - Gaussian-oracle frac_single                 (does the induced prior improve?)
    - latent participation ratio                  (is capacity actually being used?)

If connectivity is flat in both base and epochs while IoU rises, then fragmentation is not
an optimisation deficit: it is a property of what the objective asks for. If connectivity
does rise with capacity/training, the paper must instead report that the defect is
reducible by scale, and the claim narrows to "the standard metric cannot see it in the
budget regime practitioners actually use".

Writes data/capacity.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from scipy import ndimage

# The aggregate posterior is a *sample*; every reported statistic must come from
# the SAME draw or the numbers are not reproducible. See stage_a.aggregate_posterior.
POSTERIOR_SEED = 20261128

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
sys.path.insert(0, PROG)
sys.path.insert(0, HERE)

from gd.model import VAE  # noqa: E402
from gd import stage_a  # noqa: E402
from gd.splits import load_split, split_path

DATA = os.path.join(PROG, "data")
RUNS = os.path.join(PROG, "runs")
CONN26 = np.ones((3, 3, 3), dtype=bool)


def census_frac(vox_bool: np.ndarray) -> dict:
    nc = []
    for b in vox_bool:
        b = np.asarray(b) > 0.5
        if b.ndim == 4:
            b = b[0]
        if b.sum() == 0:
            nc.append(0)
            continue
        nc.append(int(ndimage.label(b, structure=CONN26)[1]))
    nc = np.array(nc)
    return {"frac_single": float((nc == 1).mean()),
            "ncomp_mean": float(nc.mean()),
            "ncomp_p90": float(np.percentile(nc, 90))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=32)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bases", nargs="*", type=int, default=[8, 12, 20, 32])
    ap.add_argument("--epochs", nargs="*", type=int, default=[25, 75, 150])
    ap.add_argument("--nsamp", type=int, default=96)
    ap.add_argument("--out", default="capacity.json")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    X = np.asarray(np.load(os.path.join(DATA, f"cache{args.res}.npy"), mmap_mode="r"))
    if X.ndim == 5:
        X = X[:, 0]
    X = np.asarray(X, dtype=np.uint8)
    tr = load_split("train", args.res)
    va = load_split("val", args.res)
    Xtr, Xva = X[tr], X[va]
    Xva_s = Xva[:args.nsamp]

    # corpus reference at this resolution
    ref = census_frac(Xva_s > 0)
    print("corpus reference:", ref, flush=True)

    recs = {"res": args.res, "k": args.k, "seed": args.seed,
            "corpus": ref, "cells": []}

    for base in args.bases:
        for ep in args.epochs:
            t0 = time.time()
            tag = f"cap_res{args.res}_k{args.k}_b{base}_e{ep}_s{args.seed}"
            model, hist = stage_a.train_vae(Xtr, Xva, args.res, args.k, args.seed,
                                            epochs=ep, base=base, beta=0.01,
                                            device=device, log=lambda *a: None)
            nparam = sum(p.numel() for p in model.parameters())
            recon = stage_a.recon_stats(model, Xva_s, device)
            mu, lv, Z = stage_a.aggregate_posterior(model, Xtr, device, seed=POSTERIOR_SEED)
            spec = stage_a.decoder_jacobian_rms(model, Z, device)

            m = Z.mean(0)
            Zc = Z - m
            C = (Zc.T @ Zc) / max(len(Zc) - 1, 1)
            lam, U = torch.linalg.eigh(C.double())
            lam = lam.flip(0).clamp(min=0)
            U = U.flip(1).float()
            sigma = lam.sqrt().float()
            L = U @ torch.diag(torch.clamp(sigma, min=1e-6))
            zg = stage_a.sample_latents("gauss", args.nsamp, args.k, device, mu=m, U=U,
                                        sigma=sigma, gauss_stats=(m, L),
                                        seed=args.seed * 97 + 13)
            with torch.no_grad():
                gb = model.dec(zg.to(device)).float().cpu().numpy()
            if gb.ndim == 5:
                gb = gb[:, 0]
            gcen = census_frac(gb > 0)

            # reconstruction component census: recon_stats returns IoU; recompute masks
            with torch.no_grad():
                rb = []
                for i in range(0, len(Xva_s), 32):
                    xb = torch.from_numpy(np.asarray(Xva_s[i:i + 32])).float().to(device)
                    if xb.ndim == 4:
                        xb = xb.unsqueeze(1)
                    z = model.encode(xb, sample=False)
                    rb.append(model.dec(z).float().cpu().numpy())
                rb = np.concatenate(rb)
                if rb.ndim == 5:
                    rb = rb[:, 0]
            rcen = census_frac(rb > 0)

            rec = {"base": int(base), "epochs": int(ep), "n_params": int(nparam),
                   "train_sec": round(time.time() - t0, 1),
                   "final_bce": float(hist[-1]["bce"]) if hist else None,
                   "recon_iou": float(np.mean(recon[0])),
                   "recon_acc": float(np.mean(recon[1])),
                   "recon_occ": float(np.mean(recon[2])),
                   "participation_ratio": float(spec["participation_ratio"]),
                   "top1_share": float(spec["top1_share"]),
                   "recon_conn": rcen, "gauss_conn": gcen}
            recs["cells"].append(rec)
            print(f"base={base:3d} ep={ep:3d} params={nparam/1e6:6.2f}M "
                  f"iou={rec['recon_iou']:.3f} acc={rec['recon_acc']:.4f} "
                  f"recon_single={rcen['frac_single']:.3f} gauss_single={gcen['frac_single']:.3f} "
                  f"PR={rec['participation_ratio']:.1f} ({rec['train_sec']}s)", flush=True)

            path = os.path.join(DATA, args.out)
            with open(path, "w") as f:
                json.dump(recs, f, indent=1)

    print("wrote", os.path.join(DATA, args.out))


if __name__ == "__main__":
    main()