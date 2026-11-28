"""How uncertain is the Gaussian oracle's connectivity, and what is its actual ceiling?

Reviewer finding C1/C4: the census measured each oracle arm from a single, unseeded draw of
the aggregate posterior, then reported the maximum across eighteen such draws as if it were a
bound on the oracle. It is not. The aggregate posterior q(z) = E_x[q(z|x)] is itself estimated
from a reparameterised sample, and every statistic downstream of it (the mean m, the eigenbasis
U, the per-axis scale sigma, and the oracle's own sampling) is therefore a random variable.

This script measures that randomness properly and reports it the only way that supports a
claim: as a distribution over draws, with a mean, an sd and a maximum.

Two variance sources, measured separately so they can be attributed:

  A_posterior : redraw Z from q(z|x) with R different seeds, rebuilding m/U/sigma each time,
                then draw ONE oracle sample set from each rebuild. This is the full
                "what would another analyst get" variance, and it is what the census captured
                one realisation of.
  B_sampling  : fix the posterior (one seed), then draw R independent oracle sample sets from
                it. This is the oracle's own Monte-Carlo noise at fixed posterior.

Reporting B alone would understate the uncertainty; reporting A alone would confound the
posterior estimate with the sampling noise. Both are written out.

Output: data/oracle_ci.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
DATA = os.path.join(PROG, "data")
sys.path.insert(0, PROG)

from gd import stage_a  # noqa: E402
from gd.model import VAE  # noqa: E402
from gd.connectivity import structural_stats, decode_latent  # noqa: E402
from gd.splits import load_split, split_path


def posterior(model, X, device, seed):
    """Aggregate-posterior draw, deterministic in `seed`."""
    return stage_a.aggregate_posterior(model, X, device, seed=seed)


def moments(Z):
    m = Z.mean(0)
    Zc = Z - m
    C = (Zc.T @ Zc) / max(len(Zc) - 1, 1)
    lam, U = torch.linalg.eigh(C.double())
    lam = lam.flip(0).clamp(min=0)
    U = U.flip(1).float()
    sigma = lam.sqrt().float()
    return m, U, sigma


def gauss_latents(m, U, sigma, n, seed):
    """Draw z ~ N(m, U diag(sigma^2) U^T)."""
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    k = len(sigma)
    eps = torch.randn(n, k, generator=g)
    return m.unsqueeze(0) + (eps * sigma.unsqueeze(0)) @ U.T


def frac_single_of(model, Z, device, thr=0.0):
    """frac_single is defined on a binary volume; the decoder emits logits, so threshold first."""
    vox = decode_latent(model, Z, device)
    if vox.ndim == 5:
        vox = vox[:, 0]
    b = (vox > thr).astype(np.uint8)
    return float(structural_stats(b)["frac_single_component"])


def summarise(vals):
    a = np.asarray(vals, dtype=float)
    return {
        "n": int(a.size),
        "mean": float(a.mean()),
        "sd": float(a.std(ddof=1)) if a.size > 1 else 0.0,
        "min": float(a.min()),
        "max": float(a.max()),
        "p05": float(np.percentile(a, 5)),
        "p95": float(np.percentile(a, 95)),
        "values": [float(v) for v in a],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=32)
    ap.add_argument("--nsamp", type=int, default=128)
    ap.add_argument("--draws", type=int, default=24, help="draws per variance component")
    ap.add_argument("--widths", nargs="*", type=int, default=[2, 4, 8, 16, 32, 64])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--thr", type=float, default=0.0)
    ap.add_argument("--out", default="oracle_ci.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    X = np.asarray(np.load(os.path.join(DATA, f"cache{args.res}.npy"), mmap_mode="r"))
    if X.ndim == 5:
        X = X[:, 0]
    X = np.asarray(X, dtype=np.uint8)
    tr = load_split("train", args.res)
    Xtr = X[tr]

    out = {"res": args.res, "nsamp": args.nsamp, "draws": args.draws,
           "thr": args.thr, "device": device, "rows": []}

    for k in args.widths:
        for seed in args.seeds:
            tag = f"res{args.res}_k{k}_s{seed}"
            vp = os.path.join(PROG, "runs", tag, "vae.pt")
            if not os.path.exists(vp):
                print(f"skip {tag}")
                continue
            t0 = time.time()
            ck = torch.load(vp, map_location="cpu", weights_only=False)
            model = VAE(res=args.res, base=int(ck.get("base", 12)), latent=k).to(device)
            model.load_state_dict(ck["sd"])
            model.eval()

            # A_posterior: rebuild q(z) from a different raw posterior draw each time.
            a_vals = []
            for r in range(args.draws):
                _, _, Z = posterior(model, Xtr, device, seed=1000 * r + 7)
                m, U, sigma = moments(Z)
                Zg = gauss_latents(m, U, sigma, args.nsamp, seed=5000 + r)
                a_vals.append(frac_single_of(model, Zg, device, args.thr))

            # B_sampling: one posterior draw, R independent oracle sample sets.
            _, _, Z = posterior(model, Xtr, device, seed=20261128)
            m, U, sigma = moments(Z)
            b_vals = []
            for r in range(args.draws):
                Zg = gauss_latents(m, U, sigma, args.nsamp, seed=700000 + 13 * r)
                b_vals.append(frac_single_of(model, Zg, device, args.thr))

            rec = {"k": k, "seed": seed, "tag": tag,
                   "A_posterior": summarise(a_vals),
                   "B_sampling": summarise(b_vals),
                   "sec": round(time.time() - t0, 1)}
            out["rows"].append(rec)
            print(f"{tag}  A: mean {rec['A_posterior']['mean']:.3f} "
                  f"sd {rec['A_posterior']['sd']:.3f} max {rec['A_posterior']['max']:.3f} | "
                  f"B: mean {rec['B_sampling']['mean']:.3f} "
                  f"sd {rec['B_sampling']['sd']:.3f} max {rec['B_sampling']['max']:.3f} "
                  f"({rec['sec']}s)")

    # pooled ceiling over every draw of every cell
    allA = [v for r in out["rows"] for v in r["A_posterior"]["values"]]
    allB = [v for r in out["rows"] for v in r["B_sampling"]["values"]]
    out["pooled_A"] = summarise(allA)
    out["pooled_B"] = summarise(allB)
    out["per_cell_mean_max"] = {
        "A_max_of_cell_means": float(np.max([r["A_posterior"]["mean"] for r in out["rows"]])),
        "A_max_of_any_draw": float(np.max(allA)),
        "B_max_of_any_draw": float(np.max(allB)),
    }
    with open(os.path.join(DATA, args.out), "w") as f:
        json.dump(out, f, indent=1)
    print("\npooled A:", {k2: round(v2, 4) for k2, v2 in out["pooled_A"].items()
                          if k2 != "values"})
    print("pooled B:", {k2: round(v2, 4) for k2, v2 in out["pooled_B"].items()
                          if k2 != "values"})
    print("ceiling:", out["per_cell_mean_max"])
    print(f"wrote data/{args.out}")


if __name__ == "__main__":
    main()