"""Robustness of the topological-integrity finding.

Three attacks on our own claim:

  A. THRESHOLD.  The decoder emits logits; we threshold at >0. At 32^3 a thin arm may be
     1.5 voxels wide, so a slightly lower threshold could reconnect fragments without
     changing much volume. If connectivity recovers easily, "the decoder destroys
     topology" is an artifact of the decision rule and must be stated that way.

  B. RESOLUTION.  The corpus reference was measured at 32^3 after 3x3x3 max-pooling.
     Max-pooling is a dilation superset: it can merge components but never split them,
     so a 32^3 reference is optimistically connected. We therefore also report the raw
     96^3 corpus, and reconstruction at 96^3 where the decoder allows it.

  C. ORACLE.  The Gaussian oracle is only meaningful if its samples land where the decoder
     was trained. We measure the Mahalanobis radius of Gaussian samples against the
     empirical distribution of real encoded latents; if the Gaussian sits far outside,
     the oracle is being asked an unfair question and the "prior is not the bottleneck"
     conclusion weakens.

Writes data/robustness.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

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

from gd.model import VAE, LatentDiffusion  # noqa: E402
from gd import stage_a  # noqa: E402
from gd.splits import load_split, split_path

DATA = os.path.join(PROG, "data")
CONN26 = np.ones((3, 3, 3), dtype=bool)


def census(logits: np.ndarray, thr: float) -> dict:
    """Component census of a stack of LOGIT volumes thresholded at `thr`."""
    ncomp, lf, occ = [], [], []
    for v in logits:
        b = np.asarray(v) > thr
        if b.ndim == 4:
            b = b[0]
        s = int(b.sum())
        occ.append(s / b.size)
        if s == 0:
            ncomp.append(0)
            lf.append(0.0)
            continue
        lab, nc = ndimage.label(b, structure=CONN26)
        sizes = np.bincount(lab.ravel())[1:]
        ncomp.append(int(nc))
        lf.append(float(sizes.max() / s))
    nc = np.array(ncomp)
    return {
        "thr": float(thr),
        "ncomp_mean": float(nc.mean()),
        "frac_single": float((nc == 1).mean()),
        "largest_frac_mean": float(np.mean(lf)),
        "occ_mean": float(np.mean(occ)),
    }


def logits_recon(model, X, device, bs=32):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(np.asarray(X[i:i + bs])).float().to(device)
            if xb.ndim == 4:
                xb = xb.unsqueeze(1)
            z = model.encode(xb, sample=False)
            out.append(model.dec(z).float().cpu().numpy())
    return np.concatenate(out)


def logits_gen(model, Z, device, bs=32):
    out = []
    Z = np.asarray(Z, dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(Z), bs):
            out.append(model.dec(torch.from_numpy(Z[i:i + bs]).to(device)).float().cpu().numpy())
    return np.concatenate(out)


def refit(model, Xtr, device):
    mu, lv, Z = stage_a.aggregate_posterior(model, Xtr, device, seed=POSTERIOR_SEED)
    m = Z.mean(0)
    Zc = Z - m
    C = (Zc.T @ Zc) / max(len(Zc) - 1, 1)
    lam, U = torch.linalg.eigh(C.double())
    lam = lam.flip(0).clamp(min=0)
    U = U.flip(1).float()
    sigma = lam.sqrt().float()
    eps = 1e-4 * float(sigma[0]) if float(sigma[0]) > 0 else 1e-6
    L = U @ torch.diag(torch.clamp(sigma, min=eps))
    return m, U, sigma, (m, L), Z, lam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=32)
    ap.add_argument("--nsamp", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--widths", nargs="*", type=int, default=[4, 16, 32, 64])
    ap.add_argument("--thresholds", nargs="*", type=float,
                    default=[-1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 1.0, 2.0])
    ap.add_argument("--out", default="robustness.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    X = np.asarray(np.load(os.path.join(DATA, f"cache{args.res}.npy"), mmap_mode="r"))
    if X.ndim == 5:
        X = X[:, 0]
    X = np.asarray(X, dtype=np.uint8)
    tr = load_split("train", args.res)
    va = load_split("val", args.res)
    Xtr, Xva = X[tr], X[va]

    out = {"res": args.res, "nsamp": args.nsamp, "seed": args.seed,
           "thresholds": args.thresholds, "A_threshold": {}, "C_oracle": {}, "B_resolution": {}}

    # ---- B: raw 96^3 corpus, the honest reference --------------------------------
    raw = np.asarray(np.load(os.path.join(DATA, "cache96.npy"), mmap_mode="r")) \
        if os.path.exists(os.path.join(DATA, "cache96.npy")) else None
    if raw is None:
        # fall back to reading the source .npy files directly (slow, sample only)
        import glob
        fs = sorted(glob.glob(os.path.join(os.path.dirname(PROG), "data",
                                           "aircraftverse_2k", "voxels", "*.npy")))
        rng = np.random.default_rng(args.seed)
        pick = rng.choice(len(fs), size=min(200, len(fs)), replace=False)
        nc96 = []
        for i in pick:
            a = np.load(fs[i]).astype(np.float32)
            if a.ndim == 4:
                a = a[0]
            b = a > 0.5
            lab, n = ndimage.label(b, structure=CONN26)
            nc96.append(int(n))
        nc96 = np.array(nc96)
        out["B_resolution"]["corpus_96"] = {
            "n": int(len(nc96)),
            "frac_single": float((nc96 == 1).mean()),
            "ncomp_mean": float(nc96.mean()),
            "ncomp_max": int(nc96.max()),
            "source": "sampled .npy at 96^3, threshold >0.5",
        }
        print("B corpus_96:", out["B_resolution"]["corpus_96"], flush=True)

    # ---- A + C per width ---------------------------------------------------------
    for k in args.widths:
        tag = f"res{args.res}_k{k}_s{args.seed}"
        vp = os.path.join(PROG, "runs", tag, "vae.pt")
        if not os.path.exists(vp):
            continue
        ck = torch.load(vp, map_location="cpu", weights_only=False)
        model = VAE(res=args.res, base=int(ck.get("base", 12)), latent=k).to(device)
        model.load_state_dict(ck["sd"])
        model.eval()
        m, U, sigma, gs, Ztr, lam = refit(model, Xtr, device)

        # C: how far outside the training cloud does the Gaussian oracle sit?
        Zc = Ztr - m
        # empirical squared Mahalanobis radius using clamped spectrum (same as sampler)
        sig_c = torch.clamp(sigma, min=1e-4 * float(sigma[0]))
        whiten = (Zc @ U) / sig_c            # (n, k) coordinates in eigbasis, unit-variance
        r_real = whiten.pow(2).sum(1).sqrt()
        rng = torch.Generator(device="cpu").manual_seed(args.seed * 7919 + 3)
        eps = torch.randn(args.nsamp * 8, k, generator=rng)
        r_gauss = eps.pow(2).sum(1).sqrt()
        out["C_oracle"][f"k{k}"] = {
            "max_radius_real": float(r_real.max()),
            "p99_radius_real": float(torch.quantile(r_real, 0.99)),
            "median_radius_real": float(r_real.median()),
            "median_radius_gauss": float(r_gauss.median()),
            "p99_radius_gauss": float(torch.quantile(r_gauss, 0.99)),
            "frac_gauss_beyond_real_max": float((r_gauss > r_real.max()).double().mean()),
            "sigma_max": float(sigma[0]),
            "sigma_min": float(sigma[-1]),
            "clamp_ratio": float(1e-4 * float(sigma[0])),
            "n_clamped": int((sigma <= 1e-4 * float(sigma[0])).sum()),
            "eig_ratio_top_bottom": float(sigma[0] / max(float(sigma[-1]), 1e-12)),
        }
        print("C", f"k{k}", out["C_oracle"][f"k{k}"], flush=True)

        # A: threshold sweep
        rec = logits_recon(model, Xva[:args.nsamp], device)
        zg = stage_a.sample_latents("gauss", args.nsamp, k, device, mu=m, U=U,
                                    sigma=sigma, gauss_stats=gs, seed=args.seed * 97 + 13)
        gen = logits_gen(model, zg.cpu().numpy(), device)
        entry = {"recon": [], "gauss": [], "recon_logit": {}, "gauss_logit": {}}
        for t in args.thresholds:
            entry["recon"].append(census(rec, t))
            entry["gauss"].append(census(gen, t))
        entry["recon_logit"] = {
            "mean": float(rec.mean()), "std": float(rec.std()),
            "p01": float(np.percentile(rec, 1)), "p50": float(np.percentile(rec, 50)),
            "p99": float(np.percentile(rec, 99)),
            "at_zero_frac_occupied": float((rec > 0).mean()),
        }
        entry["gauss_logit"] = {
            "mean": float(gen.mean()), "std": float(gen.std()),
            "p01": float(np.percentile(gen, 1)), "p50": float(np.percentile(gen, 50)),
            "p99": float(np.percentile(gen, 99)),
            "at_zero_frac_occupied": float((gen > 0).mean()),
        }
        out["A_threshold"][f"k{k}"] = entry
        print("A", f"k{k}",
              "recon:", [(round(c['thr'], 2), round(c['frac_single'], 2)) for c in entry["recon"]],
              flush=True)
        print("A", f"k{k}",
              "gauss:", [(round(c['thr'], 2), round(c['frac_single'], 2)) for c in entry["gauss"]],
              flush=True)

    path = os.path.join(DATA, args.out)
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()