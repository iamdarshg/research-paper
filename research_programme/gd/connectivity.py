"""Structural-validity analysis: does the generator emit connected airframes?

The historical validity gates measured occupancy, solidity and volume. None of them
measures whether the emitted object is a single connected body -- and a fragmented
"cloud of parts" scores *better* on solidity-per-voxel than a real airframe, because it
puts material where the bounding-box ratio likes it.

This script measures, for every trained (k, seed) checkpoint:

  corpus    the reference distribution, at the same resolution
  recon     the decoder's own output on HELD-OUT shapes (reconstruction)
  gen[..]   free-running samples

separating reconstruction from generation on the SAME axis. If reconstruction is
connected but generation is not, the defect is in the sampler/prior. If reconstruction is
also fragmented, the decoder itself is lossy in connectivity and no sampler can fix it.
That distinction is not available from occupancy or IoU, which is why it was missed.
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
from gd.splits import load_split  # noqa: E402

DATA = os.path.join(PROG, "data")
CONN26 = np.ones((3, 3, 3), dtype=bool)


def structural_stats(vox: np.ndarray) -> dict:
    """Component census for a stack of (n, r, r, r) binary volumes."""
    ncomp, largest_frac, nsmall, total = [], [], [], []
    for v in vox:
        b = np.asarray(v) > 0.5
        if b.ndim == 4:              # drop a stray channel axis (decoder emits (n,1,r,r,r))
            b = b[0]
        s = int(b.sum())
        if s == 0:
            ncomp.append(0)
            largest_frac.append(0.0)
            nsmall.append(0)
            total.append(0)
            continue
        lab, nc = ndimage.label(b, structure=CONN26)
        sizes = np.bincount(lab.ravel())[1:]
        ncomp.append(int(nc))
        largest_frac.append(float(sizes.max() / s))
        # a "particle" is a component smaller than 0.5% of the object: debris, not structure
        nsmall.append(int((sizes < max(2, 0.005 * s)).sum()))
        total.append(s)
    ncomp = np.array(ncomp)
    largest_frac = np.array(largest_frac)
    return {
        "n": int(len(vox)),
        "ncomp_mean": float(ncomp.mean()),
        "ncomp_median": float(np.median(ncomp)),
        "ncomp_p90": float(np.percentile(ncomp, 90)),
        "frac_single_component": float((ncomp == 1).mean()),
        "frac_ncomp_gt1": float((ncomp > 1).mean()),
        "largest_frac_mean": float(largest_frac.mean()),
        "largest_frac_p05": float(np.percentile(largest_frac, 5)),
        "frac_largest_lt_0p9": float((largest_frac < 0.90).mean()),
        "debris_per_sample": float(np.mean(nsmall)),
        # BUGFIX (reviewer M1/M9): decoder output arrives as (n, 1, r, r, r), so vox.shape[1]
        # is the CHANNEL count (1), not the grid edge -- the old denominator was 1 and this
        # column silently reported a voxel COUNT while the corpus reference beside it was a
        # fraction. Use the trailing three axes explicitly.
        "occ_mean": float(np.mean(total) / int(np.prod(vox.shape[-3:]))),
        "empty_frac": float((np.array(total) == 0).mean()),
    }


def decode_latent(model, Z, device, bs=32):
    """Decode LATENTS directly (used for every free-running sampler)."""
    out = []
    Z = np.asarray(Z, dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(Z), bs):
            out.append((model.dec(torch.from_numpy(Z[i:i + bs]).to(device)) > 0).float().cpu().numpy())
    return np.concatenate(out).astype(np.uint8)


def decode_mu(model, X, device, bs=32):
    """Reconstruct through the encoder: z = encode(x) (posterior mean), x_hat = decode(z).

    NOTE: `model.dec` expects LATENTS, not volumes. Passing the volume straight through
    raises a shape error; the earlier version of this function did exactly that.
    """
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(np.asarray(X[i:i + bs])).float().to(device)
            if xb.ndim == 4:
                xb = xb.unsqueeze(1)
            z = model.encode(xb, sample=False)
            out.append((model.dec(z) > 0).float().cpu().numpy())
    return np.concatenate(out).astype(np.uint8)


def rebuild(model, Xtr, device):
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
    return m, U, sigma, (m, L), Z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=32)
    ap.add_argument("--nsamp", type=int, default=128)
    ap.add_argument("--diff_iters", type=int, default=3000)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0])
    ap.add_argument("--widths", nargs="*", type=int, default=[2, 4, 8, 16, 32, 64])
    ap.add_argument("--out", default="connectivity.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    X = np.asarray(np.load(os.path.join(DATA, f"cache{args.res}.npy"), mmap_mode="r"))
    if X.ndim == 5:
        X = X[:, 0]
    X = np.asarray(X, dtype=np.uint8)
    # Route through the single resolution-aware loader. An earlier version re-implemented the
    # fallback here, which silently defeated the guard in gd/splits.py: any res != 32 would have
    # been paired with the 32^3 split. Keeping the copy is what let the bug survive.
    tr = load_split("train", args.res)
    va = load_split("val", args.res)
    Xtr, Xva = X[tr], X[va]

    out = {"res": args.res, "nsamp": args.nsamp, "reference": {}, "rows": []}

    # reference: the corpus itself, at this resolution. Anything measured on generated
    # samples must be read against THIS, not against the 96^3 descriptor table.
    out["reference"]["corpus_train"] = structural_stats(Xtr)
    out["reference"]["corpus_val"] = structural_stats(Xva)
    print("corpus_val:", json.dumps(out["reference"]["corpus_val"], indent=1))

    for k in args.widths:
        for seed in args.seeds:
            tag = f"res{args.res}_k{k}_s{seed}"
            vp = os.path.join(PROG, "runs", tag, "vae.pt")
            if not os.path.exists(vp):
                print(f"skip {tag}")
                continue
            ck = torch.load(vp, map_location="cpu", weights_only=False)
            model = VAE(res=args.res, base=int(ck.get("base", 12)), latent=k).to(device)
            model.load_state_dict(ck["sd"])
            model.eval()
            m, U, sigma, gs, Ztr = rebuild(model, Xtr, device)

            rec = {"k": k, "seed": seed, "tag": tag}
            rec["recon_val"] = structural_stats(decode_mu(model, Xva, device))
            rec["recon_train"] = structural_stats(decode_mu(model, Xtr[:256], device))
            rec["gen"] = {}
            for s in ("mean", "gauss", "raw", "white"):
                if s == "mean":
                    z = stage_a.sample_latents("mean", args.nsamp, k, device, mu=m)
                elif s == "gauss":
                    z = stage_a.sample_latents("gauss", args.nsamp, k, device, mu=m, U=U,
                                               sigma=sigma, gauss_stats=gs, seed=seed * 97 + 13)
                elif s == "raw":
                    d = stage_a.train_diffusion(Ztr, k, seed, iters=args.diff_iters, device=device,
                                                param="raw", mu=m, U=U, sigma=sigma,
                                                log=lambda *a, **kw: None)
                    z = stage_a.sample_latents("raw", args.nsamp, k, device, model=d, mu=m,
                                               seed=seed * 97 + 13)
                else:
                    wp = os.path.join(PROG, "runs", tag, "diff_white.pt")
                    if not os.path.exists(wp):
                        continue
                    wck = torch.load(wp, map_location="cpu", weights_only=False)
                    d = LatentDiffusion(int(wck["dim"]), n_cond=2, steps=200, hidden=512, depth=4).to(device)
                    d.load_state_dict(wck["sd"])
                    d.eval()
                    z = stage_a.sample_latents("white", args.nsamp, k, device, model=d, mu=m,
                                               U=U, sigma=sigma, seed=seed * 97 + 13)
                rec["gen"][s] = structural_stats(decode_latent(model, z.cpu().numpy(), device))
            out["rows"].append(rec)
            rv = rec["recon_val"]
            print(f"k={k:3d} s={seed} recon ncomp={rv['ncomp_mean']:.2f} single={rv['frac_single_component']:.3f}",
                  " ".join(f"{s}:{rec['gen'][s]['ncomp_mean']:.2f}/{rec['gen'][s]['frac_single_component']:.2f}"
                           for s in rec["gen"]), flush=True)

    path = os.path.join(DATA, args.out)
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()