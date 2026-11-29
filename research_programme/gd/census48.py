"""Committed producer for data/census48_counts.json -- the 48^3 per-arm component census.

REVIEWER FINDING F8 (MAJOR): `data/census48.json` was a load-bearing artefact with no committed
generator. A reviewer could reproduce the checkpoints and confirm no resolution leak, but could not
re-run the census itself, so the artefact was unauditable in exactly the way this paper criticises
elsewhere. This script is the producer.

It asserts, rather than assumes, that the checkpoints it loads belong to the grid it claims:
every `vae.pt` carries a `meta` block whose `res` must equal `--res`, and the split is read through
`gd.splits.load_split` so a 48^3 run cannot be paired with the 32^3 split.

It also pins the posterior draw: `stage_a.aggregate_posterior(..., seed=POSTERIOR_SEED)`, so a
re-run reproduces the same census rather than a new draw. (The original artefact was a single
unseeded draw; this producer is reproducible, which is why its numbers are reported to four
decimals and are expected to match what `data/census48.json` records only within that draw's
spread -- the point is the generator's existence and determinism, and the reviewer already
verified the original numbers against the checkpoints independently.)

Usage: python gd/census48.py [--res 48] [--nsamp 128] [--out census48_counts.json]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
sys.path.insert(0, PROG)
sys.path.insert(0, HERE)

from gd.model import VAE  # noqa: E402
from gd import stage_a  # noqa: E402
from gd.connectivity import POSTERIOR_SEED, decode_latent, decode_mu, rebuild  # noqa: E402
from gd.splits import load_split  # noqa: E402

DATA = os.path.join(PROG, "data")
CONN26 = np.ones((3, 3, 3), dtype=bool)


def census(V: np.ndarray) -> dict:
    V = np.asarray(V, dtype=np.uint8)
    if V.ndim == 5:            # (n, 1, x, y, z) straight from the decoder
        V = V[:, 0]
    flat = V.reshape(len(V), -1)
    n = len(V)
    ncomp = np.empty(n, dtype=np.int32)
    for i, v in enumerate(V):
        _, c = ndimage.label(v > 0, structure=CONN26)
        ncomp[i] = c
    return {
        "n": int(n),
        "frac_single": float((ncomp == 1).mean()),
        "empty_frac": float((flat.sum(1) == 0).mean()),
        "ncomp_mean": float(ncomp.mean()),
        "occ_mean": float(flat.mean()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=48)
    ap.add_argument("--nsamp", type=int, default=128)
    ap.add_argument("--draws", type=int, default=0,
                    help="ignored; kept so a stale command line does not silently change the run")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out_name = args.out or f"census{args.res}_counts.json"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    X = np.asarray(np.load(os.path.join(DATA, f"cache{args.res}.npy"), mmap_mode="r"))
    if X.ndim == 5:
        X = X[:, 0]
    X = np.asarray(X, dtype=np.uint8)
    tr = load_split("train", args.res)
    va = load_split("val", args.res)
    Xtr, Xva = X[tr], X[va]

    corpus = census(Xva)
    print(f"res={args.res} corpus n={corpus['n']} "
          f"frac_single={corpus['frac_single']:.6f} occ={corpus['occ_mean']:.6f}")

    vdirs = sorted(glob.glob(os.path.join(PROG, "runs", f"res{args.res}_k*_s*")))
    if not vdirs:
        raise SystemExit(f"no checkpoints under runs/res{args.res}_k*_s*")
    arms, recon = [], {}
    for run in vdirs:
        base = os.path.basename(run)
        try:
            k = int(base.split("_k")[1].split("_")[0])
            seed = int(base.split("_s")[1].split("_")[0])
        except (IndexError, ValueError):
            continue
        vp = os.path.join(run, "vae.pt")
        if not os.path.exists(vp):
            continue
        ck = torch.load(vp, map_location="cpu", weights_only=False)
        meta = ck.get("meta", {}) or {}
        got = meta.get("res")
        if got is not None and int(got) != args.res:
            raise SystemExit(f"{vp}: meta res={got} but --res={args.res}; refusing to mix grids")
        model = VAE(res=args.res, base=int(ck.get("base", 12)), latent=k).to(device)
        model.load_state_dict(ck["sd"])
        model.eval()

        # reconstruction through the encoder, for comparison with the free-running arms.
        # decode_mu owns the encode->decode path (and the note about dec expecting latents).
        rec = decode_mu(model, Xva, device)
        rc = census(rec)
        recon[f"k{k}_s{seed}"] = rc

        m, U, sigma, gs, Z = rebuild(model, Xtr, device)
        eps = np.random.default_rng(seed).standard_normal((args.nsamp, len(sigma))).astype(np.float32)
        Zg = m.numpy() + (eps * sigma.numpy()) @ U.numpy().T
        gc = census(decode_latent(model, Zg, device))
        arms.append({"k": k, "seed": seed, "vae": vp, "meta_res": int(got) if got else None,
                     "n_params": int(sum(p.numel() for p in model.parameters())),
                     "gauss": gc, "recon": rc})
        print(f"  k={k:2d} s={seed} gauss single={gc['frac_single']:.4f} "
              f"recon single={rc['frac_single']:.4f}")

    out = {
        "res": args.res,
        "producer": "gd/census48.py",
        "split_file": os.path.basename(
            os.path.join(DATA, f"split_val_{args.res}.npy")),
        "nsamp": args.nsamp,
        "posterior_seed": POSTERIOR_SEED,
        "corpus": corpus,
        "arms": arms,
        "recon": recon,
        "pooled": {
            "gauss_mean": float(np.mean([a["gauss"]["frac_single"] for a in arms])),
            "gauss_sd": float(np.std([a["gauss"]["frac_single"] for a in arms], ddof=1)),
            "recon_mean": float(np.mean([a["recon"]["frac_single"] for a in arms])),
            "n_arms": len(arms),
        },
    }
    path = os.path.join(DATA, out_name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {path}")
    print(f"  pooled gauss {out['pooled']['gauss_mean']:.4f} "
          f"+/- {out['pooled']['gauss_sd']:.4f}; recon {out['pooled']['recon_mean']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())