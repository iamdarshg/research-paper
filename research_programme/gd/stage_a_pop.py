"""Regenerate and persist generated populations for distribution-fidelity analysis.

The main sweep records population *statistics* but not the sample arrays themselves. This
script re-derives the arrays from the checkpoints the sweep saved, using the same code path,
seeds and step counts, so that gd/dist_fidelity.py can compute two-sample statistics
(energy distance, per-descriptor Wasserstein-1) against the held-out corpus.

Reproducibility note: the VAE is loaded from runs/<tag>/vae.pt, the whitened denoiser from
diff_white.pt. The raw-latent denoiser was not persisted by the sweep, so it is retrained
here with the identical seed/iterations; that is deterministic given the same seed and code.

Output: research_programme/data/populations.npz keyed by "<tag>_<sampler>".
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
sys.path.insert(0, PROG)
sys.path.insert(0, HERE)

from gd.model import VAE, LatentDiffusion  # noqa: E402
from gd import stage_a  # noqa: E402
from gd.splits import load_split

DATA = os.path.join(PROG, "data")


def rebuild_stats(model, Xtr, device):
    """Delegates to connectivity.rebuild so this archive shares the census's posterior draw.

    This function used to duplicate rebuild() with an UNSEEDED aggregate_posterior call, which
    made populations_s0.npz a different draw of q(z|x) from data/connectivity_all3.json. The
    consequence was invisible until topo_yield.py cross-checked the archive against the census
    and found only 6 of 24 arms agreeing: the two disagreed by up to 0.13 in frac_single purely
    because of RNG. There is exactly one place that owns this computation now.
    """
    from gd.connectivity import rebuild

    m, U, sigma, gs, Z = rebuild(model, Xtr, device)
    return m, U, sigma, gs


def decode(model, z, device, bs=64):
    out = []
    with torch.no_grad():
        for i in range(0, len(z), bs):
            p = (model.dec(z[i:i + bs].to(device)) > 0).float()
            out.append(p.cpu().numpy())
    return np.concatenate(out).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=32)
    ap.add_argument("--nsamp", type=int, default=128)
    ap.add_argument("--diff_iters", type=int, default=3000)
    ap.add_argument("--tags", nargs="*", default=None)
    ap.add_argument("--out", default="populations.npz")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    X = np.asarray(np.load(os.path.join(DATA, f"cache{args.res}.npy"), mmap_mode="r"))
    if X.ndim == 5:
        X = X[:, 0]
    tr_idx = load_split("train", 32)  # 32^3-only analysis; the constant makes that explicit
    Xtr = X[tr_idx]

    runs = os.path.join(PROG, "runs")
    tags = args.tags or sorted(d for d in os.listdir(runs) if d.startswith(f"res{args.res}_"))
    store = {}
    for tag in tags:
        vp = os.path.join(runs, tag, "vae.pt")
        if not os.path.exists(vp):
            print(f"skip {tag}: no vae.pt")
            continue
        ck = torch.load(vp, map_location="cpu", weights_only=False)
        k = int(ck["k"])
        model = VAE(res=args.res, base=int(ck.get("base", 12)), latent=k).to(device)
        model.load_state_dict(ck["sd"])
        model.eval()
        m, U, sigma, gs = rebuild_stats(model, Xtr, device)
        # the denoiser is trained on the aggregate-posterior samples, so we need Z too
        Ztr = stage_a.aggregate_posterior(model, Xtr, device)[2]
        seed = int(tag.rsplit("s", 1)[1])

        print(f"=== {tag} (k={k}) ===", flush=True)

        # deterministic baselines
        store[f"{tag}_mean"] = decode(model, stage_a.sample_latents(
            "mean", args.nsamp, k, device, mu=m), device)
        store[f"{tag}_gauss"] = decode(model, stage_a.sample_latents(
            "gauss", args.nsamp, k, device, mu=m, U=U, sigma=sigma, gauss_stats=gs,
            seed=seed * 97 + 13), device)

        # whitened sampler from the saved checkpoint
        wp = os.path.join(runs, tag, "diff_white.pt")
        if os.path.exists(wp):
            wck = torch.load(wp, map_location="cpu", weights_only=False)
            dw = LatentDiffusion(int(wck["dim"]), n_cond=2, steps=200, hidden=512, depth=4).to(device)
            dw.load_state_dict(wck["sd"])
            dw.eval()
            store[f"{tag}_white"] = decode(model, stage_a.sample_latents(
                "white", args.nsamp, k, device, model=dw, mu=m, U=U, sigma=sigma,
                seed=seed * 97 + 13), device)
        else:
            print(f"  no diff_white.pt for {tag}")

        # raw-latent sampler: retrained deterministically (not persisted by the sweep)
        dr = stage_a.train_diffusion(Ztr, k, seed, iters=args.diff_iters, device=device,
                                     param="raw", mu=m, U=U, sigma=sigma,
                                     log=lambda *a, **kw: None)
        store[f"{tag}_raw"] = decode(model, stage_a.sample_latents(
            "raw", args.nsamp, k, device, model=dr, mu=m, seed=seed * 97 + 13), device)
        for s in ("mean", "gauss", "raw", "white"):
            key = f"{tag}_{s}"
            if key in store:
                v = store[key].reshape(len(store[key]), -1)
                print(f"  {s:6s} occ={v.mean():.4f} distinct={len({r.tobytes() for r in v})/len(v):.3f}",
                      flush=True)

    if store:
        np.savez_compressed(os.path.join(DATA, args.out), **store)
        print(f"wrote {args.out} with {len(store)} populations")
    else:
        print("nothing saved")


if __name__ == "__main__":
    main()