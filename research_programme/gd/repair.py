"""Is topological corruption repairable after the fact, and at what cost?

The diagnostic finding is that generated geometry is fragmented. The scientific question
that decides whether that matters is:

  Q1  At MATCHED OCCUPANCY, does the deficit survive?  (Otherwise it is just a
      threshold/volume confound and the claim collapses.)
  Q2  Can a post-hoc projection repair it?  Largest-connected-component retention is the
      cheapest possible projection onto the feasible set. If it repairs connectivity while
      destroying most of the object's volume or its diversity, then feasibility is not a
      post-processing problem -- it has to be built into the generator.
  Q3  Does a stronger projection (morphological closing, which can bridge gaps) repair
      connectivity at a defensible volume cost, and does it collapse distinct samples onto
      each other?

Q1 is a controlled comparison. Q2/Q3 are the actionable part: they measure the
validity/diversity trade-off of projection, which is exactly the trade-off a
constraint-preserving generator would have to beat.

Writes data/repair.json.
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


def largest_component(b: np.ndarray) -> np.ndarray:
    """Projection onto the single-component set: keep only the biggest blob."""
    if b.sum() == 0:
        return b
    lab, n = ndimage.label(b, structure=CONN26)
    if n <= 1:
        return b
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return lab == int(sizes.argmax())


def close_gaps(b: np.ndarray, iters: int = 1) -> np.ndarray:
    """Morphological closing: dilate then erode. Bridges sub-voxel gaps."""
    return ndimage.binary_closing(b, structure=CONN26, iterations=iters)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 1.0


def census(vox: np.ndarray) -> dict:
    nc, vol = [], []
    for v in vox:
        b = np.asarray(v) > 0.5
        if b.ndim == 4:
            b = b[0]
        s = int(b.sum())
        vol.append(s)
        if s == 0:
            nc.append(0)
            continue
        _, n = ndimage.label(b, structure=CONN26)
        nc.append(int(n))
    nc = np.array(nc)
    vol = np.array(vol, dtype=float)
    return {"frac_single": float((nc == 1).mean()),
            "ncomp_mean": float(nc.mean()),
            "voxels_mean": float(vol.mean()),
            "empty_frac": float((vol == 0).mean())}


def diversity(vox: np.ndarray) -> dict:
    """Mean pairwise IoU on a 12^3 signature; low IoU = diverse."""
    t = torch.from_numpy(np.asarray(vox, dtype=np.float32))
    if t.ndim == 4:
        t = t.unsqueeze(1)
    sig = torch.nn.functional.adaptive_max_pool3d(t, 12).flatten(1)
    sig = torch.nn.functional.normalize(sig, dim=1)
    S = (sig @ sig.T).numpy()
    n = len(S)
    m = ~np.eye(n, dtype=bool)
    pj = S[m]
    return {"distinct_frac": float(len(np.unique(np.round(sig.numpy(), 6), axis=0)) / max(n, 1)),
            "mean_pair_iou": float(pj.mean()) if n > 1 else 1.0,
            "frac_pairs_gt_098": float((pj > 0.98).mean()) if n > 1 else 1.0}


def logits_recon(model, X, device, bs=32):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(np.asarray(X[i:i + bs])).float().to(device)
            if xb.ndim == 4:
                xb = xb.unsqueeze(1)
            z = model.encode(xb, sample=False)
            out.append(model.dec(z).float().cpu().numpy())
    return np.concatenate(out)[:, 0] if out[0].ndim == 5 else np.concatenate(out)


def logits_gen(model, Z, device, bs=32):
    out = []
    Z = np.asarray(Z, dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(Z), bs):
            out.append(model.dec(torch.from_numpy(Z[i:i + bs]).to(device)).float().cpu().numpy())
    o = np.concatenate(out)
    return o[:, 0] if o.ndim == 5 else o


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
    return m, U, sigma, (m, L), Z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=32)
    ap.add_argument("--nsamp", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--widths", nargs="*", type=int, default=[4, 8, 16, 32, 64])
    ap.add_argument("--close_iters", nargs="*", type=int, default=[1, 2])
    ap.add_argument("--out", default="repair.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    X = np.asarray(np.load(os.path.join(DATA, f"cache{args.res}.npy"), mmap_mode="r"))
    if X.ndim == 5:
        X = X[:, 0]
    X = np.asarray(X, dtype=np.uint8)
    tr = load_split("train", args.res)
    va = load_split("val", args.res)
    Xtr, Xva = X[tr], X[va]

    ref_occ = float(Xva.mean())
    out = {"res": args.res, "nsamp": args.nsamp, "seed": args.seed,
           "corpus_ref": {"occ_mean": ref_occ, **census(Xva[:args.nsamp])},
           "Q1_matched_occ": {}, "Q2_repair": {}, "Q3_closing": {}}
    print("corpus_ref:", out["corpus_ref"], flush=True)

    for k in args.widths:
        tag = f"res{args.res}_k{k}_s{args.seed}"
        vp = os.path.join(PROG, "runs", tag, "vae.pt")
        if not os.path.exists(vp):
            continue
        ck = torch.load(vp, map_location="cpu", weights_only=False)
        model = VAE(res=args.res, base=int(ck.get("base", 12)), latent=k).to(device)
        model.load_state_dict(ck["sd"])
        model.eval()
        m, U, sigma, gs, Ztr = refit(model, Xtr, device)

        rec_logits = logits_recon(model, Xva[:args.nsamp], device)
        zg = stage_a.sample_latents("gauss", args.nsamp, k, device, mu=m, U=U,
                                    sigma=sigma, gauss_stats=gs, seed=args.seed * 97 + 13)
        gen_logits = logits_gen(model, zg.cpu().numpy(), device)

        # ---- Q1: sweep the threshold and report frac_single AT the threshold whose
        # occupancy best matches the corpus (0.030 at 32^3). Matching volume removes the
        # "a lower threshold simply fills the box" confound.
        q1 = {"corpus_occ": ref_occ, "recon": [], "gauss": []}
        for t in np.arange(-1.0, 1.01, 0.05):
            rb = rec_logits > t
            gb = gen_logits > t
            rc, gc = census(rb), census(gb)
            q1["recon"].append({"thr": float(t), "occ": rc["voxels_mean"] / rb[0].size,
                                "frac_single": rc["frac_single"]})
            q1["gauss"].append({"thr": float(t), "occ": gc["voxels_mean"] / gb[0].size,
                                "frac_single": gc["frac_single"]})
        for arm in ("recon", "gauss"):
            best = min(q1[arm], key=lambda r: abs(r["occ"] - ref_occ))
            q1[arm + "_matched"] = best
        out["Q1_matched_occ"][f"k{k}"] = q1
        print(f"Q1 k={k} recon@occ{ref_occ:.4f}: {q1['recon_matched']}", flush=True)
        print(f"Q1 k={k} gauss@occ{ref_occ:.4f}: {q1['gauss_matched']}", flush=True)

        # ---- Q2: largest-component projection at the standard threshold
        gen_b = gen_logits > 0.0
        rec_b = rec_logits > 0.0
        repaired = np.stack([largest_component(b) for b in gen_b])
        repaired_rec = np.stack([largest_component(b) for b in rec_b])
        q2 = {
            "gen_before": {**census(gen_b), **diversity(gen_b)},
            "gen_after": {**census(repaired), **diversity(repaired)},
            "recon_before": {**census(rec_b), **diversity(rec_b)},
            "recon_after": {**census(repaired_rec), **diversity(repaired_rec)},
            "volume_retained": float(repaired.sum() / max(gen_b.sum(), 1)),
            "frac_samples_losing_gt20pct": float(
                np.mean([(a.sum() - b.sum()) / max(a.sum(), 1) > 0.20 for a, b in zip(gen_b, repaired)])),
            "mean_iou_identity": float(np.mean([iou(a, b) for a, b in zip(gen_b, repaired)])),
        }
        out["Q2_repair"][f"k{k}"] = q2
        print(f"Q2 k={k} single {q2['gen_before']['frac_single']:.2f}->{q2['gen_after']['frac_single']:.2f}"
              f" vol_kept {q2['volume_retained']:.2f} iou_ident {q2['mean_iou_identity']:.3f}"
              f" pariou {q2['gen_before']['mean_pair_iou']:.3f}->{q2['gen_after']['mean_pair_iou']:.3f}",
              flush=True)

        # ---- Q3: morphological closing as a stronger projection
        q3 = {}
        for it in args.close_iters:
            cb = np.stack([close_gaps(b, it) for b in gen_b])
            q3[f"iters{it}"] = {"closed": {**census(cb), **diversity(cb)},
                                "volume_ratio": float(cb.sum() / max(gen_b.sum(), 1)),
                                "mean_iou_identity": float(np.mean([iou(a, b) for a, b in zip(gen_b, cb)]))}
            print(f"Q3 k={k} iters={it} single {q3[f'iters{it}']['closed']['frac_single']:.2f}"
                  f" vol {q3[f'iters{it}']['volume_ratio']:.2f}"
                  f" pariou {q3[f'iters{it}']['closed']['mean_pair_iou']:.3f}", flush=True)
        out["Q3_closing"][f"k{k}"] = q3

    path = os.path.join(DATA, args.out)
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()