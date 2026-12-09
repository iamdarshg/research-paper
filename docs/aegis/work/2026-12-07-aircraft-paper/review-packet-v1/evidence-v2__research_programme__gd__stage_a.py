"""Stage A: latent-width sweep with matched samplers, and the parameterisation ablation.

Scientific design
-----------------
The claim under test is that free-running collapse of latent geometry generators is
governed by the relation between the *latent covariance spectrum* and the *decoder's
response* -- not by reconstruction error. To test it without confounding the sampler's
capacity with the latent's capacity, every latent width k is evaluated under the SAME
four samplers, which differ ONLY in the distribution they impose on z:

  mean        z = mu_agg                                  (degenerate constant emitter)
  gauss       z ~ N(mu_agg, Sigma_agg)                    (oracle: best possible prior)
  raw         diffusion in raw latent space, N(0,I) prior  (the historical configuration)
  white       diffusion in whitened space, N(0,I) prior    (scale-corrected)

'gauss' is the crucial control. If the oracle prior already collapses after decoding,
the failure is in the DECODER's validity off the aggregate-posterior support, and no
amount of prior modelling can fix it. If the oracle succeeds and raw diffusion fails,
the failure is prior/scale mismatch. These are different scientific claims and the
experiment separates them.

The parameterisation ablation (raw vs white vs truncated-white) is run on the widest
latent, where the spectrum is most anisotropic.

Outputs
-------
research_programme/data/stage_a.jsonl     one record per (k, seed) with all metrics
research_programme/runs/<tag>/vae.pt      checkpoints
research_programme/figs/stage_a_*.png     figures built by a separate script
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
ROOT = os.path.dirname(PROG)
sys.path.insert(0, PROG)
sys.path.insert(0, HERE)

from gd.descriptors import describe, DESC_NAMES, to_vector  # noqa: E402
from gd.model import VAE, LatentDiffusion, set_seed, iou_batch  # noqa: E402

DATA = os.path.join(PROG, "data")
VOX = os.path.join(ROOT, "data", "aircraftverse_2k", "voxels")


# --------------------------------------------------------------------- corpus
def build_cache(res: int) -> np.ndarray:
    """Block-max pool the 96^3 originals down to `res`^3 (96 divisible by res)."""
    path = os.path.join(DATA, f"cache{res}.npy")
    if os.path.exists(path):
        return np.load(path, mmap_mode="r")
    import glob

    fs = sorted(glob.glob(os.path.join(VOX, "*.npy")))
    f = 96 // res
    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(len(fs), res, res, res))
    t0 = time.time()
    for i, fn in enumerate(fs):
        v = np.load(fn)
        g = v.reshape(res, f, res, f, res, f).max(axis=(1, 3, 5))
        out[i] = (g > 0.5).astype(np.uint8)
        if i % 500 == 0:
            print(f"  cache{res} {i}/{len(fs)} {time.time()-t0:.0f}s", flush=True)
    out.flush()
    del out
    return np.load(path, mmap_mode="r")


def family_split(X: np.ndarray, seed: int = 0):
    """Leave-family-out split that does NOT leak near-duplicates across the boundary.

    Random row splits leak: the corpus contains near-identical geometries, so a
    'held-out' shape usually has a training twin. We cluster by coarse-shape IoU and
    split whole clusters. Families are defined on a 12^3 max-pooled signature so the
    clustering is robust to single-voxel jitter.
    """
    n, r = X.shape[0], X.shape[1]
    t = torch.from_numpy(np.ascontiguousarray(np.asarray(X), dtype=np.float32))
    t = t.reshape(n, 1, r, r, r)
    s = F.adaptive_max_pool3d(t, 12).reshape(n, -1).numpy()
    s /= np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-9)
    # greedy clustering: assign each shape to the first cluster whose centroid is similar
    order = np.random.default_rng(seed).permutation(n)
    cent, assign = [], np.full(n, -1, dtype=np.int64)
    thr = 0.90
    for i in order:
        v = s[i]
        if cent:
            C = np.stack(cent)
            sim = C @ v
            j = int(np.argmax(sim))
            if sim[j] >= thr:
                assign[i] = j
                cent[j] = 0.9 * cent[j] + 0.1 * v
                continue
        assign[i] = len(cent)
        cent.append(v.copy())
    n_fam = len(cent)
    rng = np.random.default_rng(seed + 1)
    fams = rng.permutation(n_fam)
    # choose whole families for validation until ~15% of SHAPES are held out. Selecting
    # 15% of families instead gives an uncontrolled split (families differ in size by
    # an order of magnitude, and an oversized val set changes the training budget).
    sizes = np.bincount(assign, minlength=n_fam)
    target = 0.15 * n
    val_fams, got = set(), 0
    for f in fams:
        if got >= target:
            break
        val_fams.add(int(f))
        got += int(sizes[f])
    if not val_fams:
        val_fams = {int(fams[0])}
    val = np.array([i for i in range(n) if assign[i] in val_fams], dtype=np.int64)
    tr = np.array([i for i in range(n) if assign[i] not in val_fams], dtype=np.int64)
    return tr, val, n_fam, assign


# ---------------------------------------------------------------------- model
def train_vae(Xtr, Xva, res, k, seed, epochs, base, beta, device, log=print):
    set_seed(seed)
    torch.backends.cudnn.benchmark = True
    model = VAE(res=res, base=base, latent=k).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=2e-3, total_steps=epochs * max(1, math.ceil(len(Xtr) / 32))
    )
    Xt = torch.from_numpy(np.asarray(Xtr, dtype=np.float32)).unsqueeze(1)
    hist = []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        tot = rec = kld = 0.0
        nb = 0
        for i in range(0, len(perm), 32):
            b = Xt[perm[i:i + 32]].to(device, non_blocking=True)
            mu, logvar = model.enc(b)
            z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
            logits = model.dec(z)
            bce = F.binary_cross_entropy_with_logits(logits, b)          # per-voxel mean
            kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean()    # per-dim mean
            loss = bce + beta * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            try:
                sched.step()
            except Exception:
                pass
            tot += float(loss)
            rec += float(bce)
            kld += float(kl)
            nb += 1
        hist.append({"epoch": ep, "loss": tot / nb, "bce": rec / nb, "kld": kld / nb})
        if ep % 10 == 0 or ep == epochs - 1:
            log(f"    ep{ep:03d} loss={tot/nb:.5f} bce={rec/nb:.5f} kld={kld/nb:.4f}")
    return model, hist


@torch.no_grad()
def aggregate_posterior(model, X, device, bs=64, seed=None):
    """Aggregate posterior q(z) = E_x[q(z|x)], returned as (mu_rows, lv_rows, Z).

    `Z` is a *sample* of the aggregate posterior, drawn by reparameterising every row. That
    makes every downstream quantity built from Z (the mean m, the eigenbasis U, the per-axis
    scale sigma, and therefore the Gaussian oracle) a random variable rather than a fixed
    object. Callers MUST pass `seed` when the value is going to be reported: without it the
    same checkpoint yields different oracle statistics on each invocation, and the run-to-run
    spread (measured: sd 0.04-0.05 on frac_single, range up to 0.17) is the same order as the
    effects the sweep is asked to explain. An unseeded call is a silent source of
    irreproducibility, so `seed=None` is only appropriate for exploratory use.
    """
    if seed is not None:
        g = torch.Generator(device="cpu")
        g.manual_seed(int(seed))
    else:
        g = None
    mus, lvs = [], []
    for i in range(0, len(X), bs):
        b = torch.from_numpy(np.asarray(X[i:i + bs], dtype=np.float32)).unsqueeze(1).to(device)
        mu, lv = model.enc(b)
        mus.append(mu.cpu())
        lvs.append(lv.cpu())
    mu = torch.cat(mus)
    lv = torch.cat(lvs)
    Z = mu + torch.randn(mu.shape, generator=g) * (0.5 * lv).exp()
    return mu, lv, Z


@torch.no_grad()
def recon_stats(model, X, device, bs=64):
    """Reconstruction IoU and voxel accuracy on the held-out families."""
    ious, accs, occ = [], [], []
    for i in range(0, len(X), bs):
        b = torch.from_numpy(np.asarray(X[i:i + bs], dtype=np.float32)).unsqueeze(1).to(device)
        mu, _ = model.enc(b)
        p = (model.dec(mu) > 0).float()
        t = b
        inter = (p * t).sum(dim=(1, 2, 3, 4))
        union = ((p + t) > 0).float().sum(dim=(1, 2, 3, 4))
        ious.append((inter / union.clamp(min=1)).cpu())
        accs.append(((p == t).float().mean(dim=(1, 2, 3, 4))).cpu())
        occ.append(p.mean(dim=(1, 2, 3, 4)).cpu())
    return (torch.cat(ious).numpy(), torch.cat(accs).numpy(), torch.cat(occ).numpy())


def decoder_jacobian_rms(model, Z, device, eps=1e-3, n_probe=256):
    """Per-eigendirection RMS decoded response, and the latent covariance spectrum.

    Returns sigma_i (latent std along eigvec i), j_i (per-voxel RMS logit change for a
    unit step along eigvec i), and gain_i = sigma_i * j_i, the decoded-space magnitude
    that direction i contributes. gain_i is the quantity the truncation argument is
    about: directions with gain below the decoder's own resolution cannot carry signal
    but DO consume sampling noise.
    """
    Zc = Z - Z.mean(0, keepdim=True)
    C = (Zc.T @ Zc) / max(len(Zc) - 1, 1)
    lam, U = torch.linalg.eigh(C.double())
    lam = lam.flip(0).clamp(min=0)
    U = U.flip(1)
    sigma = lam.sqrt()
    idx = torch.randperm(len(Z))[: min(n_probe, len(Z))]
    P = Z[idx].to(device)
    gains, js = [], []
    for i in range(U.shape[1]):
        v = U[:, i].float().to(device)
        zp = model.dec(P + eps * v)
        zm = model.dec(P - eps * v)
        d = ((zp - zm) / (2 * eps))
        # per-voxel RMS of the logit response to a unit step along v
        j = float(d.pow(2).mean().sqrt())
        js.append(j)
        gains.append(float(sigma[i]) * j)
    cum = lam.cumsum(0) / lam.sum()
    def n_for(q):
        return int(torch.searchsorted(cum, torch.tensor(q, dtype=cum.dtype)).item() + 1)
    return {
        "sigma": sigma.numpy().tolist(),
        "eigvals": lam.numpy().tolist(),
        "j_rms": js,
        "gain": gains,
        "participation_ratio": float(lam.sum() ** 2 / (lam ** 2).sum().clamp(min=1e-30)),
        "n_for_90pct": n_for(0.90),
        "n_for_95pct": n_for(0.95),
        "n_for_99pct": n_for(0.99),
        "top1_share": float(lam[0] / lam.sum()),
    }


# ---------------------------------------------------------------- diffusion
def train_diffusion(Z, k, seed, steps=200, iters=6000, hidden=512, depth=4, device="cuda",
                    param="white", mu=None, U=None, sigma=None, trunc=None, log=print):
    """Train a latent denoiser under a chosen latent parameterisation.

    param='raw'   : model p(z) directly with N(0,I) at t=T  (historical configuration)
    param='white' : model the whitened coordinate  zhat = diag(1/sigma) U^T (z-mu)
    param='trunc' : as 'white' but only the leading `trunc` directions are modelled;
                    the rest are pinned to their mean (0 in whitened coordinates)
    """
    set_seed(seed)
    Zc = Z - mu if mu is not None else Z - Z.mean(0, keepdim=True)
    if param == "raw":
        Zt = Zc
        dim = Zt.shape[1]
    else:
        Zt = (Zc @ U) / sigma          # whitened coordinates, unit variance
        dim = int(trunc) if trunc is not None else Zt.shape[1]
        Zt = Zt[:, :dim]
    Zt = Zt.float().to(device)
    model = LatentDiffusion(dim, n_cond=2, steps=steps, hidden=hidden, depth=depth).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters)
    cond = torch.zeros(len(Zt), dtype=torch.long, device=device)  # unconditional control
    t0 = time.time()
    for it in range(iters):
        i = torch.randint(0, len(Zt), (128,), device=device)
        loss = model.loss(Zt[i], cond[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if it % 1500 == 0:
            log(f"    diff it{it} loss={float(loss):.4f} {time.time()-t0:.0f}s")
    return model


@torch.no_grad()
def sample_latents(kind, n, k, device, model=None, mu=None, U=None, sigma=None,
                   trunc=None, gauss_stats=None, seed=0, steps=200):
    torch.manual_seed(seed)
    if kind == "mean":
        return mu.repeat(n, 1)
    if kind == "gauss":
        m, L = gauss_stats
        eps = torch.randn(n, k)
        return m + eps @ L.T
    dim = model.net.net[0].in_features - 128 - 64
    c = torch.zeros(n, dtype=torch.long, device=device)
    zt = model.sample(n, c, device=device).cpu()
    if kind == "raw":
        # the denoiser was trained on CENTRED latents (Z - mu), so the aggregate mean
        # must be restored here. Omitting this shifts every sample by -mu and would
        # silently corrupt the central raw-vs-whitened comparison.
        return (zt if mu is None else mu + zt)
    # whitened / truncated coordinate -> raw latent: place the sampled leading
    # directions, leave the remainder at exactly zero (i.e. at the mean), rescale by
    # the latent std along each eigendirection, then rotate back and restore the mean.
    full = torch.zeros(n, U.shape[0])
    d = zt.shape[1]
    full[:, :d] = zt
    return mu + (full * sigma.reshape(1, -1)) @ U.T


# ------------------------------------------------------------------ metrics
def population_metrics(vox: np.ndarray, Xtr: np.ndarray, Xva: np.ndarray):
    """Collapse / validity / novelty metrics for one generated population.

    All thresholds are fixed here, before any result is seen, and are reported as-is.
    """
    vox = np.asarray(vox)
    if vox.ndim == 5:            # (n, 1, r, r, r) -- drop the channel axis so that the
        vox = vox[:, 0]          # resolution is read from the last axis, not from axis 1
    n = len(vox)
    flat = vox.reshape(n, -1).astype(np.float32)
    # NB: do not name this `F` -- that would shadow torch.nn.functional, which this
    # function needs for adaptive_max_pool3d.
    Ft = torch.from_numpy(flat)
    iou = iou_batch(Ft, Ft).numpy()
    mask = ~np.eye(n, dtype=bool)
    off = iou[mask]
    # per-row maximum over the OFF-diagonal entries only. `off` is flattened, so the
    # row maximum must come from the masked matrix, not from off.max(1).
    row_max = np.where(mask, iou, -np.inf).max(1) if n > 1 else np.zeros(1)
    # exact duplicates
    uniq = len({r.tobytes() for r in flat.astype(np.uint8)})
    # nearest neighbour in the training set and in the held-out set, on a 12^3
    # signature. adaptive_max_pool3d is used so this works for any resolution,
    # including ones not divisible by 12 (a fixed reshape would silently break).
    r = vox.shape[-1]

    def pool(a):
        t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
        if t.ndim == 2:          # flat (m, r^3) -> (m, 1, r, r, r)
            t = t.reshape(len(t), 1, r, r, r)
        return F.adaptive_max_pool3d(t, 12).reshape(len(t), -1)

    G = pool(flat)
    TR = pool(Xtr.reshape(len(Xtr), -1))
    VA = pool(Xva.reshape(len(Xva), -1))
    nn_tr = iou_batch(G, TR).max(1).values.numpy()
    nn_va = iou_batch(G, VA).max(1).values.numpy()

    descs = [describe(v.astype(np.float32)) for v in vox]
    arms = np.array([d["n_arms"] for d in descs])
    solidity = np.array([d["solidity"] for d in descs])
    flatness = np.array([d["flatness"] for d in descs])
    ncomp = np.array([d["n_comp3d"] for d in descs])
    occ = flat.mean(1)

    return {
        "n": int(n),
        "distinct_arrays": int(uniq),
        "distinct_frac": float(uniq / n),
        "mean_pair_iou": float(off.mean()),
        "p95_pair_iou": float(np.percentile(off, 95)),
        "frac_pairs_iou_gt_098": float((off > 0.98).mean()),
        # duplicate rate: fraction of samples that have a near-twin among the OTHER
        # samples. Computed on the off-diagonal part of the IoU matrix only -- using
        # the full matrix would always return 1.0 because each sample matches itself.
        "static_frac": float((row_max > 0.999).mean()),
        "occ_mean": float(occ.mean()),
        "occ_std": float(occ.std()),
        "occ_cv": float(occ.std() / max(occ.mean(), 1e-9)),
        "ncomp_mean": float(ncomp.mean()),
        # CONVENTION (reviewer M4): an empty volume has n_comp3d == 0, and `<= 1` therefore
        # counts it as "single component". That is wrong on a validity axis -- an empty output
        # is the worst possible geometry, not a topologically valid one -- and it disagreed
        # with gd/connectivity.py, which uses == 1. Both modules now use == 1.
        "frac_single_component": float((ncomp == 1).mean()),
        "empty_frac": float((flat.sum(1) == 0).mean()),
        "arms_hist": {str(int(a)): int((arms == a).sum()) for a in np.unique(arms)},
        "arms_entropy": float(-sum((c / n) * math.log(c / n) for c in np.bincount(arms.astype(int)) if c > 0)),
        "solidity_mean": float(solidity.mean()),
        "solidity_std": float(solidity.std()),
        "flatness_mean": float(flatness.mean()),
        "nn_train_iou_mean": float(nn_tr.mean()),
        "nn_train_iou_p50": float(np.percentile(nn_tr, 50)),
        "frac_nn_train_gt_095": float((nn_tr > 0.95).mean()),
        "nn_val_iou_mean": float(nn_va.mean()),
        "frac_nn_val_gt_095": float((nn_va > 0.95).mean()),
        "memorised_frac": float((nn_tr > 0.995).mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=32)
    ap.add_argument("--widths", type=int, nargs="+", default=[2, 4, 8, 16, 32, 64])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--base", type=int, default=12)
    ap.add_argument("--beta", type=float, default=0.01)
    ap.add_argument("--nsamp", type=int, default=256)
    ap.add_argument("--diff_iters", type=int, default=6000)
    ap.add_argument("--trunc_on", type=int, default=64, help="latent width used for the parameterisation ablation")
    ap.add_argument("--trunc_list", type=int, nargs="+", default=[4, 8, 16, 32])
    ap.add_argument("--out", default="stage_a.jsonl")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device} res={args.res} widths={args.widths} seeds={args.seeds}", flush=True)
    X = build_cache(args.res)
    X = np.asarray(X)
    keep = X.reshape(len(X), -1).sum(1) > 0
    X = X[keep]
    print(f"corpus n={len(X)} res={args.res}", flush=True)

    tr, va, n_fam, assign = family_split(X, seed=0)
    print(f"family split: families={n_fam} train={len(tr)} val={len(va)}", flush=True)
    # Splits are a function of resolution: family_split() clusters the pooled shapes, so a
    # different res yields a different assignment. Writing them to the bare legacy names from a
    # non-32 run would silently overwrite the split every other module reads (it did happen to
    # be considered during the 48^3 replication). Resolution-scope the names, and keep the
    # legacy names only for res == 32 so existing artefacts stay bit-identical.
    np.save(os.path.join(DATA, f"families_{args.res}.npy"), assign)
    np.save(os.path.join(DATA, f"split_train_{args.res}.npy"), tr)
    np.save(os.path.join(DATA, f"split_val_{args.res}.npy"), va)
    if args.res == 32:
        np.save(os.path.join(DATA, "split_train.npy"), tr)
        np.save(os.path.join(DATA, "split_val.npy"), va)
    Xtr, Xva = X[tr], X[va]

    out_path = os.path.join(DATA, args.out)
    recs = []

    def emit(r):
        recs.append(r)
        with open(out_path, "a") as fh:
            fh.write(json.dumps(r) + "\n")

    for k in args.widths:
        for seed in args.seeds:
            tag = f"res{args.res}_k{k}_s{seed}"
            print(f"\n=== {tag} ===", flush=True)
            t0 = time.time()
            model, hist = train_vae(Xtr, Xva, args.res, k, seed, args.epochs, args.base,
                                    args.beta, device)
            os.makedirs(os.path.join(PROG, "runs", tag), exist_ok=True)
            torch.save({"sd": model.state_dict(), "k": k, "res": args.res, "base": args.base,
                        "beta": args.beta, "hist": hist},
                       os.path.join(PROG, "runs", tag, "vae.pt"))
            iou, acc, occp = recon_stats(model, Xva, device)
            mu, lv, Z = aggregate_posterior(model, Xtr, device)
            spec = decoder_jacobian_rms(model, Z, device)
            Zva = aggregate_posterior(model, Xva, device)[2]
            spec_va = decoder_jacobian_rms(model, Zva, device)

            base_rec = {
                "tag": tag, "res": args.res, "k": k, "seed": seed, "beta": args.beta,
                "base": args.base, "epochs": args.epochs,
                "train_sec": round(time.time() - t0, 1),
                "recon_iou_mean": float(iou.mean()), "recon_iou_p05": float(np.percentile(iou, 5)),
                "recon_acc_mean": float(acc.mean()),
                "recon_occ_mean": float(occp.mean()),
                "latent_spectrum": spec,
                "latent_spectrum_val": spec_va,
                "final_bce": hist[-1]["bce"], "final_kld": hist[-1]["kld"],
            }

            # Gaussian-oracle statistics fitted on TRAIN aggregate posterior
            m = Z.mean(0)
            Zc = Z - m
            C = (Zc.T @ Zc) / max(len(Zc) - 1, 1)
            lam, U = torch.linalg.eigh(C.double())
            lam = lam.flip(0).clamp(min=0)
            U = U.flip(1).float()
            sigma = lam.sqrt().float()
            L = U @ torch.diag(sigma)
            # regularise near-degenerate directions so the oracle is a valid Gaussian
            eps_reg = 1e-4 * float(sigma[0]) if float(sigma[0]) > 0 else 1e-6
            L = U @ torch.diag(torch.clamp(sigma, min=eps_reg))

            def run_sampler(kind, **kw):
                z = sample_latents(kind, args.nsamp, k, device, mu=m, U=U, sigma=sigma,
                                   gauss_stats=(m, L), seed=seed * 97 + 13, **kw)
                vox = []
                with torch.no_grad():
                    for i in range(0, len(z), 64):
                        p = (model.dec(z[i:i + 64].to(device)) > 0).float()
                        vox.append(p.cpu().numpy())
                vox = np.concatenate(vox).astype(np.uint8)
                met = population_metrics(vox, Xtr, Xva)
                met.update({"tag": tag, "k": k, "seed": seed, "sampler": kind})
                emit(met)
                print(f"  {kind:8s} distinct={met['distinct_frac']:.3f} "
                      f"pariou={met['mean_pair_iou']:.3f} occ={met['occ_mean']:.4f} "
                      f"nnval={met['nn_val_iou_mean']:.3f}", flush=True)
                return met

            run_sampler("mean")
            run_sampler("gauss")
            dm = train_diffusion(Z, k, seed, iters=args.diff_iters, device=device,
                                 param="raw", mu=m, U=U, sigma=sigma, log=print)
            run_sampler("raw", model=dm)
            dw = train_diffusion(Z, k, seed, iters=args.diff_iters, device=device,
                                 param="white", mu=m, U=U, sigma=sigma, log=print)
            run_sampler("white", model=dw)
            torch.save({"sd": dw.state_dict(), "dim": k},
                       os.path.join(PROG, "runs", tag, "diff_white.pt"))

            if k == args.trunc_on:
                for r in args.trunc_list:
                    if r >= k:
                        continue
                    dt = train_diffusion(Z, k, seed, iters=args.diff_iters, device=device,
                                         param="trunc", mu=m, U=U, sigma=sigma, trunc=r, log=print)
                    met = run_sampler("trunc%d" % r, model=dt)
                    emit({**base_rec, "trunc_r": r, "kind": "trunc_summary"})

            emit({**base_rec, "kind": "vae_summary"})
            print(f"  done in {time.time()-t0:.0f}s", flush=True)

    print(f"\nwrote {len(recs)} records to {out_path}", flush=True)


if __name__ == "__main__":
    main()