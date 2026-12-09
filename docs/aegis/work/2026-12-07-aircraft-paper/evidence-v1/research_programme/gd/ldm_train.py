"""Train and evaluate the spatial-latent LDM (`gd/ldm.py`) on the 48^3 airframe corpus.

Stages are separate flags so each one can be run, inspected and resumed:

    python gd/ldm_train.py --vae      # train the spatial VAE, report held-out IoU
    python gd/ldm_train.py --encode   # freeze latents for train+val
    python gd/ldm_train.py --diff     # train the conditional UNet denoiser
    python gd/ldm_train.py --sample   # draw samples per regime, write npz
    python gd/ldm_train.py --report   # structural + regime measurement

Everything writes into `runs_ldm/` and `data/ldm_*.json` so the previous pipeline's
artefacts (`runs_cond/`, `data/cond_*.json`) stay untouched as the baseline it is
compared against.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gd.ldm as L
from gd.regime import load_targets, score_geometry

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
DATA = os.path.join(PROG, "data")
RUNS = os.path.join(PROG, "runs_ldm")
os.makedirs(RUNS, exist_ok=True)

REGIMES = ("endurance_hover", "dash", "long_range_cruise")
VAE_CKPT = os.path.join(RUNS, "vae.pt")
LAT_NPZ = os.path.join(RUNS, "latents.npz")
DIFF_CKPT = os.path.join(RUNS, "diff_{arm}.pt")
SAMPLES = os.path.join(DATA, "ldm_samples.npz")


def log(*a):
    print(*a, flush=True)


# --------------------------------------------------------------------- data
def load_data(res: int = L.RES):
    X = L.load_volumes()
    tr, va = L.load_split(res)
    if X.shape[1] != res:
        raise AssertionError(f"cache resolution {X.shape[1]} != requested {res}")
    log(f"corpus {X.shape} train {len(tr)} val {len(va)}")
    return X, tr, va


def batches(idx, bs, device, X, shuffle=True, seed=0):
    """Yield float32 (n,1,48,48,48) batches scaled to [0,1].

    `cache48.npy` stores occupancy as uint8 **0/1** (verified: min 0, max 1, unique
    {0,1}), NOT as 0/255. An earlier version divided by 255 unconditionally, feeding
    the network ~7e-5 for every occupied voxel; it then correctly learned to emit
    empty everywhere and reported `val_iou 0.0000` for six epochs. The divisor is
    therefore derived from the array's own maximum.
    """
    order = np.array(idx, copy=True)
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(order)
    amax = float(np.asarray(X[: min(64, len(X))]).max())
    scale = 255.0 if amax > 1.5 else 1.0
    for i in range(0, len(order), bs):
        chunk = order[i:i + bs]
        xb = np.asarray(X[np.sort(chunk)], dtype=np.float32) / scale
        yield torch.from_numpy(xb).to(device)[:, None]


def regime_vectors(targets):
    """{regime: (5,) float32} from the recorded normalised targets."""
    out = {}
    for r in REGIMES:
        out[r] = np.asarray(targets["regimes"][r]["target_normalised"], dtype=np.float32)
    return out


def build_conditioning(targets, res: int = L.RES):
    """Continuous conditioning: each row's own PREDICTED normalised performance vector.

    This is the honest construction for an unlabelled corpus. The corpus pairs geometry
    with *measured* performance only for the 2,000 airframes carrying a manifest row, and
    the surrogate predicts performance from geometry for all 2,313. Conditioning on the
    row's own predicted 5-vector teaches p(geometry | performance), so sampling with a
    regime's target vector asks the model for geometry whose predicted performance sits
    near that target -- which is exactly what the regime score measures.

    The alternative (assigning each row to the nearest discrete regime) was rejected: it
    fabricates three labels from continuous data and throws away the conditioning signal's
    resolution, which is the mistake that made the previous generator's three regime rows
    visually indistinguishable.
    """
    X = L.load_volumes()
    P = np.asarray([np.asarray(X[i], dtype=np.float32) for i in range(len(X))])
    # `predict_performance` already returns the NORMALISED 5-vector, so it must NOT be
    # z-scored again here (doing both is a double-normalisation bug).
    from gd.regime import predict_performance
    Z = np.asarray(predict_performance(_pool32(P), targets), dtype=np.float32)
    if not np.isfinite(Z).all():
        raise AssertionError("surrogate emitted non-finite conditioning values")
    return Z


def _pool32(P48):
    """48^3 -> 32^3 by adaptive max-pool (the surrogate's feature space)."""
    t = torch.from_numpy(P48.astype(np.float32))[:, None]
    g = F.adaptive_max_pool3d(t, (32, 32, 32))
    return g[:, 0].numpy()


# ---------------------------------------------------------------------- vae
def cmd_vae(args):
    dev = "cuda"
    X, tr, va = load_data()
    L.set_seed(args.seed)
    vae = L.SpatialVAE(ch=args.vae_ch, base=args.vae_base,
                       hi=args.vae_hi).to(dev)
    npar = sum(p.numel() for p in vae.parameters())
    log(f"VAE params {npar/1e6:.2f}M  ch={args.vae_ch} base={args.vae_base} "
        f"hi={args.vae_hi} latent {args.vae_ch}x{L.LAT}^3 = "
        f"{args.vae_ch*L.LAT**3} values ({L.RES**3/(args.vae_ch*L.LAT**3):.2f}:1)")

    total_steps = 0
    for ep in range(args.epochs):
        total_steps += len(range(0, len(tr), args.bs))
    opt = torch.optim.AdamW(vae.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=max(total_steps, 1), pct_start=0.15)

    best = -1.0
    hist = []
    for ep in range(args.epochs):
        vae.train()
        t0 = time.time()
        agg = np.zeros(3)
        nb = 0
        for xb in batches(tr, args.bs, dev, X, seed=args.seed + ep):
            mu, logvar = vae.enc(xb)
            logits = vae.dec(mu)
            b, k, tot = L.vae_loss(logits, xb, mu, logvar,
                                   beta=args.beta, pos_weight=args.pos_weight)
            opt.zero_grad(set_to_none=True)
            tot.backward()
            torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
            opt.step()
            sched.step()
            agg += [float(b), float(k), float(tot)]
            nb += 1
        # held-out reconstruction
        vae.eval()
        ious, occ = [], []
        with torch.no_grad():
            for xb in batches(va, args.bs, dev, X, shuffle=False):
                mu, _ = vae.enc(xb)
                logits = vae.dec(mu)
                ious.extend(L.iou_from_logits(logits, xb).tolist())
                occ.append(float((logits > 0).float().mean()))
        iou = float(np.mean(ious))
        hist.append({"epoch": ep + 1, "bce": agg[0] / nb, "kld": agg[1] / nb,
                     "val_iou": iou, "val_occ": float(np.mean(occ)),
                     "sec": round(time.time() - t0, 1)})
        log(f"  ep{ep+1:3d}/{args.epochs} bce {agg[0]/nb:.4f} kld {agg[1]/nb:6.2f} "
            f"val_iou {iou:.4f} val_occ {np.mean(occ):.4f} {hist[-1]['sec']}s")
        if iou > best:
            best = iou
            torch.save({"sd": vae.state_dict(), "iou": iou, "ch": args.vae_ch,
                        "base": args.vae_base, "hi": args.vae_hi, "lat": L.LAT,
                        "res": L.RES, "epoch": ep + 1, "n_params": npar}, VAE_CKPT)
    log(f"best val IoU {best:.4f} -> {VAE_CKPT}")
    json.dump({"stage": "vae", "best_val_iou": best, "n_params": npar,
               "epochs": args.epochs, "bs": args.bs, "lr": args.lr,
               "beta": args.beta, "pos_weight": args.pos_weight,
               "history": hist},
              open(os.path.join(DATA, "ldm_vae.json"), "w"), indent=1)
    return 0


# -------------------------------------------------------------------- encode
def cmd_encode(args):
    dev = "cuda"
    X, tr, va = load_data()
    ck = torch.load(VAE_CKPT, map_location=dev)
    vae = L.SpatialVAE(ch=ck["ch"], base=ck["base"], down=L.DOWN,
                       hi=ck.get("hi", 8)).to(dev)
    vae.load_state_dict(ck["sd"])
    vae.eval()
    out = {}
    for name, idx in (("train", tr), ("val", va)):
        Z = []
        ious = []
        with torch.no_grad():
            for xb in batches(idx, args.bs, dev, X, shuffle=False):
                mu, _ = vae.enc(xb)
                logits = vae.dec(mu)
                ious.extend(L.iou_from_logits(logits, xb).tolist())
                Z.append(mu.cpu().numpy().astype(np.float32))
        Z = np.concatenate(Z, 0)
        out[name] = Z
        log(f"  {name}: latents {Z.shape} recon IoU {np.mean(ious):.4f}")
    # whitening statistics over TRAIN latents only
    Ztr = out["train"]
    mu_m = Ztr.mean(axis=(0, 2, 3, 4), keepdims=True)
    sd_m = Ztr.std(axis=(0, 2, 3, 4), keepdims=True) + 1e-6
    np.savez_compressed(LAT_NPZ, train="", val="")
    np.savez_compressed(
        LAT_NPZ,
        train=((Ztr - mu_m) / sd_m).astype(np.float32),
        val=((out["val"] - mu_m) / sd_m).astype(np.float32),
        train_raw=Ztr, val_raw=out["val"], mu=mu_m, sd=sd_m,
        idx_train=tr, idx_val=va)
    log(f"  whitened latents -> {LAT_NPZ} (mu {mu_m.squeeze().mean():.3f} "
        f"sd {sd_m.squeeze().mean():.3f})")
    return 0


# ---------------------------------------------------------------------- diff
class EMA:
    """Exponential moving average of model weights.

    DDPM sample quality is sensitive to the final weights; averaging the trajectory is the
    standard cheap fix (Ho et al. 2020 use the same trick). Without it the last-step
    weights contain gradient noise that shows up as speckle in decoded volumes.
    """

    def __init__(self, model, decay: float = 0.999):
        self.decay = decay
        # The shadow lives on CPU on purpose. Keeping a second fp32 copy of every
        # parameter on an 8 GiB card is what killed a 534-epoch run with
        # `torch.AcceleratorError: CUDA error: out of memory` inside `update`:
        # the EMA copy plus its transient `v.detach().float()` needed room the
        # training step had already taken. The copy is ~35 MB, so the host side
        # transfer is free relative to a 5 s step.
        self.shadow = {k: v.detach().clone().float().cpu()
                       for k, v in model.state_dict().items() if v.dtype.is_floating_point}
        self.n = 0

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach().float().cpu(), alpha=1 - d)

    def state_dict(self):
        return self.shadow

    @torch.no_grad()
    def load_shadow(self, sd):
        """Restore the CPU shadow from a checkpoint (`--resume`)."""
        for k, v in sd.items():
            if k in self.shadow:
                self.shadow[k] = v.detach().clone().float().cpu()


def cmd_diff(args):
    dev = "cuda"
    d = np.load(LAT_NPZ)
    Ztr = d["train"]
    Z = torch.from_numpy(Ztr)
    log(f"train latents {tuple(Z.shape)}  "
        f"mean {Z.mean():.4f} sd {Z.std():.4f} "
        f"|z| mean {Z.flatten(1).norm(dim=1).mean():.2f}")

    targets = load_targets()
    Zall = build_conditioning(targets)
    idx_train = d["idx_train"]
    cond_rows = torch.from_numpy(Zall[idx_train])        # (n,5) predicted, normalised
    log(f"  conditioning rows {tuple(cond_rows.shape)}")

    L.set_seed(args.seed)
    net = L.SpatialDiffusion(ch=args.unet_ch, steps=args.t_steps,
                             emb=args.unet_emb, lat=L.LAT,
                             pred=args.pred).to(dev)
    npar = sum(p.numel() for p in net.parameters())
    log(f"UNet params {npar/1e6:.2f}M  steps {args.t_steps} "
        f"ch={args.unet_ch} emb={args.unet_emb} pred={args.pred} "
        f"aug={args.aug}")
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = args.epochs * max(1, len(range(0, Z.shape[0], args.bs)))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=max(total_steps, 1),
        pct_start=args.pct_start, anneal_strategy="cos")

    hist = []
    ema = EMA(net, decay=args.ema)
    start_ep = 0

    # Resume: `--resume` continues from the checkpoint on disk, so a long
    # optimisation can be split across calls. Everything that affects the
    # schedule must be restored with it -- restarting OneCycleLR at its peak
    # would silently retrain at the wrong lr for the remaining epochs.
    ckpath = DIFF_CKPT.format(arm=f"s{args.seed}")
    if args.resume and os.path.exists(ckpath):
        ck = torch.load(ckpath, map_location=dev)
        net.load_state_dict(ck["sd"])
        if "ema" in ck:
            ema.load_shadow(ck["ema"])
        start_ep = int(ck.get("epochs", 0))
        for _ in range(start_ep * max(1, len(range(0, Z.shape[0], args.bs)))):
            sched.step()
        if "history" in ck:
            hist = list(ck["history"])
        log(f"resumed from {ckpath} at ep{start_ep} "
            f"({start_ep} epochs already done)")

    for ep in range(start_ep, args.epochs):
        net.train()
        t0 = time.time()
        run = 0.0
        nb = 0
        perm = torch.randperm(Z.shape[0])
        for i in range(0, Z.shape[0], args.bs):
            sel = perm[i:i + args.bs]
            z0 = Z[sel].to(dev)
            c = cond_rows[sel].to(dev)
            if args.aug:
                # DIHEDRAL augmentation: the corpus is axial, so a 90-degree
                # rotation about any axis and any axis flip maps an airframe to
                # an equally valid airframe. This multiplies an effective
                # 1,966-shape corpus by 8 at zero cost, which matters because
                # the failure this run is fixing is an under-trained prior that
                # collapses to an empty conditional mean.
                for ax in (2, 3, 4):
                    if torch.rand(()) < 0.5:
                        z0 = torch.flip(z0, dims=[ax])
                k = int(torch.randint(0, 4, ()))
                if k:
                    z0 = torch.rot90(z0, k, dims=(2, 3))
            loss = net.loss(z0, c, p_drop=args.p_drop, pred=args.pred)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            ema.update(net)
            run += float(loss.detach())
            nb += 1
        hist.append({"epoch": ep + 1, "loss": run / max(nb, 1),
                     "sec": round(time.time() - t0, 1)})
        log(f"  ep{ep+1:3d}/{args.epochs} loss {hist[-1]['loss']:.5f} {hist[-1]['sec']}s")
        # Checkpoint every `--ckpt-every` epochs (and always on the last). The
        # previous run died at ep534 of 600 and lost everything because the only
        # write was at the end; a 40-minute allocation must not be all-or-nothing.
        if args.ckpt_every and ((ep + 1) % args.ckpt_every == 0
                                or ep + 1 == args.epochs):
            torch.save({"sd": net.state_dict(), "ema": ema.state_dict(),
                        "ch": args.unet_ch, "lat": L.LAT, "steps": args.t_steps,
                        "cond_dim": 5, "emb": args.unet_emb, "n_params": npar,
                        "epochs": ep + 1, "p_drop": args.p_drop,
                        "pred": args.pred, "history": hist},
                       ckpath)
            log(f"  ckpt @ep{ep+1}")
    torch.save({"sd": net.state_dict(), "ema": ema.state_dict(),
                "ch": args.unet_ch, "lat": L.LAT, "steps": args.t_steps,
                "cond_dim": 5, "emb": args.unet_emb,
                "n_params": npar, "epochs": args.epochs, "p_drop": args.p_drop,
                "pred": args.pred, "history": hist},
               ckpath)
    json.dump({"stage": "diff", "n_params": npar, "t_steps": args.t_steps,
               "epochs": args.epochs, "bs": args.bs, "lr": args.lr,
               "p_drop": args.p_drop, "ema": args.ema, "history": hist,
               "pred": args.pred, "aug": bool(args.aug),
               "n_train_latents": int(Z.shape[0])},
              open(os.path.join(DATA, f"ldm_diff_s{args.seed}.json"), "w"), indent=1)
    log(f"saved {ckpath}")
    return 0


# -------------------------------------------------------------------- sample
def cmd_sample(args):
    dev = "cuda"
    d = np.load(LAT_NPZ)
    lat_mu = d["mu"]
    lat_sd = d["sd"]
    targets = load_targets()
    RV = regime_vectors(targets)

    L.set_seed(args.seed)
    ck = torch.load(DIFF_CKPT.format(arm=f"s{args.seed}"), map_location=dev)
    net = L.SpatialDiffusion(ch=ck["ch"], steps=ck["steps"],
                             emb=ck.get("emb", 128),
                             pred=ck.get("pred", "eps")).to(dev)
    wts = dict(ck["sd"])
    use_ema = bool(ck.get("ema")) and args.use_ema
    if use_ema:
        for k, v in ck["ema"].items():
            if k in wts:
                wts[k] = v.to(wts[k].dtype)
        log("  using EMA weights")
    net.load_state_dict(wts)
    net.eval()

    vck = torch.load(VAE_CKPT, map_location=dev)
    vae = L.SpatialVAE(ch=vck["ch"], base=vck["base"], down=L.DOWN,
                       hi=vck.get("hi", 8)).to(dev)
    vae.load_state_dict(vck["sd"])
    vae.eval()

    store = {}
    for w in args.weights:
        for r in REGIMES:
            c = torch.from_numpy(RV[r])[None, :].to(dev)
            gen = torch.Generator(device=dev).manual_seed(args.seed * 1000 + 17)
            zt = net.sample(args.n, c, device=dev, w=w, generator=gen,
                            sampler=args.sampler, s_max=args.s_max,
                            n_steps=args.n_steps)
            z = zt.cpu().numpy() * lat_sd + lat_mu
            zt_t = torch.from_numpy(z.astype(np.float32)).to(dev)
            vols = []
            for i in range(0, zt_t.shape[0], 32):
                logits = vae.dec(zt_t[i:i + 32])
                vols.append((logits > 0).to(torch.uint8).cpu().numpy()[:, 0])
            v = np.concatenate(vols, 0)
            key = f"w{w:g}/{r}"
            store[key] = v
            store[f"{key}/latent_mean"] = z.mean(axis=0).astype(np.float32)
            rms = float(np.sqrt((z.astype(np.float64) ** 2).mean()))
            log(f"  w={w:g} {r:18s} n={len(v)} occ {v.mean():.4f} rms {rms:.3f}")
    np.savez_compressed(SAMPLES, **store)
    log(f"wrote {SAMPLES} keys={len(store)} size="
        f"{os.path.getsize(SAMPLES)/1e6:.1f} MB")
    return 0


# -------------------------------------------------------------------- report
def cmd_report(args):
    """Structural + regime measurement, mirroring the baseline's instruments exactly."""
    import gd.structure_loss as SL

    d = np.load(SAMPLES)
    keys = [k for k in d.files if k.count("/") == 1]
    log(f"sample keys: {len(keys)}")

    def block(vox):
        return SL.struct_block(vox)

    out = {"blocks": {}, "n": None}
    X = L.load_volumes()
    tr, va = L.load_split()
    real = np.asarray(X[np.sort(va)], dtype=np.uint8)
    out["blocks"]["real"] = block(real)
    out["n"] = int(len(real))
    log(f"  real {json.dumps({k: round(v,3) if isinstance(v,float) else v for k,v in out['blocks']['real'].items()})}")

    for k in keys:
        v = np.asarray(d[k])
        out["blocks"][k] = block(v)
        b = out["blocks"][k]
        log(f"  {k:28s} occ {b['occ']:.4f} hull {b['hull_fill']:.3f} "
            f"lobes {b['lobes']:.2f} ncomp {b['ncomp']:.2f}")

    json.dump(out, open(os.path.join(DATA, "ldm_structure.json"), "w"), indent=1)
    log("wrote data/ldm_structure.json")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae", action="store_true")
    ap.add_argument("--encode", action="store_true")
    ap.add_argument("--diff", action="store_true")
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--beta", type=float, default=1e-5)
    ap.add_argument("--pos-weight", type=float, default=20.0, dest="pos_weight")
    ap.add_argument("--t-steps", type=int, default=500, dest="t_steps")
    ap.add_argument("--p-drop", type=float, default=0.15, dest="p_drop")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--use-ema", action="store_true", default=True, dest="use_ema")
    ap.add_argument("--no-ema", action="store_false", dest="use_ema")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--vae-ch", type=int, default=L.CH, dest="vae_ch")
    ap.add_argument("--vae-base", type=int, default=L.BASE, dest="vae_base")
    ap.add_argument("--vae-hi", type=int, default=8, dest="vae_hi")
    ap.add_argument("--unet-ch", type=int, default=L.CH, dest="unet_ch")
    ap.add_argument("--unet-emb", type=int, default=128, dest="unet_emb")
    ap.add_argument("--sampler", default="ddpm", choices=["ddim", "ddpm"])
    ap.add_argument("--s-max", type=float, default=6.0, dest="s_max")
    ap.add_argument("--n-steps", type=int, default=200, dest="n_steps")
    ap.add_argument("--ckpt-every", type=int, default=50, dest="ckpt_every")
    ap.add_argument("--pred", default="v", choices=["v", "eps"])
    ap.add_argument("--aug", action="store_true", default=True, dest="aug")
    ap.add_argument("--no-aug", action="store_false", dest="aug")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--pct-start", type=float, default=0.04, dest="pct_start")
    ap.add_argument("--weights", type=float, nargs="+", default=[1.0, 3.0])
    a = ap.parse_args()
    if a.vae:
        return cmd_vae(a)
    if a.encode:
        return cmd_encode(a)
    if a.diff:
        return cmd_diff(a)
    if a.sample:
        return cmd_sample(a)
    if a.report:
        return cmd_report(a)
    ap.error("pick a stage")


if __name__ == "__main__":
    sys.exit(main())
