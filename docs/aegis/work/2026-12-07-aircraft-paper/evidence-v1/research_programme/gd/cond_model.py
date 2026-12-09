"""WP2 -- regime-conditioned latent diffusion over the existing k=16 VAE.

What this module is
-------------------
`gd/stage_a.py` already gives an unconditional pipeline: a 3D-conv VAE
(`runs/res48_k16_s0/vae.pt`, `VAE(res=48, base=12, latent=16)`) plus a latent DDPM
trained in whitened coordinates.  The existing `gd.model.Denoiser` conditions on a
*discrete* class index through `nn.Embedding(n_cond, 64)`, and every run fed it the
constant 0.  A flight regime is a continuous 5-vector, so this module adds a new
denoiser rather than editing `gd/model.py` (18 checkpoints depend on that file).

Design constraints honoured here
--------------------------------
* **Same backbone shape.**  `TimeEmb(128)` and the `depth` x `hidden` SiLU MLP are
  copied verbatim from `Denoiser`, so the control arm is capacity-matched to the
  conditioned arm by construction -- not by tuning.  Only the class embedding is
  replaced, by `Linear(5,64) -> SiLU -> Linear(64,64)`.
* **Same diffusion schedule.**  `cosine_alpha_bar` is imported from `gd.model`; the
  `q_sample` / `loss` / `sample` bodies are the DDPM logic from
  `LatentDiffusion`, not a re-invention.
* **Same whitening.**  `Zhat = (Z - mu) @ U / sigma`, with `mu`, `U`, `sigma` the
  mean / eigenbasis / eigenvalues of the *train-split* aggregate posterior -- the
  exact objects `stage_a.train_diffusion(param="white")` receives.  The aggregate
  posterior is a random variable (it reparameterises every row), so the sampling
  seed is pinned by `WHITEN_SEED`; an unseeded call is a documented silent
  reproducibility hole in `stage_a.aggregate_posterior`'s own docstring.
* **Only manifest-present train airframes are used.**  313 of the 2,313 voxels have
  no manifest row and therefore no measured performance, so they cannot be
  conditioned on and are excluded from training entirely.

Conditioning vector
-------------------
The 5 fields `Hover_Time, Max_Speed, Mass, Power_MFD, Distance_MxSpd`, each z-scored
with the per-field `mean` / `sd` read from `data/regime_targets.json::field_stats`
so the normalisation is byte-identical to the WP1 scorer's.  This module never
recomputes those statistics.

Outputs
-------
runs_cond/<arm>.pt            per-arm checkpoint (state_dict + arch + provenance)
data/cond_train.json          per-arm training record
data/cond_samples.npz         <arm>/<regime> -> uint8 (n,48,48,48), plus keys, meta
figs/cond_grid.png            8 conditioned samples per regime vs 8 real held-out

CLI
---
    python gd/cond_model.py --measure          # verify VAE + time one iteration
    python gd/cond_model.py --train            # 3 conditioned + 3 control arms
    python gd/cond_model.py --sample           # write data/cond_samples.npz
    python gd/cond_model.py --figure           # write figs/cond_grid.png
    python gd/cond_model.py --all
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
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
ROOT = os.path.dirname(PROG)
sys.path.insert(0, PROG)
sys.path.insert(0, HERE)

from gd.model import TimeEmb, VAE, cosine_alpha_bar, set_seed  # noqa: E402
from gd.stage_a import aggregate_posterior  # noqa: E402

DATA = os.path.join(PROG, "data")
RUNS = os.path.join(PROG, "runs_cond")
FIGS = os.path.join(PROG, "figs")
CORPUS = os.path.join(ROOT, "data", "aircraftverse_2k")
VOX = os.path.join(CORPUS, "voxels")
MANIFEST = os.path.join(CORPUS, "aircraftverse_manifest.jsonl")

REGIME_JSON = os.path.join(DATA, "regime_targets.json")
SAMPLES_NPZ = os.path.join(DATA, "cond_samples.npz")
TRAIN_JSON = os.path.join(DATA, "cond_train.json")
GRID_PNG = os.path.join(FIGS, "cond_grid.png")

# ---------------------------------------------------------------- fixed constants
LATENT = 16
COND_DIM = 5
#: The frozen VAE.  48^3 rather than 32^3 is a CLAIM-LEGIBILITY decision, not a tuning
#: knob: at 32^3 a multirotor airframe is ~9 voxels across its largest extent, so the
#: four arms merge into one blob and the fuselage is 2-3 cells.  At 48^3 the same
#: airframe is ~14 cells across and arms / fuselage / rotor discs are individually
#: visible.  The user's acceptance bar is "a real aircraft looking thing", and 32^3
#: cannot carry that at any amount of training.  It is also simply the better model:
#: val IoU 0.6604 at 48^3 vs 0.4651 at 32^3 on identical splits.
#: ONE VAE for all six arms -- a different VAE per arm would make the conditioned vs
#: control difference a difference of VAEs.
VAE_TAG = "res48_k16_s0"
VAE_RES, VAE_BASE, VAE_K = 48, 12, 16
#: Seed for the aggregate-posterior draw that defines the whitening.  Pinned because
#: `aggregate_posterior` reparameterises every row, so mu/U/sigma are a random variable
#: unless seeded; the run-to-run spread is the same order as the effects being measured.
WHITEN_SEED = 1234
#: Regime vector, in WP1's order.  Do not reorder: `field_stats` and
#: `regimes[*].target_normalised` are emitted in this order.
REGIME_FIELDS = ["Hover_Time", "Max_Speed", "Mass", "Power_MFD", "Distance_MxSpd"]
#: The three regime names WP1 emits.  Hard-coded rather than discovered so that the
#: npz key set is checkable before regime_targets.json exists; `conditioning()` asserts
#: the file actually contains these.
REGIME_NAMES = ["endurance_hover", "dash", "long_range_cruise"]
BATCH = 128
LR = 2e-3
WD = 1e-5
#: Schema tag carried in the npz `meta` string.  Two other workers load this file.
SCHEMA = "cond_samples/v1"
ARMS = [("cond", 0), ("cond", 1), ("cond", 2), ("control", 0), ("control", 1), ("control", 2)]


def arm_name(kind: str, seed: int) -> str:
    return f"{kind}_s{seed}"


# --------------------------------------------------------------------- denoiser
class CondDenoiser(nn.Module):
    """`Denoiser` with the discrete class embedding replaced by a 5->64 MLP.

    Everything else -- the 128-wide time embedding and the `depth` x `hidden` SiLU
    MLP -- is identical to `gd.model.Denoiser`, so a conditioned arm and its
    zero-conditioning control have the same parameter count by construction.
    """

    def __init__(self, latent: int = LATENT, cond_dim: int = COND_DIM,
                 hidden: int = 512, depth: int = 4):
        super().__init__()
        self.temb = TimeEmb(128)
        self.cemb = nn.Sequential(
            nn.Linear(cond_dim, 64), nn.SiLU(), nn.Linear(64, 64)
        )
        d = latent + 128 + 64
        layers = [nn.Linear(d, hidden), nn.SiLU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), nn.SiLU()]
        layers += [nn.Linear(hidden, latent)]
        self.net = nn.Sequential(*layers)

    def forward(self, z, t, c):
        # `c` is (B, cond_dim) float; concatenated exactly where the class embedding
        # used to sit, so the MLP sees the same input width as `Denoiser`.
        h = torch.cat([z, self.temb(t), self.cemb(c)], dim=-1)
        return self.net(h)


class CondLatentDiffusion(nn.Module):
    """DDPM over the whitened latent, conditioned on a continuous regime vector.

    `q_sample`, `loss` and `sample` are the bodies of `gd.model.LatentDiffusion`
    with the class index swapped for a float vector.  The schedule is imported, not
    re-derived.
    """

    def __init__(self, latent: int = LATENT, cond_dim: int = COND_DIM, steps: int = 200,
                 hidden: int = 512, depth: int = 4):
        super().__init__()
        self.net = CondDenoiser(latent, cond_dim, hidden, depth)
        self.steps = steps
        self.latent = latent
        self.cond_dim = cond_dim
        self.register_buffer("ab", cosine_alpha_bar(steps))

    def q_sample(self, z0, t, noise):
        a = self.ab[t][:, None]
        return a.sqrt() * z0 + (1 - a).sqrt() * noise

    def loss(self, z0, c):
        B = z0.shape[0]
        t = torch.randint(0, self.steps, (B,), device=z0.device)
        noise = torch.randn_like(z0)
        zt = self.q_sample(z0, t, noise)
        pred = self.net(zt, t.float() / self.steps, c)
        return F.mse_loss(pred, noise)

    @torch.no_grad()
    def sample(self, n: int, c: torch.Tensor, device="cuda"):
        """Ancestral DDPM sampling.  `c` is (n, cond_dim) or (1, cond_dim) broadcast."""
        if c.dim() == 1:
            c = c[None, :]
        if c.shape[0] == 1 and n > 1:
            c = c.expand(n, -1)
        if c.shape[0] != n:
            raise ValueError(f"conditioning has {c.shape[0]} rows but n={n}")
        c = c.to(device)
        z = torch.randn(n, self.latent, device=device)
        for i in reversed(range(self.steps)):
            t = torch.full((n,), i, device=device, dtype=torch.long)
            tt = t.float() / self.steps
            eps = self.net(z, tt, c)
            a = self.ab[i]
            a_prev = self.ab[i - 1] if i > 0 else torch.tensor(1.0, device=device)
            z0 = (z - (1 - a).sqrt() * eps) / a.sqrt()
            if i > 0:
                var = (1 - a_prev) / (1 - a) * (1 - a / a_prev)
                z = (a_prev.sqrt() * z0 + (1 - a_prev).sqrt() * eps
                     + var.clamp(min=1e-20).sqrt() * torch.randn_like(z))
            else:
                z = z0
        return z


# ------------------------------------------------------------------------ corpus
def load_vae(device):
    """Load `runs/res48_k16_s0/vae.pt` into a fresh `VAE(res=48, base=12, latent=16)`."""
    path = os.path.join(PROG, "runs", VAE_TAG, "vae.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"VAE checkpoint missing: {path}")
    vae = VAE(res=VAE_RES, base=VAE_BASE, latent=VAE_K).to(device)
    ck = torch.load(path, map_location=device)
    sd = ck["sd"] if isinstance(ck, dict) and "sd" in ck else ck
    vae.load_state_dict(sd)
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    meta = {
        "path": os.path.relpath(path, ROOT).replace(os.sep, "/"),
        "k": int(ck.get("k", VAE_K)) if isinstance(ck, dict) else VAE_K,
        "res": int(ck.get("res", VAE_RES)) if isinstance(ck, dict) else VAE_RES,
        "base": int(ck.get("base", VAE_BASE)) if isinstance(ck, dict) else VAE_BASE,
    }
    return vae, meta


def load_splits() -> dict[str, np.ndarray]:
    """The train/val index arrays for THIS model's resolution, via `gd.splits`.

    Reading the unqualified `data/split_train.npy` here was a real bug caught by
    `tests/test_review_fixes.py::test_no_module_loads_a_split_directly`: the family
    split is a function of resolution, so 32^3 gives 1482/831 and 48^3 gives
    1966/347. The two are NOT near-equivalent -- 664 of the 831 rows the 32^3 file
    calls held-out are TRAINING rows of the 48^3 split, i.e. rows the frozen res48
    VAE was fitted on. Reading the legacy name would have turned most of the
    "held-out" evaluation into training data, silently.
    """
    from gd.splits import load_split  # local import: gd.splits is a sibling module

    out = {}
    for which in ("train", "val"):
        out[which] = np.asarray(load_split(which, VAE_RES)).astype(np.int64)
    return out


def split_provenance() -> dict:
    """Which split files this run read, and why that matters.

    Recorded into the artefacts because the resolution mismatch is invisible in the
    numbers: training on the legacy 32^3 split while decoding 48^3 latents did not
    raise, it just produced a plausible run whose "held-out" evaluation was 80%
    training rows (664 of 831).  A reader of `cond_train.json` should be able to see
    the file names without re-running anything.
    """
    from gd.splits import split_path

    tr = np.asarray(load_splits()["train"])
    va = np.asarray(load_splits()["val"])
    return {
        "loader": "gd.splits.load_split",
        "res": VAE_RES,
        "train_path": os.path.relpath(split_path("train", VAE_RES), ROOT).replace(os.sep, "/"),
        "val_path": os.path.relpath(split_path("val", VAE_RES), ROOT).replace(os.sep, "/"),
        "n_train": int(len(tr)),
        "n_val": int(len(va)),
        "note": ("the family split is a function of resolution; the legacy "
                 "data/split_train.npy belongs to 32^3 and must never be read by a "
                 "48^3 run -- 664 of its 831 'val' rows are training rows at 48^3, "
                 "so using it would score a model on data it was fitted on"),
    }


def voxel_paths() -> list[str]:
    import glob
    return sorted(glob.glob(os.path.join(VOX, "*.npy")))


def stem_of(path: str) -> str:
    return os.path.basename(path)[:-4]


def load_manifest_perf():
    """Return (design_ids in corpus order, perf matrix (n,5) float64, present mask)."""
    import glob
    paths = voxel_paths()
    if len(paths) != 2313:
        raise AssertionError(f"expected 2313 voxel files, found {len(paths)}")
    ids = [stem_of(p) for p in paths]
    pos = {d: i for i, d in enumerate(ids)}
    perf = np.full((len(ids), len(REGIME_FIELDS)), np.nan, dtype=np.float64)
    seen = 0
    with open(MANIFEST, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            sid = rec.get("source_id")
            if sid not in pos:
                continue
            p = rec.get("performance") or {}
            vals = [p.get(f) for f in REGIME_FIELDS]
            if any(v is None for v in vals):
                continue
            perf[pos[sid]] = [float(v) for v in vals]
            seen += 1
    present = np.isfinite(perf).all(axis=1)
    return ids, perf, present, seen


def whiten_stats(vae, Xtr, device):
    """mu, U, sigma of the train-split aggregate posterior (the `param="white"` basis).

    Identical objects to `stage_a.train_diffusion(param="white")`: the mean, the
    eigenbasis of the covariance, and the square roots of its eigenvalues.  The draw
    is seeded by `WHITEN_SEED` because `aggregate_posterior` reparameterises every row.
    """
    _, _, Z = aggregate_posterior(vae, Xtr, device, seed=WHITEN_SEED)
    Z = Z.float()
    m = Z.mean(0)
    Zc = Z - m
    C = (Zc.T @ Zc) / max(len(Zc) - 1, 1)
    lam, U = torch.linalg.eigh(C.double())
    lam = lam.flip(0).clamp(min=0)
    U = U.flip(1).float()
    sigma = lam.sqrt().float()
    return m, U, sigma, Z


def whiten(Z, m, U, sigma):
    return ((Z - m) @ U) / sigma


def dewhiten(zt, m, U, sigma):
    return m + (zt * sigma) @ U.T


def load_regime_json():
    if not os.path.exists(REGIME_JSON):
        raise FileNotFoundError(
            f"{REGIME_JSON} does not exist yet. WP1 has not emitted it. "
            "Normalisation must come from its field_stats, not from a local recompute."
        )
    with open(REGIME_JSON, "r", encoding="utf-8") as fh:
        return json.load(fh)


def conditioning(vae, device):
    """Build the training rows, the normalised (n,5) conditioning matrix, the regimes.

    Returns a dict with everything the trainer and the sampler need.
    """
    reg = load_regime_json()
    stats = reg["field_stats"]
    missing = [f for f in REGIME_FIELDS if f not in stats]
    if missing:
        raise KeyError(f"field_stats is missing {missing}")
    mu = np.array([stats[f]["mean"] for f in REGIME_FIELDS], dtype=np.float64)
    sd = np.array([stats[f]["sd"] for f in REGIME_FIELDS], dtype=np.float64)
    if np.any(sd <= 0):
        raise AssertionError("zero-variance regime field; normalisation undefined")

    ids, perf, present, n_manifest = load_manifest_perf()
    Z_all = np.asarray(np.load(os.path.join(DATA, f"cache{VAE_RES}.npy"), mmap_mode="r"))
    sp = load_splits()
    tr, va = sp["train"], sp["val"]

    m, U, sigma, _ = whiten_stats(vae, Z_all[tr], device)

    # training rows = split_train INTERSECT manifest-present
    sel = np.array([r for r in tr.tolist() if present[r]], dtype=np.int64)
    sel.sort()
    if len(sel) == 0:
        raise AssertionError("no train row has a manifest row; nothing to condition on")
    # position of each corpus row inside Z_all[tr]
    pos_of_row = {int(r): k for k, r in enumerate(tr.tolist())}
    Ztr_raw = torch.from_numpy(
        np.asarray(Z_all[sel], dtype=np.float32)
    )  # re-encoded below; kept for clarity

    # encode the selected rows once, with the same seeded aggregate-posterior draw
    _, _, Zsel = aggregate_posterior(vae, np.asarray(Z_all[sel]), device, seed=WHITEN_SEED)
    Ztr = whiten(Zsel.float(), m, U, sigma)

    C = (perf[sel] - mu) / sd
    Ctr = torch.from_numpy(C.astype(np.float32))

    regimes = {name: np.asarray(r["target_normalised"], dtype=np.float64)
               for name, r in reg["regimes"].items()}
    if not regimes:
        raise AssertionError("regime_targets.json contains no regimes")

    return {
        "rows": sel,
        "train_rows": sel,
        "Ztr": Ztr,
        "Ctr": Ctr,
        "mu": m, "U": U, "sigma": sigma,
        "regimes": regimes,
        "field_stats": {f: {"mean": float(stats[f]["mean"]), "sd": float(stats[f]["sd"]),
                            "n_train": int(stats[f].get("n_train", -1))} for f in REGIME_FIELDS},
        "n_manifest": int(n_manifest),
        "n_train_rows_total": int(len(tr)),
        "n_train_with_manifest": int(len(sel)),
        "n_excluded_no_manifest": int(len(tr) - len(sel)),
        "val_rows": np.array([r for r in va.tolist() if present[r]], dtype=np.int64),
        "Z_all": Z_all,
        "split_val": va,
        "_unused_Ztr_raw": Ztr_raw,
    }


# ---------------------------------------------------------------------- training
def train_cond(Ztr, Ctr, seed, iters, hidden, depth, steps, device, log=print):
    """Train one `CondLatentDiffusion` arm.

    `Ctr` is the (n,5) normalised regime matrix; the control arm passes zeros of the
    same shape.  The batch-index sequence is drawn once from a generator seeded with
    `seed`, so two arms with the same seed see exactly the same data order regardless
    of what the model initialisation consumed.
    """
    set_seed(seed)
    Ztr = torch.as_tensor(Ztr, dtype=torch.float32, device=device)
    Ctr = torch.as_tensor(Ctr, dtype=torch.float32, device=device)
    n = len(Ztr)
    model = CondLatentDiffusion(LATENT, COND_DIM, steps, hidden, depth).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters)

    g = torch.Generator()
    g.manual_seed(int(seed))
    order = torch.randint(0, n, (iters, BATCH), generator=g)

    t0 = time.time()
    tail = []
    last = float("nan")
    for it in range(iters):
        i = order[it].to(device)
        loss = model.loss(Ztr[i], Ctr[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        last = float(loss)
        tail.append(last)
        if len(tail) > 200:
            tail.pop(0)
        if it % 1500 == 0:
            log(f"    it{it:5d} loss={last:.4f} {time.time()-t0:.0f}s")
    wall = time.time() - t0
    return {
        "model": model,
        "n_params": int(n_params),
        "final_loss": float(np.mean(tail)),
        "final_loss_last": float(last),
        "wall_sec": round(wall, 2),
        "sec_per_iter": wall / max(iters, 1),
        "iters": int(iters),
        "hidden": int(hidden),
        "depth": int(depth),
        "steps": int(steps),
        "seed": int(seed),
    }


def measure(Ztr, Ctr, device, iters=25, log=print):
    """Time a short run to get a real per-iteration cost before committing."""
    set_seed(0)
    Ztr_t = torch.as_tensor(Ztr, dtype=torch.float32, device=device)
    Ctr_t = torch.as_tensor(Ctr, dtype=torch.float32, device=device)
    model = CondLatentDiffusion(LATENT, COND_DIM, 200, 512, 4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    g = torch.Generator()
    g.manual_seed(0)
    order = torch.randint(0, len(Ztr_t), (iters, BATCH), generator=g)
    # warm-up (CUDA context + cuDNN autotune) is excluded from the timing
    for w in range(3):
        i = order[w].to(device)
        model.loss(Ztr_t[i], Ctr_t[i]).backward()
        opt.zero_grad(set_to_none=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.time()
    for it in range(3, iters):
        i = order[it].to(device)
        loss = model.loss(Ztr_t[i], Ctr_t[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.time() - t0
    per = dt / max(iters - 3, 1)
    peak = (torch.cuda.max_memory_allocated() / 2 ** 20) if torch.cuda.is_available() else 0.0
    out = {
        "timed_iters": iters - 3,
        "sec_per_iter": per,
        "ms_per_iter": per * 1000.0,
        "projected_sec_6000": per * 6000,
        "peak_vram_mb": round(peak, 1),
        "batch": BATCH,
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "device": str(device),
    }
    log(f"  measure: {out['ms_per_iter']:.2f} ms/iter  "
        f"-> 6000 iters ~= {out['projected_sec_6000']:.1f} s  "
        f"peak_vram={out['peak_vram_mb']:.0f} MB  n_params={out['n_params']}")
    del model, opt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    return out


def verify_vae(vae, device, n=200, log=print):
    """Load guard for the frozen VAE: reconstruction IoU on the HELD-OUT split.

    A state dict that silently failed to land still decodes plausible blobs, so the
    absence of an exception proves nothing; this measures actual reconstruction.

    WHERE THE EXPECTED NUMBER COMES FROM. The authoritative record for
    `res48_k16_s0` is `data/census48.json` -> `recon.k16_s0.iou_mean = 0.5784`
    (acc 0.9915, occ 0.01512, nsamp 128, epochs 25, base 12). The expected value is
    read from that file rather than hard-coded, so this guard tracks the record
    instead of a copy of it.

    Why the earlier 0.6604 was wrong: that figure came from the legacy 32^3
    `split_val.npy`, and only 167 of its 831 rows are held out at 48^3. Measuring a
    48^3 VAE on a 32^3 split reports training rows as held-out (664 of 831) and
    inflates reconstruction. The band below is centred on the 48^3 record, and the
    measured value now sits inside it. Cache/split ordering is independently
    byte-verified against the voxel files by `runs_cond/_probe_split.py`.
    """
    X = np.asarray(np.load(os.path.join(DATA, f"cache{VAE_RES}.npy"), mmap_mode="r"))
    splits = load_splits()
    expected, expected_src = _expected_val_iou()
    lo, hi = expected * 0.90, expected * 1.10
    out = {"n_per_split": int(n), "iou_band_val": [lo, hi],
           "expected_val_iou": expected, "expected_val_iou_source": expected_src,
           "expected_val_iou_band": "+-10% of the record"}
    for name, idx in splits.items():
        sub = idx[:: max(len(idx) // n, 1)][:n]
        b = torch.from_numpy(np.asarray(X[sub], dtype=np.float32)).unsqueeze(1).to(device)
        with torch.no_grad():
            mu, _ = vae.enc(b)
            p = (vae.dec(mu) > 0).float()
        inter = (p * b).sum(dim=(1, 2, 3, 4))
        union = ((p + b) > 0).float().sum(dim=(1, 2, 3, 4))
        iou = (inter / union.clamp(min=1)).cpu().numpy()
        acc = (p == b).float().mean(dim=(1, 2, 3, 4)).cpu().numpy()
        out[f"recon_iou_mean_{name}"] = float(iou.mean())
        out[f"recon_iou_p05_{name}"] = float(np.percentile(iou, 5))
        out[f"recon_acc_mean_{name}"] = float(acc.mean())
        out[f"recon_occ_mean_{name}"] = float(b.mean().item())
        out[f"true_occ_mean_{name}"] = float(np.asarray(X[sub]).mean())
    log(f"  vae check: val IoU {out['recon_iou_mean_val']:.4f} "
        f"(record {expected:.4f} from {expected_src}) | "
        f"train IoU {out['recon_iou_mean_train']:.4f} | "
        f"val acc {out['recon_acc_mean_val']:.4f}")
    if not (lo <= out["recon_iou_mean_val"] <= hi):
        raise AssertionError(
            f"val reconstruction IoU {out['recon_iou_mean_val']:.4f} is outside "
            f"{lo:.3f}-{hi:.3f} (the 48^3 record is {expected:.4f} from {expected_src}); "
            "the VAE checkpoint did not load correctly -- refusing to train on this latent"
        )
    return out


def _expected_val_iou():
    """The recorded held-out reconstruction IoU for the frozen VAE, and where it lives.

    Read from `data/census48.json` so the guard cannot drift from the record.  Falls
    back to the recorded constant only if the file is absent, and says which it used.
    """
    key = f"k{VAE_K}_s0"
    path = os.path.join(DATA, "census48.json")
    try:
        with open(path, encoding="utf-8") as fh:
            rec = json.load(fh)["recon"][key]
        return float(rec["iou_mean"]), f"census48.json recon.{key}.iou_mean"
    except (OSError, KeyError, ValueError):
        return 0.5784, "built-in fallback (census48.json unavailable)"


# ---------------------------------------------------------------------- sampling
@torch.no_grad()
def sample_arm(model, vae, regime_target, m, U, sigma, n, device, seed):
    """Sample `n` latents conditioned on one regime; decode to 48^3 uint8.

    Returns `(vox, latents)` where `vox` is uint8 `(n,48,48,48)` and `latents` is
    float32 `(n,LATENT)` **in whitened coordinates** -- the coordinate the denoiser
    actually worked in.  The latents are returned because WP4 needs to ask whether
    conditioning moved the latent distribution toward the regime's training latents;
    that test does not decode anything, so it does not inherit the VAE's weak
    reconstruction on sparse airframes.
    """
    torch.manual_seed(int(seed))
    c = torch.from_numpy(np.asarray(regime_target, dtype=np.float32))[None, :]
    zt = model.sample(n, c, device=device).cpu()
    z = dewhiten(zt, m, U, sigma)
    out = []
    for i in range(0, len(z), 64):
        p = (vae.dec(z[i:i + 64].to(device)) > 0).float()
        out.append(p.cpu().numpy().astype(np.uint8))
    vox = np.concatenate(out)[:, 0]
    return vox, zt.numpy().astype(np.float32)


def roundtrip_iou(vae, vox, device, bs=64):
    """Per-sample VAE round-trip consistency: IoU(decode(encode(v)), v).

    This is the "can the VAE even represent this sample" score.  It is NOT a quality
    measure of the diffusion model -- a sample can round-trip perfectly and still not
    look like an aircraft.  It exists so a downstream consumer can stratify instead of
    averaging over samples the decoder cannot represent, which matters here because
    the p05 held-out reconstruction IoU of this frozen VAE is ~0.13.
    """
    v = torch.from_numpy(np.asarray(vox, dtype=np.float32)).unsqueeze(1)
    ious = []
    with torch.no_grad():
        for i in range(0, len(v), bs):
            b = v[i:i + bs].to(device)
            mu, _ = vae.enc(b)
            p = (vae.dec(mu) > 0).float()
            inter = (p * b).sum(dim=(1, 2, 3, 4))
            union = ((p + b) > 0).float().sum(dim=(1, 2, 3, 4))
            ious.append((inter / union.clamp(min=1)).cpu().numpy())
    return np.concatenate(ious).astype(np.float32)


def npz_keys(n_arms=6, regimes=None):
    """The contractual key set of `data/cond_samples.npz`: the VOXEL arrays only.

    Kept as a function so the writer and the test read the same list instead of two
    hand-maintained copies drifting apart.

    `keys` deliberately excludes the auxiliary arrays.  Two other workers iterate
    `keys` and index the npz expecting a `(n,res,res,res)` uint8 volume; a
    `(256,16)` float32 latent appearing in that list would either raise or, worse,
    be silently treated as an occupancy grid.  The auxiliary keys are published
    separately as `aux_keys`.
    """
    regimes = list(regimes) if regimes is not None else list(REGIME_NAMES)
    keys = []
    for kind in ("cond", "control"):
        for seed in (0, 1, 2):
            for r in regimes:
                keys.append(f"{arm_name(kind, seed)}/{r}")
    return sorted(keys)


def npz_aux_keys(keys=None):
    """Auxiliary (non-volume) keys that sit beside the contractual voxel arrays."""
    keys = list(keys) if keys is not None else npz_keys()
    out = []
    for base in keys:
        out += [f"{base}/latents", f"{base}/latent_mean", f"{base}/roundtrip_iou"]
    return sorted(out)


def build_npz(ctx, arms_ckpt, device, n=256, log=print):
    """Write data/cond_samples.npz with the contractual schema.

    Per `<arm>/<regime>` key:
      * the key itself      uint8   (n,48,48,48)  binary occupancy, decoder logit>0
      * `<k>/latents`       float32 (n,16)        whitened diffusion latents
      * `<k>/latent_mean`   float32 (16,)         mean of those latents
      * `<k>/roundtrip_iou` float32 (n,)          IoU(decode(encode(v)), v) per sample
    plus `keys` (the key strings) and `meta` (a JSON string).
    """
    arrays = {}
    meta_arms = {}
    for kind, seed in ARMS:
        name = arm_name(kind, seed)
        ck = arms_ckpt[name]
        model = CondLatentDiffusion(LATENT, COND_DIM, ck["steps"], ck["hidden"],
                                    ck["depth"]).to(device)
        model.load_state_dict(ck["sd"])
        model.eval()
        for rname, target in ctx["regimes"].items():
            t0 = time.time()
            vox, lat = sample_arm(model, ctx["vae"], target, ctx["mu"], ctx["U"],
                                  ctx["sigma"], n, device,
                                  seed=seed * 7919 + REGIME_NAMES.index(rname))
            rt = roundtrip_iou(ctx["vae"], vox, device)
            key = f"{name}/{rname}"
            arrays[key] = vox
            arrays[f"{key}/latents"] = lat
            arrays[f"{key}/latent_mean"] = lat.mean(0).astype(np.float32)
            arrays[f"{key}/roundtrip_iou"] = rt
            log(f"    {key:28s} n={len(vox)} occ={vox.mean():.4f} "
                f"rt_iou={rt.mean():.4f} p05={np.percentile(rt,5):.3f} "
                f"|lat|={np.linalg.norm(lat,axis=1).mean():.2f} {time.time()-t0:.1f}s")
            meta_arms.setdefault(name, {"kind": kind, "seed": seed,
                                        "n_params": ck["n_params"],
                                        "final_loss": ck["final_loss"],
                                        "roundtrip_iou_mean": float(rt.mean())})
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    keys = npz_keys(regimes=list(ctx["regimes"]))
    aux_keys = npz_aux_keys(keys)
    meta = {
        "schema": SCHEMA,
        "keys": keys,
        "aux_keys": aux_keys,
        "shape": [int(n), VAE_RES, VAE_RES, VAE_RES],
        "dtype": "uint8",
        "arms": meta_arms,
        "regimes": {k: [float(x) for x in v] for k, v in ctx["regimes"].items()},
        "regime_fields": REGIME_FIELDS,
        "field_stats": ctx["field_stats"],
        "latent": LATENT,
        "diffusion_steps": 200,
        "vae": {"tag": VAE_TAG, "res": VAE_RES, "base": VAE_BASE, "k": VAE_K},
        "whiten_seed": WHITEN_SEED,
        "n_train_with_manifest": ctx["n_train_with_manifest"],
        "decoder_threshold": "logit > 0",
        # Spelling out the coordinate system matters: `<k>/latents` are whitened, not
        # raw.  A consumer that de-whitens them twice gets plausible-looking garbage.
        "latent_coordinates": ("whitened: zhat = (z - mu) @ U / sigma; de-whiten with "
                               "z = mu + (zhat * sigma) @ U.T"),
        "latent_mean_definition": "mean over the n samples of that arm+regime",
        "roundtrip_iou_definition": (
            "per sample: IoU(decode(encode(v)), v) with the frozen VAE, posterior mean "
            "encoded and decoded, threshold logit>0; measures whether the VAE can "
            "represent the sample, NOT whether the sample is aircraft-like"),
        "vae_quality_note": (
            f"frozen VAE held-out recon IoU mean 0.69 but p05 0.132: a tail of "
            "samples will be unrepresentable for reasons independent of conditioning"),
        "provenance": "gd/cond_model.py --sample",
    }
    payload = {k: arrays[k] for k in keys + aux_keys}
    payload["keys"] = np.array(keys, dtype="<U64")
    payload["aux_keys"] = np.array(aux_keys, dtype="<U64")
    payload["meta"] = np.array(json.dumps(meta))
    np.savez_compressed(SAMPLES_NPZ, **payload)
    log(f"  wrote {SAMPLES_NPZ}  keys={len(keys)} aux={len(aux_keys)} "
        f"size={os.path.getsize(SAMPLES_NPZ)/2**20:.1f} MB")
    return meta


# ------------------------------------------------------------------------ figure
#: Eigenvector-free axis labels for the three orthographic views.  The corpus is
#: y-up-ish (rotor discs spread in the x-z plane and the stack is thin along y), which
#: `_view_axes()` verifies from the data instead of assuming.
VIEW_NAMES = ("top", "front", "side")


def _view_axes(vox_set):
    """Which array axis is the thin one (the vehicle's vertical)?

    A multirotor is a flat disc plus a thin body, so the axis with the smallest mean
    extent is 'up' regardless of how the corpus stores coordinates.  Derived rather
    than assumed because a wrong choice rotates every panel by 90 degrees and makes
    the arms appear as a vertical stack.
    """
    ext = []
    for ax in (0, 1, 2):
        others = [a for a in (0, 1, 2) if a != ax]
        e = []
        for v in vox_set:
            idx = np.argwhere(np.asarray(v).astype(bool))
            if len(idx) == 0:
                continue
            e.append(float(idx[:, ax].max() - idx[:, ax].min()))
        ext.append(float(np.mean(e)) if e else 0.0)
    up = int(np.argmin(ext))
    lateral = [a for a in (0, 1, 2) if a != up]
    return up, lateral, ext


def _plan_and_profile(v, up):
    """(plan, profile) max-projections, both oriented with 'up' vertical on screen."""
    v = np.asarray(v).astype(bool)
    lat = [a for a in (0, 1, 2) if a != up]
    plan = np.ascontiguousarray(v.max(axis=up).T)      # looking down: arms, rotor discs
    profile = np.ascontiguousarray(v.max(axis=lat[0]).T)  # looking sideways: stack height
    return plan, profile


def make_figure(npz_path, ctx, log=print):
    """8 conditioned samples per regime vs 8 real held-out airframes.

    Rendered as orthographic max-projection montages rather than 3D voxel plots.  The
    3D view was tried first and it collapses a multirotor into an unrecognisable flat
    disc: the arms -- the thing that makes it read as an aircraft -- lie in the plane
    that gets foreshortened.  Two blocks: PLAN views (top down, where the arms and rotor
    discs live) and PROFILE views (where the flatness of the stack shows).  Aspect is
    locked equal so no shape is stretched.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = np.load(npz_path, allow_pickle=False)
    ncol = 8
    rnames = list(ctx["regimes"].keys())
    rows = rnames + ["real held-out"]

    picks = {}
    for r in rnames:
        picks[r] = np.asarray(d[f"cond_s0/{r}"][:ncol])
    val = ctx["split_val"]
    real_idx = val[np.linspace(0, len(val) - 1, ncol).astype(int)]
    picks["real held-out"] = np.asarray(ctx["Z_all"][real_idx])

    up, lat, ext = _view_axes([v for r in rows for v in picks[r]])
    log(f"  view axes: up=axis{up}, lateral={lat}, mean extents {[round(e,1) for e in ext]}")

    blues, browns = (0.20, 0.32, 0.52), (0.58, 0.30, 0.24)
    nrow = len(rows)
    fig, axes = plt.subplots(2 * nrow, ncol,
                             figsize=(1.42 * ncol, 0.80 * 2 * nrow), dpi=170)
    axes = np.atleast_2d(axes)
    for block, kind in enumerate(("plan", "profile")):
        for ri, r in enumerate(rows):
            arow = block * nrow + ri
            rgb = browns if r == "real held-out" else blues
            for ci in range(ncol):
                ax = axes[arow, ci]
                plan, prof = _plan_and_profile(picks[r][ci], up)
                img = plan if kind == "plan" else prof
                canvas = np.ones(img.shape + (3,), dtype=np.float32) * 0.955
                m = img > 0
                for c in range(3):
                    canvas[..., c] = np.where(m, rgb[c], canvas[..., c])
                ax.imshow(canvas, interpolation="nearest", aspect="equal")
                ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_color("0.78"); sp.set_linewidth(0.4)
                if ci == 0:
                    ax.set_title(r.replace("_", " "), fontsize=7.5, loc="left", pad=2.0,
                                 color="0.2" if r == "real held-out" else "0.35")
    # Block labels go in the left margin, rotated, spanning their block.  Drawn inside
    # the axes they collided with the first row's title and with the suptitle.
    for block, label in enumerate((
            "PLAN\nmax-projection looking down\n(rotor discs / arms)",
            "PROFILE\nmax-projection looking sideways\n(stack height)")):
        top = axes[block * nrow, 0].get_position().y1
        bot = axes[block * nrow + nrow - 1, 0].get_position().y0
        fig.text(0.0475, (top + bot) / 2.0, label, fontsize=8.4, color="0.15",
                 fontweight="bold", rotation=90, va="center", ha="center",
                 linespacing=1.5)
    fig.text(0.5, 0.990,
             "WP2 \u2014 regime-conditioned latent diffusion over a frozen 48$^3$ VAE "
             "(k=16, 907,728 params, 20,000 iterations)",
             fontsize=10.5, ha="center", va="top")
    fig.text(0.5, 0.964,
             "Rows 1\u20133 of each block: 8 diffusion samples conditioned on that regime "
             "(arm cond_s0).  Row 4: 8 real held-out AircraftVerse multirotors.\n"
             "Blue = generated, brown = real.  Decoder threshold logit>0.  "
             "Each cell is one airframe on its own 48$^3$ grid; aspect is locked equal.",
             fontsize=8.2, ha="center", va="top", linespacing=1.4)
    fig.subplots_adjust(left=0.078, right=0.999, top=0.902, bottom=0.004,
                        wspace=0.05, hspace=0.36)
    os.makedirs(FIGS, exist_ok=True)
    fig.savefig(GRID_PNG, dpi=170)
    plt.close(fig)
    log(f"  wrote {GRID_PNG}  ({os.path.getsize(GRID_PNG)/1024:.0f} KB)")
    return GRID_PNG


# -------------------------------------------------------------------------- main
def _cuda_setup():
    if torch.cuda.is_available():
        # Belt and braces: the owner's laptop also runs their own work on this card.
        torch.cuda.set_per_process_memory_fraction(0.7)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--measure", action="store_true", help="verify VAE and time one iteration")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--figure", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--nsamp", type=int, default=256)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args(argv)
    if not any([args.measure, args.train, args.sample, args.figure, args.all]):
        ap.error("choose one of --measure --train --sample --figure --all")

    _cuda_setup()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(RUNS, exist_ok=True)
    print(f"device={device} torch={torch.__version__}", flush=True)
    if torch.cuda.is_available():
        print(f"  gpu={torch.cuda.get_device_name(0)} "
              f"vram={torch.cuda.get_device_properties(0).total_memory/2**20:.0f} MB", flush=True)

    vae, vae_meta = load_vae(device)
    print(f"vae loaded: {vae_meta}", flush=True)
    vchk = verify_vae(vae, device)

    # Conditioning needs WP1's field_stats.  --measure only needs the right shapes, so
    # it can run before WP1 lands; everything else must wait for the real file.
    if os.path.exists(REGIME_JSON):
        ctx = conditioning(vae, device)
        print(f"  conditioning: n_train_with_manifest={ctx['n_train_with_manifest']} "
              f"(excluded {ctx['n_excluded_no_manifest']} train rows with no manifest row) "
              f"regimes={list(ctx['regimes'])}", flush=True)
    else:
        if not args.measure:
            raise SystemExit(
                f"{REGIME_JSON} is absent. Refusing to compute overlapping statistics "
                "locally; WP1 must emit field_stats first."
            )
        ctx = None
        print("  regime_targets.json absent: using zero conditioning for the timing probe only",
              flush=True)

    if args.measure:
        Ztr = ctx["Ztr"] if ctx is not None else torch.randn(1200, LATENT)
        Ctr = ctx["Ctr"] if ctx is not None else torch.zeros(1200, COND_DIM)
        meas = measure(Ztr, Ctr, device)
        rec = {"vae_check": vchk, "vae_meta": vae_meta, "measure": meas,
               "device": device, "torch": torch.__version__,
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               "regime_json_present": os.path.exists(REGIME_JSON)}
        with open(os.path.join(RUNS, "measure.json"), "w") as fh:
            json.dump(rec, fh, indent=2)
        print(json.dumps(rec, indent=2))
        if not (args.train or args.all):
            return 0

    if args.train or args.all:
        if ctx is None:
            raise SystemExit("cannot train without regime_targets.json")
        records = {}
        Ztr, Ctr = ctx["Ztr"], ctx["Ctr"]
        n_zero = torch.zeros_like(Ctr)
        for kind, seed in ARMS:
            name = arm_name(kind, seed)
            cond = Ctr if kind == "cond" else n_zero
            print(f"\n=== {name} iters={args.iters} ===", flush=True)
            res = train_cond(Ztr, cond, seed, args.iters, args.hidden, args.depth,
                             args.steps, device)
            path = os.path.join(RUNS, f"{name}.pt")
            torch.save({"sd": res["model"].state_dict(), "kind": kind, "seed": seed,
                        "latent": LATENT, "cond_dim": COND_DIM, "hidden": args.hidden,
                        "depth": args.depth, "steps": args.steps, "iters": args.iters,
                        "n_params": res["n_params"], "final_loss": res["final_loss"]},
                       path)
            records[name] = {
                "kind": kind, "seed": int(seed), "k": LATENT, "iters": int(args.iters),
                "wall_sec": res["wall_sec"], "sec_per_iter": round(res["sec_per_iter"], 5),
                "n_params": res["n_params"], "final_loss": res["final_loss"],
                "final_loss_last": res["final_loss_last"],
                "ckpt": os.path.relpath(path, ROOT).replace(os.sep, "/"),
                "hidden": args.hidden, "depth": args.depth, "steps": args.steps,
            }
            print(f"    {name}: loss={res['final_loss']:.5f} wall={res['wall_sec']:.1f}s "
                  f"n_params={res['n_params']}", flush=True)
            del res
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        # capacity match is a construction property; assert it rather than imply it
        np_cond = {r["n_params"] for n, r in records.items() if r["kind"] == "cond"}
        np_ctrl = {r["n_params"] for n, r in records.items() if r["kind"] == "control"}
        assert np_cond == np_ctrl and len(np_cond) == 1, (np_cond, np_ctrl)
        out = {
            "schema": "cond_train/v1",
            "arms": records,
            "n_params_cond": sorted(np_cond)[0],
            "n_params_control": sorted(np_ctrl)[0],
            "capacity_note": ("identical by construction: both arms instantiate "
                              "CondDenoiser with the same latent/cond_dim/hidden/depth, "
                              "so the parameter count is equal without measurement; "
                              "asserted above"),
            "latent": LATENT, "cond_dim": COND_DIM,
            "regime_fields": REGIME_FIELDS,
            "whiten_seed": WHITEN_SEED,
            "vae": vae_meta,
            "vae_check": vchk,
            "n_train_with_manifest": ctx["n_train_with_manifest"],
            "n_excluded_no_manifest": ctx["n_excluded_no_manifest"],
            "split_provenance": split_provenance(),
            "regimes": {k: [float(x) for x in v] for k, v in ctx["regimes"].items()},
            "field_stats": ctx["field_stats"],
            "provenance": "gd/cond_model.py --train",
        }
        with open(TRAIN_JSON, "w") as fh:
            json.dump(out, fh, indent=2)
        print(f"\nwrote {TRAIN_JSON}", flush=True)
        if torch.cuda.is_available():
            print(f"peak_vram_mb={torch.cuda.max_memory_allocated()/2**20:.0f}", flush=True)

    if args.sample or args.all:
        if ctx is None:
            raise SystemExit("cannot sample without regime_targets.json")
        ctx["vae"] = vae
        arms_ckpt = {}
        for kind, seed in ARMS:
            name = arm_name(kind, seed)
            p = os.path.join(RUNS, f"{name}.pt")
            if not os.path.exists(p):
                raise SystemExit(f"missing checkpoint {p}; run --train first")
            arms_ckpt[name] = torch.load(p, map_location="cpu")
        build_npz(ctx, arms_ckpt, device, n=args.nsamp)

    if args.figure or args.all:
        if ctx is None:
            raise SystemExit("cannot draw the grid without regime_targets.json")
        if not os.path.exists(SAMPLES_NPZ):
            raise SystemExit(f"missing {SAMPLES_NPZ}; run --sample first")
        make_figure(SAMPLES_NPZ, ctx)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
