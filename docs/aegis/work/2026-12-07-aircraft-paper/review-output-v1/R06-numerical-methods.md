[0m
> dsh ┬╖ deepseek-v4.1-flash-1017
I'll start by listing the review packet directory.
[0m$ [0mGet-ChildItem -Force | Select-Object Mode,Length,Name | Format-Table -AutoSize
Mode   Length Name                                                        
----   ------ ----                                                        
-a----   2728 baseline-reconciliation.json                                
-a----   3961 cfd-independent-unit-audit.json                             
-a----  12098 confirmation-protocol-v1.md                                 
-a----   4327 evidence-v2__research_programme__data__cond_eval.json       
-a----   5835 evidence-v2__research_programme__data__cond_train.json      
-a----   2372 evidence-v2__research_programme__data__headline.json        
-a----  46261 evidence-v2__research_programme__data__ldm_diff_s0.json     
-a----   1006 evidence-v2__research_programme__data__ldm_pca.json         
-a----  21673 evidence-v2__research_programme__data__ldm_vae.json         
-a----   1056 evidence-v2__research_programme__data__regime_confusion.json
-a----  34294 evidence-v2__research_programme__data__regime_targets.json  
-a----    492 evidence-v2__research_programme__data__split_audit.json     
-a----   4270 evidence-v2__research_programme__data__structure_loss.json  
-a----  22617 evidence-v2__research_programme__gd__ldm.py                 
-a----  22132 evidence-v2__research_programme__gd__ldm_train.py           
-a----  38191 evidence-v2__research_programme__gd__regime.py              
-a----  25069 evidence-v2__research_programme__gd__stage_a.py             
-a----  13312 evidence-v2__research_programme__gd__structure_loss.py      
-a----   4296 evidence-v2__research_programme__STATUS.md                  
-a----   3985 LANES.md                                                    
-a----   5945 lineage-metadata-audit.json                                 
-a----   1601 manifest-label-census.json                                  
-a----  11682 scientific-reconciliation.md
> dsh ┬╖ deepseek-v4.1-flash-1017
TOOL shell ls ΓåÆ 25 files; 5 mandated targets present.
[0mΓåÆ [0mRead cfd-independent-unit-audit.json 
[0mΓåÆ [0mRead scientific-reconciliation.md 
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead baseline-reconciliation.json 
[0mΓåÆ [0mRead evidence-v2__research_programme__data__ldm_pca.json 
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead confirmation-protocol-v1.md 
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0mSelect-String -Path "evidence-v2__research_programme__gd__stage_a.py" -Pattern "pool|resize|interpolate|48|96|stride|avg_pool|max_pool" | Select-Object -First 60 | ForEach-Object { "$($_.LineNumber): $($_.Line.Trim())" }
59: """Block-max pool the 96^3 originals down to `res`^3 (96 divisible by res)."""
66: f = 96 // res
85: split whole clusters. Families are defined on a 12^3 max-pooled signature so the
91: s = F.adaptive_max_pool3d(t, 12).reshape(n, -1).numpy()
337: # function needs for adaptive_max_pool3d.
348: # signature. adaptive_max_pool3d is used so this works for any resolution,
352: def pool(a):
356: return F.adaptive_max_pool3d(t, 12).reshape(len(t), -1)
358: G = pool(flat)
359: TR = pool(Xtr.reshape(len(Xtr), -1))
360: VA = pool(Xva.reshape(len(Xva), -1))
431: # Splits are a function of resolution: family_split() clusters the pooled shapes, so a
434: # be considered during the 48^3 replication). Resolution-scope the names, and keep the
[0m$ [0mSelect-String -Path "evidence-v2__research_programme__gd__ldm.py","evidence-v2__research_programme__gd__ldm_train.py" -Pattern "pool|latent|score|S\(|exp\(|guidance|threshold|mean_j" | Select-Object -First 50 | ForEach-Object { "$($_.Filename):$($_.LineNumber): $($_.Line.Trim())" }
evidence-v2__research_programme__gd__ldm.py:1: """Spatial-latent latent diffusion for aircraft occupancy volumes.
evidence-v2__research_programme__gd__ldm.py:7: flattened feature grid to `latent*2` numbers, and `Decoder.fc` expands 16 numbers
evidence-v2__research_programme__gd__ldm.py:8: back into a 48-channel 3x3x3 grid. Measured consequence (`data/latent_width.json`,
evidence-v2__research_programme__gd__ldm.py:14: This module implements the standard remedy: a **spatial** latent grid plus a 3D
evidence-v2__research_programme__gd__ldm.py:29: 2. **Binary decode with a fixed threshold**, so IoU is comparable to every number
evidence-v2__research_programme__gd__ldm.py:59: CH = 32                      # latent channels
evidence-v2__research_programme__gd__ldm.py:96: the same decoder is not the problem: real latents decode to ncomp 1.0 and
evidence-v2__research_programme__gd__ldm.py:97: plan-IoU 0.996, and the decoder tolerates latent noise up to sigma ~1.0
evidence-v2__research_programme__gd__ldm.py:107: cheaper for the same latent capacity.
evidence-v2__research_programme__gd__ldm.py:131: h = self.down_stages(self.inp(x))
evidence-v2__research_programme__gd__ldm.py:172: h = self.up_stages(self.pre(self.inp(z)))
evidence-v2__research_programme__gd__ldm.py:178: """Spatial-latent VAE. `encode` returns mu; `decode` returns logits."""
evidence-v2__research_programme__gd__ldm.py:197: return mu + torch.randn_like(mu) * (0.5 * logvar).exp()
evidence-v2__research_programme__gd__ldm.py:208: f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
evidence-v2__research_programme__gd__ldm.py:221: freqs = torch.exp(-math.log(10000.0) *
evidence-v2__research_programme__gd__ldm.py:224: e = torch.cat([a.sin(), a.cos()], dim=-1)
evidence-v2__research_programme__gd__ldm.py:253: """Small 3D UNet over a 12^3 latent. Translation-equivariant, so position is kept.
evidence-v2__research_programme__gd__ldm.py:296: """DDPM in spatial-latent space, conditioned on a float regime vector.
evidence-v2__research_programme__gd__ldm.py:298: `sample` supports **classifier-free guidance** (Ho & Salimans 2022): train with
evidence-v2__research_programme__gd__ldm.py:302: The previous pipeline had no guidance at all and no null training, which is one
evidence-v2__research_programme__gd__ldm.py:316: self.null = nn.Parameter(torch.zeros(cond_dim))
evidence-v2__research_programme__gd__ldm.py:325: def loss(self, z0, c, p_drop: float = 0.1, pred: str = "v"):
evidence-v2__research_programme__gd__ldm.py:333: cos(eps, eps_true)=0.996 but the *implied* z0 is near-zero, and the
evidence-v2__research_programme__gd__ldm.py:335: against a corpus 0.0184 in 1 component. The mean latent decodes to
evidence-v2__research_programme__gd__ldm.py:355: return F.mse_loss(p, noise)
evidence-v2__research_programme__gd__ldm.py:358: return F.mse_loss(p, v)
evidence-v2__research_programme__gd__ldm.py:387: `s_max` is Imagen-style dynamic thresholding: the per-sample 99.5th
evidence-v2__research_programme__gd__ldm.py:396: c = c.expand(n, -1).contiguous()
evidence-v2__research_programme__gd__ldm.py:400: cn = self.null.to(device)[None, :].expand(n, -1).contiguous()
evidence-v2__research_programme__gd__ldm.py:443: s = z0.abs().flatten(1).quantile(0.995, dim=1).clamp(min=1e-6)
evidence-v2__research_programme__gd__ldm.py:468: def vae_loss(logits, x, mu, logvar, beta: float, pos_weight: float = 20.0,
evidence-v2__research_programme__gd__ldm.py:479: foreground sets, so an all-empty prediction scores 0 and cannot be a minimum.
evidence-v2__research_programme__gd__ldm.py:486: bce = F.binary_cross_entropy_with_logits(
evidence-v2__research_programme__gd__ldm.py:497: kld = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean(dim=(1, 2, 3, 4))
evidence-v2__research_programme__gd__ldm.py:502: def iou_from_logits(logits, x, thr: float = 0.0):
evidence-v2__research_programme__gd__ldm.py:514: if not (os.path.exists(tp) and os.path.exists(vp)):
evidence-v2__research_programme__gd__ldm.py:525: def load_volumes(path: str | None = None):
evidence-v2__research_programme__gd__ldm_train.py:1: """Train and evaluate the spatial-latent LDM (`gd/ldm.py`) on the 48^3 airframe corpus.
evidence-v2__research_programme__gd__ldm_train.py:6: python gd/ldm_train.py --encode   # freeze latents for train+val
evidence-v2__research_programme__gd__ldm_train.py:31: from gd.regime import load_targets, score_geometry
evidence-v2__research_programme__gd__ldm_train.py:37: os.makedirs(RUNS, exist_ok=True)
evidence-v2__research_programme__gd__ldm_train.py:41: LAT_NPZ = os.path.join(RUNS, "latents.npz")
evidence-v2__research_programme__gd__ldm_train.py:52: X = L.load_volumes()
evidence-v2__research_programme__gd__ldm_train.py:60: def batches(idx, bs, device, X, shuffle=True, seed=0):
evidence-v2__research_programme__gd__ldm_train.py:81: def regime_vectors(targets):
evidence-v2__research_programme__gd__ldm_train.py:97: near that target -- which is exactly what the regime score measures.
evidence-v2__research_programme__gd__ldm_train.py:104: X = L.load_volumes()
evidence-v2__research_programme__gd__ldm_train.py:107: # z-scored again here (doing both is a double-normalisation bug).
evidence-v2__research_programme__gd__ldm_train.py:109: Z = np.asarray(predict_performance(_pool32(P), targets), dtype=np.float32)
evidence-v2__research_programme__gd__ldm_train.py:115: def _pool32(P48):
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead evidence-v2__research_programme__gd__ldm.py [90m[offset=40, limit=120][0m
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0mSelect-String -Path "evidence-v2__research_programme__gd__ldm_train.py" -Pattern "add_argument|pca|K=|basis|whiten|96|ch=|base=|hi=" | Select-Object -First 40 | ForEach-Object { "$($_.LineNumber): $($_.Line.Trim())" }
37: os.makedirs(RUNS, exist_ok=True)
127: vae = L.SpatialVAE(ch=args.vae_ch, base=args.vae_base,
128: hi=args.vae_hi).to(dev)
130: log(f"VAE params {npar/1e6:.2f}M  ch={args.vae_ch} base={args.vae_base} "
131: f"hi={args.vae_hi} latent {args.vae_ch}x{L.LAT}^3 = "
194: vae = L.SpatialVAE(ch=ck["ch"], base=ck["base"], down=L.DOWN,
195: hi=ck.get("hi", 8)).to(dev)
211: # whitening statistics over TRAIN latents only
222: log(f"  whitened latents -> {LAT_NPZ} (mu {mu_m.squeeze().mean():.3f} "
283: net = L.SpatialDiffusion(ch=args.unet_ch, steps=args.t_steps,
288: f"ch={args.unet_ch} emb={args.unet_emb} pred={args.pred} "
332: # 1,966-shape corpus by 8 at zero cost, which matters because
392: net = L.SpatialDiffusion(ch=ck["ch"], steps=ck["steps"],
406: vae = L.SpatialVAE(ch=vck["ch"], base=vck["base"], down=L.DOWN,
407: hi=vck.get("hi", 8)).to(dev)
471: ap.add_argument("--vae", action="store_true")
472: ap.add_argument("--encode", action="store_true")
473: ap.add_argument("--diff", action="store_true")
474: ap.add_argument("--sample", action="store_true")
475: ap.add_argument("--report", action="store_true")
476: ap.add_argument("--seed", type=int, default=0)
477: ap.add_argument("--epochs", type=int, default=40)
478: ap.add_argument("--bs", type=int, default=16)
479: ap.add_argument("--lr", type=float, default=3e-4)
480: ap.add_argument("--beta", type=float, default=1e-5)
481: ap.add_argument("--pos-weight", type=float, default=20.0, dest="pos_weight")
482: ap.add_argument("--t-steps", type=int, default=500, dest="t_steps")
483: ap.add_argument("--p-drop", type=float, default=0.15, dest="p_drop")
484: ap.add_argument("--ema", type=float, default=0.999)
485: ap.add_argument("--use-ema", action="store_true", default=True, dest="use_ema")
486: ap.add_argument("--no-ema", action="store_false", dest="use_ema")
487: ap.add_argument("--n", type=int, default=256)
488: ap.add_argument("--vae-ch", type=int, default=L.CH, dest="vae_ch")
489: ap.add_argument("--vae-base", type=int, default=L.BASE, dest="vae_base")
490: ap.add_argument("--vae-hi", type=int, default=8, dest="vae_hi")
491: ap.add_argument("--unet-ch", type=int, default=L.CH, dest="unet_ch")
492: ap.add_argument("--unet-emb", type=int, default=128, dest="unet_emb")
493: ap.add_argument("--sampler", default="ddpm", choices=["ddim", "ddpm"])
494: ap.add_argument("--s-max", type=float, default=6.0, dest="s_max")
495: ap.add_argument("--n-steps", type=int, default=200, dest="n_steps")
[0m$ [0m$j = Get-Content "evidence-v2__research_programme__data__ldm_diff_s0.json" -Raw | ConvertFrom-Json; $j.PSObject.Properties.Name; "---"; $j | ConvertTo-Json -Depth 2 -Compress | Select-Object -First 1 | ForEach-Object { $_.Substring(0,900) }
stage
n_params
t_steps
epochs
bs
lr
p_drop
ema
history
n_train_latents
---
{"stage":"diff","n_params":8681669,"t_steps":500,"epochs":600,"bs":32,"lr":0.0002,"p_drop":0.15,"ema":0.999,"history":[{"epoch":1,"loss":1.0586980158282864,"sec":8.9},{"epoch":2,"loss":1.0195537863239166,"sec":7.0},{"epoch":3,"loss":1.0083441888132403,"sec":6.6},{"epoch":4,"loss":1.0018613040447235,"sec":7.4},{"epoch":5,"loss":0.9961359404748485,"sec":8.9},{"epoch":6,"loss":0.9900221180531287,"sec":7.0},{"epoch":7,"loss":0.9832920210976754,"sec":8.1},{"epoch":8,"loss":0.9765347761492575,"sec":7.7},{"epoch":9,"loss":0.9675800906073663,"sec":7.7},{"epoch":10,"loss":0.9580858272890891,"sec":9.5},{"epoch":11,"loss":0.9456717323872351,"sec":8.2},{"epoch":12,"loss":0.9330041841153176,"sec":8.1},{"epoch":13,"loss":0.9116854417708612,"sec":6.9},{"epoch":14,"loss":0.8914360913538164,"sec":6.7},{"epoch":15,"loss":0.865915834903717,"sec":7.2},{"epoch":16,"loss":0.8402889938123764,"sec":7.4},{"epoch
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead evidence-v2__research_programme__gd__ldm_train.py [90m[limit=60, offset=190][0m
[0mΓåÆ [0mRead evidence-v2__research_programme__gd__ldm_train.py [90m[limit=45, offset=320][0m
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0mSelect-String -Path "evidence-v2__research_programme__gd__regime.py" -Pattern "def score_geometry|exp\(|mean\(|_pool|pool32|resize|32|def predict_performance|r2|R\^2" | Select-Object -First 45 | ForEach-Object { "$($_.LineNumber): $($_.Line.Trim())" }
11: Its held-out R^2 is the ceiling on what any conditioning claim can mean. A field whose
12: held-out R^2 is ~0 has no usable predictor; it is reported as such (`usable: False`,
14: paper must be printed next to these R^2 values.
27: `vox_stack` is (n, 32, 32, 32) uint8 or float -- BLOCK-MAX-POOLED 32^3 occupancy,
29: pooled = (v.reshape(32, 3, 32, 3, 32, 3).max(axis=(1, 3, 5)) > 0.5)
53: against the matching row of `data/cache32.npy`. If that check fails the script raises
67: S(d, t)   = exp( -0.5 * mean_j ( z_j(d) - t_j )^2 )
78: held-out R^2 table. CPU only; no GPU, no torch.
107: CACHE32 = os.path.join(DATA, "cache32.npy")
142: "S(d, t) = exp( -0.5 * mean_j ( z_j(d) - t_j )^2 ), "
150: "    return float(np.exp(-0.5 * sum(v * v for v in d2) / 5.0))\n"
211: #: A field is "usable" only if its held-out R^2 is strictly positive, i.e. it beats
214: R2_FLOOR = 0.0
227: def _strength(r2: float) -> str:
228: if r2 <= R2_FLOOR:
232: if r2 >= cut:
234: return "strong" if r2 >= 0.50 else label
261: """Confirm the derived design -> row mapping against `data/cache32.npy`.
263: `build_cache(32)` block-max-pools the 96^3 voxel to 32^3 and thresholds at 0.5.  We
270: if not os.path.exists(CACHE32):
272: f"cannot verify the corpus ordering: {CACHE32} is missing. "
275: cache = np.load(CACHE32, mmap_mode="r")
276: if cache.shape[0] != len(stem_to_idx) or tuple(cache.shape[1:]) != (32, 32, 32):
277: raise AssertionError(f"unexpected cache32 shape {cache.shape}")
287: pooled = (v.reshape(32, 3, 32, 3, 32, 3).max(axis=(1, 3, 5)) > 0.5).astype(np.uint8)
288: agree = float((pooled == np.asarray(cache[i])).mean())
292: f"self-pooled vs cache32 agreement {agree:.6f} (expected 1.0). "
299: "occupancy_self_pooled_32": round(float(pooled.mean()), 6),
300: "occupancy_cache32": round(float(np.asarray(cache[i]).mean()), 6),
307: "checked_against": "research_programme/data/cache32.npy",
310: "mean_occupancy_manifest_present_rows_cache32": round(
311: float(np.asarray(cache[manifest_rows]).mean()), 6
314: "confirmed: every sampled design reproduces its cache32 row element-for-element"
331: "mean": float(col.mean()),
352: """S = exp(-0.5 * mean_j (z_j - t_j)^2), vectorised over designs."""
354: return np.exp(-0.5 * d2.mean(axis=1))
359: """`gd.descriptors.describe()` for each 32^3 grid, in DESC_NAMES order, plus extents.
376: """The fitted geometry->performance model: PCA(32^3) + descriptors + extents -> ridge."""
397: cache = np.asarray(np.load(CACHE32, mmap_mode="r"))
398: occ = cache[rows].astype(np.float32)
419: self.x_mu = X[is_train].mean(axis=0)
434: "train_feature_mean_abs_max": float(np.abs(Xz[is_train].mean(axis=0)).max()),
437: "val_feature_mean_abs_max": float(np.abs(Xz[~is_train].mean(axis=0)).max()),
460: cv = _r2(ytr, pred)
468: r2v = _r2(yv, pv)
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead evidence-v2__research_programme__gd__ldm_train.py [90m[limit=40, offset=100][0m
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0mSelect-String -Path "evidence-v2__research_programme__gd__regime.py" -Pattern "FIELDS|Hover_Time|Max_Speed|Mass|Power_MFD|Distance" | Select-Object -First 12 | ForEach-Object { "$($_.LineNumber): $($_.Line.Trim())" }; "=== STATUS ==="; Get-Content "evidence-v2__research_programme__STATUS.md" | Select-Object -First 40
23: `targets["regime_vector_fields"]` order. Normalisation happens inside, with the
69: with an unweighted mean over the 5 regime-vector fields. S = 1 exactly at z = t, and
70: strictly decreasing in the Euclidean distance of the normalised vector from the target,
110: #: All 16 measured performance fields shipped on every manifest row. Reported in full in
113: FIELDS_16 = [
116: "Distance_MxSpd",
117: "Hover_Time",
119: "Mass",
120: "Max_Distance",
121: "Max_Speed",
127: "Power_MFD",
132: #: The regime vector, in this order.  Five fields spanning the three quantities a design
=== STATUS ===
# Status ∩┐╜?" spatial-latent aircraft LDM

Written 2026-12-07. This file records what is measured, what is provisional, and
what is blocked. It is deliberately separate from the manuscript so that the
paper's numbers can be checked against the artefacts named here.

## What changed and why

The earlier pipeline (global 16-number latent, `gd/model.py`) could not generate
airframes, and the reason is structural rather than a training accident: its
encoder ended in `nn.Linear(flat, latent*2)` and its decoder began with
`nn.Linear(latent, ch*sp**3)`, so a 48A3 airframe became 16 numbers with no
spatial index. A denoiser over 16 numbers cannot place four rotor discs.

Measured ladder of plan-lobes (real corpus 3.91): reconstruction 2.28,
unconditional diffusion 1.64, conditioned 1.18∩┐╜?"1.60. That is the signature of a
bottleneck, not a prior, and it is why the rebuild replaced the global latent
with a spatial one.

## Current architecture (`gd/ldm.py`)

- `SpatialVAE`: 48A3 -> `(96, 6, 6, 6)` = 20,736 values, i.e. **5.3:1**
  compression, 5.32M parameters. `down=8` with a channel ladder that is narrow at
  48A3 (`hi=16`) and wide at 6A3 (`base=160`).
- `SpatialDiffusion`: 3D UNet denoiser at `ch=96`, `emb=192`, 8.68M parameters,
  cosine `alpha_bar` over 500 steps, classifier-free guidance with a learned null
  conditioning plus `p_drop=0.15`, and EMA (decay 0.999).

Two bugs in my first attempt are worth recording because each produced a
confident, parseable, wrong answer:

1. The channel ladder kept `base` wide all the way up to 24A3. Cost of a 3A3 block
   is `C^2 * 27 * V` and `V` is 8A- larger at 24A3 than at 12A3, so a 6M-parameter
   decoder peaked above 8 GiB and spilled onto system RAM over WDDM. Fixed by
   making channels FALL as the grid grows, mirroring the encoder.
2. My width benchmarks called `v(x)`, which runs **only the encoder**, so the 48A3
   output stage was never timed. Every "fits in VRAM" number in that sweep was
   measured against a smaller graph than the real training step. Re-benchmarked
   through `vae_loss` + `backward`.
[0m$ [0mGet-ChildItem -Recurse -File | Where-Object { $_.Name -match "aero|gate_g7|solver|latent_width" } | Select-Object Name; "--- census ---"; Get-Content "manifest-label-census.json" -Raw
--- census ---
{
  "sha256": "4a81921837bef4b7c9934b493d32848ea1b9c3000e7b2e7c917599080f7e1b8f",
  "matches_pin": true,
  "rows": 2000,
  "unique_source_ids": 2000,
  "duplicate_source_ids": 0,
  "top_level_keys_counts": {
    "design_spec": 2000,
    "performance": 2000,
    "source_id": 2000,
    "voxel_hash": 2000,
    "geometry_path": 2000
  },
  "performance_value_type_counts": {
    "Batt_amps_ratio_MFD": {
      "float": 2000
    },
    "Batt_amps_ratio_MxSpd": {
      "float": 2000
    },
    "Distance_MxSpd": {
      "float": 2000
    },
    "Hover_Time": {
      "float": 2000
    },
    "Interferences": {
      "int": 2000
    },
    "Mass": {
      "float": 2000
    },
    "Max_Distance": {
      "float": 2000
    },
    "Max_Speed": {
      "float": 2000
    },
    "Max_uc_at_MFD": {
      "float": 2000
    },
    "Mot_amps_ratio_MFD": {
      "float": 2000
    },
    "Mot_amps_ratio_MxSpd": {
      "float": 2000
    },
    "Mot_power_ratio_MFD": {
      "float": 2000
    },
    "Mot_power_ratio_MxSpd": {
      "float": 2000
    },
    "Power_MFD": {
      "float": 2000
    },
    "Power_MxSpd": {
      "float": 2000
    },
    "Speed_MFD": {
      "float": 2000
    }
  },
  "first_design_spec_keys": [
    "components",
    "connections",
    "extra",
    "name",
    "parameters"
  ],
  "top_level_provenance_field_names": [
    "source_id"
  ],
  "interpretation": "Numeric manifest values are dataset labels; this census does not establish experimental measurement, correct units, or simulation fidelity."
}
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0mGet-Content "evidence-v2__research_programme__data__headline.json" -Raw; "=== cond_eval ==="; Get-Content "evidence-v2__research_programme__data__cond_eval.json" -Raw | Select-Object -First 1
{
 "alphas": [
  0.4,
  0.6,
  0.8,
  1.0,
  1.2,
  1.5,
  2.0
 ],
 "regimes": {
  "endurance_hover": {
   "best_alpha_from_controls": 0.4,
   "control_mean_by_alpha": {
    "0.4": 0.6221880291856968,
    "0.6": 0.6176342022256757,
    "0.8": 0.6049140163938079,
    "1.0": 0.5857835326598931,
    "1.2": 0.5626982162197612,
    "1.5": 0.5369727397945661,
    "2.0": 0.5016851339052502
   },
   "cond_native_mean": 0.6141845967886869,
   "control_rescaled_mean": 0.6221880291856968,
   "cond_beats_rescaled": {
    "delta": -0.008003432397009866,
    "ci": [
     -0.01778029043437507,
     0.001782332058831908
    ],
    "excludes_zero": false,
    "n": 768
   },
   "n_per_arm": 768
  },
  "dash": {
   "best_alpha_from_controls": 0.4,
   "control_mean_by_alpha": {
    "0.4": 0.6851980774406985,
    "0.6": 0.6630052203293196,
    "0.8": 0.6486169113102789,
    "1.0": 0.6394936382427006,
    "1.2": 0.6349505822545073,
    "1.5": 0.6285430393570187,
    "2.0": 0.6254420079215727
   },
   "cond_native_mean": 0.6553911202481544,
   "control_rescaled_mean": 0.6851980774406985,
   "cond_beats_rescaled": {
    "delta": -0.029806957192544142,
    "ci": [
     -0.04093430116226923,
     -0.01884044024806202
    ],
    "excludes_zero": true,
    "n": 768
   },
   "n_per_arm": 768
  },
  "long_range_cruise": {
   "best_alpha_from_controls": 0.6,
   "control_mean_by_alpha": {
    "0.4": 0.3773031881023279,
    "0.6": 0.3782423814473786,
    "0.8": 0.36474645612081186,
    "1.0": 0.35315656891980524,
    "1.2": 0.33418425529846824,
    "1.5": 0.3094346862687889,
    "2.0": 0.28375467072492094
   },
   "cond_native_mean": 0.3221060483161458,
   "control_rescaled_mean": 0.3782423814473786,
   "cond_beats_rescaled": {
    "delta": -0.056136333131232785,
    "ci": [
     -0.06865840094284843,
     -0.043106832809770186
    ],
    "excludes_zero": true,
    "n": 768
   },
   "n_per_arm": 768
  }
 },
 "seeds": [
  0,
  1,
  2
 ],
 "verdict": {
  "regimes_where_conditioning_wins": 0,
  "regimes_where_rescaling_wins": 2,
  "regimes_not_separable": 1,
  "reading": "conditioning's measured benefit is not separable from, or is smaller than, a single scalar rescaling of the unguided baseline, so the paper must not credit the conditioning signal for the score gain"
 }
}
=== cond_eval ===
{
 "npz_keys": 75,
 "arms": [
  "cond_s0",
  "cond_s1",
  "cond_s2",
  "control_s0",
  "control_s1",
  "control_s2"
 ],
 "n_scored": {
  "cond_s0|endurance_hover": 256,
  "cond_s0|dash": 256,
  "cond_s0|long_range_cruise": 256,
  "cond_s1|endurance_hover": 256,
  "cond_s1|dash": 256,
  "cond_s1|long_range_cruise": 256,
  "cond_s2|endurance_hover": 256,
  "cond_s2|dash": 256,
  "cond_s2|long_range_cruise": 256,
  "control_s0|endurance_hover": 256,
  "control_s0|dash": 256,
  "control_s0|long_range_cruise": 256,
  "control_s1|endurance_hover": 256,
  "control_s1|dash": 256,
  "control_s1|long_range_cruise": 256,
  "control_s2|endurance_hover": 256,
  "control_s2|dash": 256,
  "control_s2|long_range_cruise": 256
 },
 "predicted_performance_is_weak": {
  "reason": "geometry->performance held-out R^2 is 0.12-0.31, so S on generated geometry is a scored surrogate, not a measured flight performance",
  "r2": {
   "Hover_Time": 0.2804525944143411,
   "Max_Speed": 0.12111648202182013,
   "Mass": 0.302682329281566,
   "Power_MFD": 0.11897108314841076,
   "Distance_MxSpd": 0.3134801737717917
  }
 },
 "T2_level": {
  "endurance_hover": {
   "cond_mean": 0.6892830415534276,
   "control_mean": 0.5697432369714739,
   "delta": 0.11953980458195368,
   "ci95": [
    0.10577201703261284,
    0.1333424335722108
   ],
   "ci_excludes_zero": true,
   "auc_cond_vs_control": 0.7285664876302084,
   "n_cond": 768,
   "n_control": 768
  },
  "dash": {
   "cond_mean": 0.7486404191282284,
   "control_mean": 0.6328933498812109,
   "delta": 0.1157470692470175,
   "ci95": [
    0.10084019140339884,
    0.1308820895557874
   ],
   "ci_excludes_zero": true,
   "auc_cond_vs_control": 0.7285580105251737,
   "n_cond": 768,
   "n_control": 768
  },
  "long_range_cruise": {
   "cond_mean": 0.6776925037598206,
   "control_mean": 0.33615442545337165,
   "delta": 0.34153807830644894,
   "ci95": [
    0.32350102371151707,
    0.3594128407376804
   ],
   "ci_excludes_zero": true,
   "auc_cond_vs_control": 0.89337158203125,
   "n_cond": 768,
   "n_control": 768
  }
 },
 "T3_specificity": {
  "endurance_hover": {
   "vs_requested_dash": {
    "mean_when_requested_self": 0.6892830415534276,
    "mean_when_requested_other": 0.5315216207044308,
    "delta": 0.1577614208489968,
    "auc": 0.8341844346788193,
    "correct": true
   },
   "vs_requested_long_range_cruise": {
    "mean_when_requested_self": 0.6892830415534276,
    "mean_when_requested_other": 0.6497467935874689,
    "delta": 0.03953624796595867,
    "auc": 0.5889383951822916,
    "correct": true
   }
  },
  "dash": {
   "vs_requested_endurance_hover": {
    "mean_when_requested_self": 0.7486404191282284,
    "mean_when_requested_other": 0.478523084001172,
    "delta": 0.27011733512705643,
    "auc": 0.8929358588324652,
    "correct": true
   },
   "vs_requested_long_range_cruise": {
    "mean_when_requested_self": 0.7486404191282284,
    "mean_when_requested_other": 0.33227497853642846,
    "delta": 0.4163654405918,
    "auc": 0.9591420491536459,
    "correct": true
   }
  },
  "long_range_cruise": {
   "vs_requested_endurance_hover": {
    "mean_when_requested_self": 0.6776925037598206,
    "mean_when_requested_other": 0.5816816528409258,
    "delta": 0.09601085091889483,
    "auc": 0.6465182834201388,
    "correct": true
   },
   "vs_requested_dash": {
    "mean_when_requested_self": 0.6776925037598206,
    "mean_when_requested_other": 0.28921500913572423,
    "delta": 0.38847749462409636,
    "auc": 0.9441121419270834,
    "correct": true
   }
  }
 },
 "diversity": {
  "cond_s0": 0.3489055335521698,
  "cond_s1": 0.3104967176914215,
  "cond_s2": 0.31298479437828064,
  "control_s0": 0.16522856056690216,
  "control_s1": 0.18544219434261322,
  "control_s2": 0.17080146074295044
 },
 "latent_norm": {
  "cond_s0": 3.0666465759277344,
  "cond_s1": 3.0942795276641846,
  "cond_s2": 3.0074875354766846,
  "control_s0": 4.29704475402832,
  "control_s1": 4.287306308746338,
  "control_s2": 4.345696926116943
 },
 "verdict": {
  "T2_conditioning_raises_target_score": true,
  "T3_conditioning_is_regime_specific": true,
  "diagonal_mean": 0.7052053214804923,
  "offdiag_mean": 0.4771605231343583
 }
}
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead evidence-v2__research_programme__gd__ldm.py [90m[limit=55, offset=250][0m
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0mSelect-String -Path *.json,*.md -Pattern "grid_delta|uncertainty band|band" | ForEach-Object { "$([System.IO.Path]::GetFileName($_.Path)):$($_.LineNumber): $($_.Line.Trim().Substring(0,[Math]::Min(160,$_.Line.Trim().Length)))" } | Select-Object -First 25
baseline-reconciliation.json:43: "grid_delta",
evidence-v2__research_programme__data__cond_train.json:116: "iou_band_val": [
evidence-v2__research_programme__data__cond_train.json:122: "expected_val_iou_band": "+-10% of the record",
confirmation-protocol-v1.md:58: Use at least three systematically refined valid meshes/grids for a discretization-error estimate at matched realized physics; report actual cell count, surface 
scientific-reconciliation.md:25: The later record says development-selected simple rescaling outperforms conditioning on two regimes and is not separable on the third, but alpha was selected fr
> dsh ┬╖ deepseek-v4.1-flash-1017
## R06 ΓÇö numerical methods (read-only)

**Verdict: reject as stated.** A narrow version survives: the packet supports "a latent-diffusion pipeline whose outputs can be scored by a weak surrogate", not "airframes improve toward the requested regime".

**What is arithmetically defensible.** The audit's per-regime medians recompute exactly to scientific-reconciliation.md:39-42 (e.g. ΓêÆ0.141807 = 0.197151/0.229728ΓêÆ1; ΓêÆ2.98% pooled CdA = 35.3484/36.4359ΓêÆ1). Row accounting closes: 216 = 24 real ├ù 2 grids ├ù 3 repeats + 24 generated (4/arm/regime ├ù 2 arms ├ù 3 regimes) ├ù 3. `ldm_pca.json` shape/N is consistent (96┬╖6┬│ = 20,736). Voxel pooling of the scoring path is *self-consistent*: adaptive_max_pool3d(48┬│ΓåÆ32┬│) covers the same 96┬│ cell ranges as the corpus 3├ù3├ù3 block-max (ldm_train.py:115-119 vs regime.py:287), so I do not accuse a feature-space mismatch. Latent compression is 110,592/20,736 = **5.33:1**.

**What is not.** (i) The "grid delta" cannot be an uncertainty band: the two grids realize Re 269.46ΓÇô272.48 vs 407.53ΓÇô411.24 (ratio 1.53) against a requested ~10Γü╡ ΓÇö 243ΓÇô371├ù short ΓÇö so discretization, viscosity floor and Re all move together. (ii) The ladder is unusable as a reference: successive Cd changes ΓêÆ9.95%, ΓêÆ15.20%, ΓêÆ20.77% with `reference_ladder_mesh_ok` false on all four meshes: the coefficient is still moving 21% per level at the finest grid, i.e. no asymptotic range, on a substitute geometry. (iii) `ldm_pca`'s stated K rule is contradicted by its own rows (threshold 0.94ΓêÆ0.01 = 0.93; best row 0.8836). (iv) Achieved scores are not large in effect terms: S = 0.7486/0.6893/0.6777 imply RMS offsets of 0.76/0.86/0.88 train-╧â from the requested target, while the surrogate's own residual band is ΓêÜ(1ΓêÆR┬▓) = 0.83ΓÇô0.94╧â. Conditioning moves the design about as much as predictor error. (v) `headline.json` has conditioning losing to a scalar rescaling of the unguided baseline in 2/3 regimes.

**Examined:** cfd-independent-unit-audit.json (all keys), scientific-reconciliation.md, baseline-reconciliation.json, confirmation-protocol-v1.md, ldm_pca.json, plus headline.json, cond_eval.json, ldm_diff_s0.json, manifest-label-census.json, STATUS.md and code lines ldm.py:56-59/99/252-259, ldm_train.py:100-132/190-224/320-364, regime.py:27-29/261-292, stage_a.py:59-66/85-91/348-360.
**Not examined:** none of `aero_score.json`, `gate_g7_resolution.json`, `gate_g7_convergence.json`, `advanced_lbm_solver.py` exist in this packet ΓÇö so `grid_delta`, `ranking_robustness`, lattice ╧ä, box extent, Mach, velocity and reference length are **absent and unverifiable**; "requested Re=100,000" appears only as prose (scientific-reconciliation.md:48). No training, inference or CFD was run.

## Findings

1. **[CRITICAL]** Two-grid delta is presented as an uncertainty band / evidence: audit `real_grids.32/48.turbulent_re_*`, `caveats[2]`; reconciliation:48. / Realized Re differs 1.53├ù between grids, so the delta confounds discretization, ╧ä-floor and Re; a band requires invariant physics. / Relabel "resolution/physics sensitivity"; delete all band language until ΓëÑ3 matched-Re grids exist.
2. **[CRITICAL]** Realized-vs-requested physics is a 243ΓÇô371├ù Re shortfall, not a modeling detail / audit `real_grids`; reconciliation:48. / CdΓëê0.20 at ReΓëê300 is viscous-dominated; no scale-up argument exists, so no aerodynamic sense in which a design "improves toward a regime". / State the shortfall numerically in the paper; restrict the design claim to surrogate-score response.
3. **[CRITICAL]** The steering benefit is not separable from a one-scalar control / headline.json `verdict`, `cond_beats_rescaled.delta` = ΓêÆ0.0080 / ΓêÆ0.0298 / ΓêÆ0.0561 (2 of 3 CIs exclude zero *against* conditioning). / The claim's core mechanism is contradicted by the packet's own control. / Freeze ╬▒ on development data, retrain a capacity-matched zero-condition control, 6 paired seeds (protocol G2); otherwise say "conditioning-tracked, not conditioning-attributable".
4. **[CRITICAL]** Two records disagree on the same nominal population at the same n / cond_eval `T2_level.dash.cond_mean` 0.7486404191282284 vs headline `dash.cond_native_mean` 0.6553911202481544; endurance 0.6892830415534276 vs 0.6141845967886869. / At most one can be quoted; neither is a defensible achieved score. / One lineage receipt binding archiveΓåÆcheckpointΓåÆscorer; report a range, never a selected value.
5. **[MAJOR]** `ldm_pca`'s selection rule is unsatisfiable in its own table / ldm_pca.json `note` vs `rows` (max iou 0.8836, K=512; `no_truncation_iou` 0.94). / No swept K satisfies "within 0.01"; `rel_iou_drop` 0.0563 is 5.6├ù the criterion, and the K actually used is **absent from the packet**. / Report realized K, its own criterion value, and the rule actually applied.
6. **[MAJOR]** Participation ratio 42.92 makes the truncation argument incoherent / ldm_pca.json `participation_ratio`, K=512 keeping `frac_var_kept` 0.8789. / KΓëÑ512 is ~12├ù the effective rank yet still discards 12.1% of variance; neither "K is sufficient" nor "truncation is needed" follows. / Report the eigenvalue spectrum and choose K against PR, not against an unmet IoU rule.
7. **[MAJOR]** "16:1 compression" is false for the checkpointed VAE / ldm.py:99 vs 110,592/20,736 = 5.33:1, reconciliation:15 (`ch=96`), STATUS "5.3:1"; STATUS "5.32M parameters" vs `n_params` 7,029,473. / The stated fix (2:1 insufficient ΓåÆ 16:1) does not describe the reported model; 5.33/5.32 coincide numerically with a wrong param count. / Quote 5.33:1 and 7,029,473 everywhere; rewrite the bottleneck rationale.
8. **[MAJOR]** Regime medians rest on 4 independent geometries, and repeats are exact duplicates / audit `regimes.*.cond.unique_geometries` = 4, `solver_repeats` = 12, `caveats[1]`. / Any "n=12" precision is spurious (repeat variance identically 0); no interval is reported for a median of 4. / Report n=4 per arm, paired per-geometry deltas, no CI; geometry is the sampling unit.
9. **[MAJOR]** Cruise improvement reverses sign under area normalization / audit `long_range_cruise.relative_median_cd_change` ΓêÆ0.030594 vs `relative_median_cd_area_change` +0.570001; areas 189 vs 118. / Direction of "improvement" is normalization-dependent in 1/3 regimes and the conditioned arm is 60% larger in frontal cells. / Report Cd, Cd┬╖A and A for every arm; make no directional claim.
10. **[MAJOR]** "Family-disjoint" split is a 12┬│ occupancy-signature partition / stage_a.py:85-91, 352-356; baseline-reconciliation `spatial_val_in_old_train` 180, `old_val_in_spatial_train` 664. / A 4├ù-coarse max-pool signature cannot separate near-duplicate airframes, and no split is unexposed ΓÇö so R┬▓ and S are development estimates. / Call it shape-cluster-disjoint; report overlap counts; withhold generalization.
11. **[MINOR]** Pooled CdA mixes arms with different frontal area / audit `ALL.cond.median_frontal_area_cells` 181.5 vs 164.0, `relative_median_cd_area_change` ΓêÆ0.029846. / The pooled ΓêÆ2.98% is not an aerodynamic improvement. / Stratify by regime; drop the pooled row from any claim.
12. **[MINOR]** Latent-architecture documentation drift in a cited artifact / ldm.py:253 "UNet over a 12┬│ latent" vs ldm.py:58 `LAT = 6`; `n_eval` 64 has no stated split or seed. / Reviewers cannot bind the reported prior to the code as written. / Correct the docstring; name the eval split and seed for every IoU.

Verified: all cited numbers recomputed from packet fields only; absent artifacts explicitly flagged rather than imputed; no files modified.
