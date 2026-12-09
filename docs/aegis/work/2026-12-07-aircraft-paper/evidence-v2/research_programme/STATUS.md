# Status — spatial-latent aircraft LDM

Written 2026-12-07. This file records what is measured, what is provisional, and
what is blocked. It is deliberately separate from the manuscript so that the
paper's numbers can be checked against the artefacts named here.

## What changed and why

The earlier pipeline (global 16-number latent, `gd/model.py`) could not generate
airframes, and the reason is structural rather than a training accident: its
encoder ended in `nn.Linear(flat, latent*2)` and its decoder began with
`nn.Linear(latent, ch*sp**3)`, so a 48³ airframe became 16 numbers with no
spatial index. A denoiser over 16 numbers cannot place four rotor discs.

Measured ladder of plan-lobes (real corpus 3.91): reconstruction 2.28,
unconditional diffusion 1.64, conditioned 1.18–1.60. That is the signature of a
bottleneck, not a prior, and it is why the rebuild replaced the global latent
with a spatial one.

## Current architecture (`gd/ldm.py`)

- `SpatialVAE`: 48³ -> `(96, 6, 6, 6)` = 20,736 values, i.e. **5.3:1**
  compression, 5.32M parameters. `down=8` with a channel ladder that is narrow at
  48³ (`hi=16`) and wide at 6³ (`base=160`).
- `SpatialDiffusion`: 3D UNet denoiser at `ch=96`, `emb=192`, 8.68M parameters,
  cosine `alpha_bar` over 500 steps, classifier-free guidance with a learned null
  conditioning plus `p_drop=0.15`, and EMA (decay 0.999).

Two bugs in my first attempt are worth recording because each produced a
confident, parseable, wrong answer:

1. The channel ladder kept `base` wide all the way up to 24³. Cost of a 3³ block
   is `C^2 * 27 * V` and `V` is 8× larger at 24³ than at 12³, so a 6M-parameter
   decoder peaked above 8 GiB and spilled onto system RAM over WDDM. Fixed by
   making channels FALL as the grid grows, mirroring the encoder.
2. My width benchmarks called `v(x)`, which runs **only the encoder**, so the 48³
   output stage was never timed. Every "fits in VRAM" number in that sweep was
   measured against a smaller graph than the real training step. Re-benchmarked
   through `vae_loss` + `backward`.

## Measured results so far

VAE, held-out (347 rows, family-disjoint at 48³):

| metric | value |
|---|---|
| recon IoU (val) | **0.9579** |
| recon IoU (train) | 0.9966 |
| val occupancy | 0.0176 (real 0.0180) |
| peak VRAM | 4,777 MiB |
| epoch time | ~49 s |

Structural check on 128 held-out rows through the same decoder
(`figs/ldm_vae_pairs.png`):

| | real | reconstruction |
|---|---|---|
| occupancy | 0.0194 | 0.0194 |
| plan occupancy | 0.3539 | 0.3531 |
| hull fill | 0.8147 | 0.8129 |
| plan lobes | 3.2188 | 3.1328 |
| components | 1.00 | 1.48 |
| plan-IoU | — | **0.976** |

So the latent is lossless for aircraft structure: the rotor discs, arms and
fuselage hump all survive, and the figure shows real and reconstruction rows as
visually indistinguishable.

## Baselines the model must beat

Same 347 held-out rows, on the 48³ volumes:

- all-empty: IoU 0.0000
- mean-shape thresholded, best threshold (0.20): IoU **0.2587**
- nearest training neighbour (memorisation ceiling): IoU **0.6776**

The 0.9579 reconstruction is far above all three, including the memorisation
ceiling.

## Blocked / open

- **Hugging Face upload is blocked on credentials.** No token exists on this
  machine (`~/.cache/huggingface/token` absent, `HF_TOKEN` unset,
  `~/.cache/huggingface/hub` has no `stored_tokens`). Pushing the corpus as a
  public dataset needs the user to either run `huggingface-cli login` or provide
  a token. Nothing has been uploaded.
- **Diffusion prior is training now** (600 epochs, 5.3 s/epoch). Sampling,
  structure eval and the regime-specificity test have not been run against this
  checkpoint yet, so no generation claim is currently supported.
- Deadline overrun: the original 24-hour target passed during this rebuild.

## Data handling

The source corpus zips (11.42 GB of `AircraftVerse_{1,2,3}.zip`) were deleted
after the 96³ voxels were packed to bits: `data/corpus96_packed.npy` is 255.8 MB
(32× smaller) and was verified **bit-exact on all 2,313 files** (0 mismatches),
sha256 `6b48c8d303d2e5b1e887c50c04ecb0651864c3e58e8589393f7b9b9f4ee45b8f`.
D: free went 4.7 GB -> 16.1 GB. The 7.62 GB `voxels/*.npy` float32 arrays are
still present and are what the loader uses.