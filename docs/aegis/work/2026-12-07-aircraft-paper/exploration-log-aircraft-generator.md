# Exploration log: getting a diffusion prior to draw multirotors

2026-12-09. Everything below is measured on this machine. Each row is one control, and the falsifying observation is stated, not just the conclusion.

## Starting point

The handed-over pipeline produced near-empty samples (0.016 % occupancy against a 1.8 % corpus), and the 3,000-epoch checkpoint could not be improved by retraining. Detailed diagnosis is in [architecture-diagnosis-v1.md](<architecture-diagnosis-v1.md>).

## Controls run, in order, and what each eliminated

| # | Control | Observation | Result |
|---|---|---|---|
| 1 | Decode the training latent **mean** through the frozen VAE | 1.02 % occupancy, threshold-insensitive from -2 to +1 | the decoder and occupancy statistics are healthy; the prior's output, not the threshold, is wrong |
| 2 | Decode real val latents vs generated latents | 1.52 % vs 0.086 % | samples are 10-20x below the data |
| 3 | Sweep noise seeds | occupancy 5 to 847 voxels | output dominated by initial noise |
| 4 | Sweep classifier-free guidance `w` on existing weights | 0.016 % (w=1) -> 0.877 % (w=8) | the pipeline had **disabled CFG** with a hard-coded `w=1.0` |
| 5 | Real corpus layout, by eye | hub + six radial pods on arms | "1-3 components" is a bad test; a single blob passes |
| 6 | Corpus descriptors (`gd.descriptors`) | real: n_arms 6, hub_r 19.6, comp3d 1; generated: n_arms 2, hub_r 1.4, comp3d 9 | the deficit is **layout and connectivity** |
| 7 | Timing: bf16 autocast on 3D convs | 387 ms vs 2.3 ms fp32 for one 3^3 conv | autocast was a **168x slowdown** via a cuDNN fallback |
| 8 | Retrain speed after disabling autocast | 97 s/epoch -> 0.8-1.5 s/epoch | 70x; 2,280 epochs/hour |
| 9 | Warmup + cosine schedule | blob regression at 241 epochs with flat 3e-4 | learning rate too hot at init |
| 10 | Unconditional training (drop weak surrogate conditioning) | coherent rosettes at ~129 epochs | conditioning was destabilising the trajectory |
| 11 | Start-timestep sweep (`t_start` 250/150/100 vs None) | later starts made output **worse** (all zero) | sampler is not the problem |
| 12 | Data round-trip check | denormalised latents reproduce `train_raw` to 9.5e-7 | data and whitening are exact |
| 13 | Fixed-batch fit | MSE 0.002 in 1,500 steps | the network **can** fit |
| 14 | 16-sample overfit with augmentation in the loop | plateaus at loss **0.43** | the data stream, not the model, is the constraint |
| 15 | **A/B with augmentation on/off, same data and seed** | off: 0.399 and falling; on: 0.723 plateau | **augmentation is the root cause** |
| 16 | Correlation of latents under the augmentation | `corr(z0, rot90) = 0.088`, `corr(z0, flip) = 0.06-0.16` | a rotated latent is a **different object**, so the aug is invalid for this corpus |
| 17 | Post-fix run | loss 1.06 -> 0.46 at 311 epochs, still falling; compact bodies by ~330 epochs | first sustained improvement |

## The three defects that mattered

1. **Guidance disabled in inference.** The model was trained for CFG (`p_drop=0.15`, learned null) and every sampling call passed `w=1.0`, which short-circuits it. Fixed by driving all sampling arguments from the declared protocol config.
2. **bf16 autocast kernel fallback.** A 168x slowdown on the exact ops this model is made of. Not a model property; a harness choice that must be microbenchmarked, never assumed.
3. **Invalid dihedral augmentation.** Inherited from the old trainer with the justification that the corpus is "axial". Measured latent correlation says otherwise: rotating or mirroring a latent does not produce another draw from the data distribution, it produces a target the network cannot satisfy, and it raises the achievable-loss floor by ~0.3. This defect was present in the **original** 3,000-epoch pipeline as well, which is the most likely explanation for why that run never converged.

## What is still open

* The current run is unconditional. Steering is a separate problem, and re-attaching a surrogate with held-out R^2 of 0.12-0.31 as the conditioning signal is not obviously worth it; a better conditioning signal or a classifier-free `w` tuned on held-out seeds are the candidates.
* The frozen decoder has a very sharp logit range (-212 to +121), which amplifies latent error. A separate decoder arm is worth testing **if** converged samples still have ragged edges.
* All checkpoints from every arm are archived, never deleted, so any of these claims can be re-checked.

## Standing rule going forward

Loss is not evidence of shape quality. Every claim about the generator is checked against a rendered image next to real validation shapes, and the numbers exist to explain the picture, not replace it.