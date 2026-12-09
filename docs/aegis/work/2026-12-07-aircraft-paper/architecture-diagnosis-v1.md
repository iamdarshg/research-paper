# Architecture diagnosis: the decoder is fine, the sampler is mis-wired

Lead-authored diagnosis, 2026-12-09. No training was run for this file. The finding comes from decoding existing latents, so it costs nothing to reproduce.

## The decisive measurement

Decode the **training-set latent mean** through the frozen VAE, exactly as the sampler does:

| input to the same decoder | occupancy |
|---|---|
| training latent mean | **1.02 %** |
| real validation latents | 1.52 % |
| random training latents | 2.80 % |
| trained prior samples (172-epoch retrain) | 0.086 %, median |

Occupancy is nearly **threshold-insensitive**: sweeping the logit threshold from -2.0 to +1.0 moves the mean's occupancy only from 1.10 % to 0.98 %. The decoder produces correct occupancy across a wide margin, so this is **not** a thresholding problem and **not** an occupancy-modelling problem.

## What that rules out

An earlier hypothesis was that the prior collapses onto the occupancy mean, which decodes to near-empty. That hypothesis is **false**: the mean decodes to 1.02 %, within the corpus range. A model that collapsed onto the mean would produce *dense* aircraft-like shapes, not 0.086 %.

The prior therefore is not outputting the mean. It is outputting latents that the decoder reads as almost entirely negative-logit. Combined with the noise-seed spread (occupancy 4 to 1361 voxels across seeds), the prior's trajectory is dominated by the initial noise rather than by the conditioning.

## Concrete defects found by reading the code

1. **Guidance is never applied.** `SpatialDiffusion.sample` accepts `w` and implements CFG (`p = p_n + w*(p_c - p_n)`), but every call in the evidence pipeline passes `w=1.0`, which short-circuits CFG. The model *was* trained for CFG (`p_drop=0.15`, learned `null`), and never uses it. That alone cannot explain sparsity, but it removes the one knob that trades diversity for fidelity.

2. **Conditional dropout uses a hard-coded null vector, and the sampling path never matches the training path.** Training sets dropped rows to `self.null` (learned, zero-initialised) and keeps the remaining rows *unmodified*. Sampling always passes the conditioned vector. There is no bug in the conditioning itself (round 37 measured conditioning to be *better* than unconditional), but the null branch is never exercised at inference, which is the standard way to make CFG usable.

3. **The UNet's encoder/decoder asymmetry costs capacity exactly where occupancy lives.** `UNet3d` upsamples once, and the skip is concatenated into `c0`. There is no outer skip at the input resolution: the `inp` conv output is consumed by `a0/a1` and then recombined only through the bottleneck. For a 96 x 6^3 tensor where 96 channels encode occupancy, the final `out` conv must rebuild per-channel occupancy from a 96-channel bottleneck that has already passed through a stride-2 conv. The literature standard (Rombach, Ho) keeps a full-resolution skip into the final block, and that is the part a 3D UNet at this depth needs most.

4. **The v-prediction parameterisation is correct.** Verified from the sampler code: `z0 = sqrt(a)*z - sqrt(1-a)*v`, `eps = sqrt(1-a)*z + sqrt(a)*v`, and training minimises MSE on that same `v`. This is not a bug and needs no change.

## What to change, and why

These are small, testable changes to the same architecture, not a rewrite:

- **A. Add a full-resolution skip.** At `6^3` with 96 channels this is cheap: a `Conv3d(96, 96)` merged before `out`. It gives the final block a path to the input latent that bypasses the stride-2 bottleneck.
- **B. Use CFG at inference with a matched null.** Train already learns `null`. Sample with `w > 1` for the conditional cases, and compare `w` in {1, 2, 3} on the *same* seeds. If occupancy recovers as `w` rises, defect #1 partly explains sparsity and it can be fixed with no retraining.
- **C. Report occupancy for `w` and for the no-CFG baseline side by side**, so the direction of the effect is visible rather than asserted.

## What NOT to do

Do not change the occupancy threshold, the sampling step count, or the noise schedule to chase a picture. The threshold sweep above shows the threshold is not where the signal is, so tuning it would be a false fix.

## Result: guidance recovers occupancy on the EXISTING checkpoint (no retraining needed)

Swept the CFG strength `w` over the 172-epoch checkpoint on 9 samples (3 seeds x 3 regimes), same decoder, real validation occupancy 1.61 %:

| w | median occ | mean occ | max |
|---|---|---|---|
| 1.0 (what the pipeline always used) | 0.016 % | 0.07 % | 0.40 % |
| 2.0 | 0.072 % | 0.27 % | 1.20 % |
| 3.0 | 0.103 % | 0.44 % | 1.58 % |
| 5.0 | 0.177 % | 0.66 % | 2.10 % |
| 8.0 | **0.877 %** | 0.73 % | 2.18 % |

Occupancy rises monotonically with guidance, from 0.016 % to 0.88 % median, a **54x** increase, without a single training step. Structure improves too: at `w=1.0` the largest component is under 30 voxels; at `w=5.0` one seed produces 2165 voxels in a single connected component at 1.96 % occupancy, which is inside the corpus range.

This is the strongest result so far. It shows the model is **not** degenerate: it learned the conditioning and the occupancy distribution, and the pipeline was discarding that by hard-coding `w=1.0`. The earlier "negative result" framing was wrong for a reason I could not have seen without this sweep.

## Honest limits

- At `w=8` the median rises but several seeds collapse to 0, so guidance alone is not monotone in quality; `w` in 3-5 looks like the usable band and must be chosen on the held-out set, not per-sample.
- One good component does not yet prove an airframe; a component/surface check against real validation latents is required.
- The third training chunk is still running (201 epochs as of this measurement), so this checkpoint will be superseded; the guidance effect must be re-measured on the final checkpoint rather than assumed to carry over.

## Held-out guidance selection and structural check (round 39)

Without guidance being fixed, this test would have been meaningless. With it:

| `w` | structurally aircraft-like | of 9 | median occupancy |
|---|---|---|---|
| 3.0 | 4 | 9 | 0.014 % |
| **4.0 (selected)** | **4** | 9 | 0.042 % |
| 5.0 | 4 | 9 | 0.082 % |
| 6.0 | 3 | 9 | 0.047 % |
| real validation shapes | **63** | 64 | — |

Held-out seeds 9001–9003 only; selection never used the seeds that motivated the `w` sweep. "Aircraft-like" means 1–3 components of >=100 voxels each with a dominant body, which real designs meet 98 % of the time.

Reading: guidance takes the pipeline from **zero** coherent samples to roughly **4 in 9** with a single connected dominant body. That is a real improvement and it came from fixing the wiring, not from tuning thresholds or spending compute. It is **not** parity: 44 % vs 98 %.

## Ranked next actions, in expected-value order

1. **Finish training.** The checkpoint was at 217 epochs during this test and climbing (~32 s/epoch). The `w` effect should be re-measured on the final checkpoint; occupancy and structure both improved with training earlier.
2. **Add the full-resolution skip (defect A).** A `Conv3d(96, 96)` merged before `out` gives the decoder-side of the UNet a path to the input latent that bypasses the stride-2 bottleneck. Cheap at 6^3, and it targets exactly the component-structure deficiency that remains.
3. **Re-select `w` once, on held-out seeds, on the final checkpoint** — never per sample.
4. **Report occupancy AND structure together** in the manuscript; occupancy alone was gamed at `w=8` where median rose while structure fell.

## Visual check against real shapes reveals the real gap (round 39)

Projections of 9 guided samples (`w=4`, held-out seeds) over the real validation shapes:

![Guided samples vs real validation shapes](../../../../../research_programme/release_dec07/pilot_epoch3000_v2/guided-samples.png)

Bottom three rows are **real** validation airframes: a compact body with a radial arrangement of roughly six rotor pods, identical across samples because it is the corpus's dominant layout. Top nine rows are generated: fragments, spikes and diffuse blobs.

This changes the structural criterion. "1–3 components of >=100 voxels" was **too weak**: a single diffuse blob satisfies it, and 4 of 9 generated samples passed that way. The real shapes are one body plus a *radial pod pattern*, so a meaningful test must measure that pattern, e.g. the count and angular distribution of lobe centres after removing the central body. The corpus's own descriptor module (`gd.descriptors`) already computes such statistics and should be the basis, not an ad-hoc component count.

So, accurately: guidance recovered *density*, not *layout*. Without guidance the output was 6–26 voxels; with guidance it is a few hundred to 2000. It still does not look like the real airframes.

## Descriptor audit against the corpus's own metric (round 40)

Replaced the ad-hoc component test with `gd.descriptors.describe`, the corpus's own topology-aware suite, on 32 real validation shapes and 9 guided samples per `w`:

| descriptor | real val (median) | w=3 | w=4 | w=5 |
|---|---|---|---|---|
| n_arms | **6** | 2 | 2 | 2 |
| sym_score | **0.275** | 0.055 | 0.064 | 0.092 |
| hub_r | **19.6** | 2.04 | 1.41 | 0.96 |
| hub_fill | **1.0** | 0.75 | 0.0 | 0.0 |
| ring_fill | **0.78** | 0.33 | 0.37 | 0.29 |
| n_comp3d | **1** | 7 | 9 | 12 |
| flatness | **0.26** | 0.72 | 0.62 | 0.89 |

Real multirotors are **one connected body, six-armed, flat (z is ~26 % of span), with a solid hub**. Generated shapes are highly fragmented (7-12 components), have no hub, are twice as tall relative to span, and their dominant angular harmonic is 2 rather than 6.

The `rotor_r` numbers (19.7 real vs ~5 generated) are partly an artefact of the same centimetre comparison at 48^3 versus 96^3, so they do not add evidence beyond `hub_r`. The `occ` medians round to 0.000 at these values and are printed only for completeness.

## Where this leaves the model

Two distinct deficits are now separated and measurable, which they were not before:

1. **Density** — fixed by guidance (`w` in 3-5). No retraining needed.
2. **Layout and connectivity** — real designs are one connected six-armed flat body; generated ones are a scattered cloud. Retraining longer lowers the noise-prediction loss but the component count has grown with training (7 -> 9 -> 12 across `w`, and earlier the pre-guidance samples were 1-2 comps at near-zero density), which suggests a mode-collapse-adjacent problem, not simple under-training.

The ranked candidate for the next architectural change is therefore **not more epochs but the UNet's missing full-resolution skip** plus a **connectivity-aware loss at the prior stage**, and a **supervised-arm prior** is worth considering only if the corpus really is nearly single-layout (the visual check showed three real shapes all with the same six-pod arrangement).

## Fast prior: the 70x speedup was a bf16 kernel fallback (round 41)

The old architecture was not intrinsically slow: **bf16 autocast made 3x3x3 Conv3d 168x slower** on this Ada card (387 ms vs 2.3 ms fwd+bwd at bs=64), a cuDNN fallback path. Measured per-conv at 6^3: 3^3 conv 476 ms, 1^3 conv 3.7 ms, separable 1185 ms, depthwise+point 14.9 ms.

After disabling autocast: **97 s/epoch -> 0.8-1.5 s/epoch (~70x), 2,283 epochs/hour**. The new `fast_prior.py` (8.2 M params, residual head, 96 x 6^3 latents, reuses the frozen VAE decoder) trains from scratch.

### Early visual check at 71 epochs

![Early validation grid](archive-early-check.png)

Rows 3-5 of that grid are generated shapes and they are a **closed radial rosette**: a central hub with six outer lobes on a ring. Real shapes (rows 6-8) are a hub with six pods on protruding arms. So at 71 epochs the model already produces coherent, centrally-symmetric multirotor-like planforms, which the old architecture never did at 3,000 epochs, with guidance.

This is early and not a result: the ring is closed rather than arm-like, and true layout requires more training. The long run continues.

## Round 42: regression diagnosed as a learning-rate defect, not architecture

At 241 epochs the generated shapes had **regressed into blobs** (rows 2-3 of the 241-epoch grid) while the loss kept falling 1.019 -> 0.715. Shapes were better at 71 epochs than at 241. That pattern, good early then collapsing while the loss decreases, is an optimisation-schedule signature: a flat `lr=3e-4` from step 0 with a zero-initialised residual head is too hot, so the model drifts into a smooth mean-ish solution that the squared error likes and structure does not.

Fix: 2 % linear warmup then cosine decay to 1 % of peak. Restarted from scratch with a much longer budget (6,000 epochs / 150 min). The regressed checkpoint was archived as `fast_prior-lr3e4-regressed.pt`, not deleted, so the comparison stays auditable.

This is the second scheduling bug found by looking at images rather than loss: the first was the bf16 kernel trap, this is the un-warmed LR. Both cost more than any architecture change would have.

## Round 42 interim (71 epochs, warmup+cosine): rosettes hold, different sample per seed

The scheduled restart reproduced the 71-epoch behaviour: rows 1-2 of the new grid are again closed six-lobe rosettes around a hub, and now **differ between the two seeds** (one is a full disc with a dark centre, the other a lobed disc), which is the noise diversity the old pipeline lacked. Loss is higher at the same epoch (0.865 vs 0.815) because the warmup is still in progress; loss comparability across schedules is not meaningful and is not used as evidence here.

Still short of the real targets: real shapes read as a hub with a ring of separated pods plus distinct arms; generated ones are a filled lobed disc. Training continues for the 150-minute budget.

## Round 42: the shape plateau IS a conditioned-vs-unconditioned, not an epoch, problem

Status at 413 epochs (warmup+cosine): the generated rows have gone **shredded** (scattered fragments), while 71-epoch samples were clean rosettes and 241-epoch samples were blobs. Three checkpoints, three different failure modes: rosettes -> blobs -> shards. A model under simple under-training does not cycle through modes like that. The pattern is a trajectory oscillating around a denoising target it never pins down, which is what an inconsistent conditioning signal produces.

Evidence for that reading: earlier in this project, sampling with the *null* branch (`w=0`) also produced sparse output, and the conditioning effect measured as small compared with the noise-seed effect. The conditioning here is `predict_performance` on a 32^3 block-max-pooled occupancy, while the prior denoises 6^3 latents after a 8x downsample - two different spatial views of the same shape.

Decision: **the next run trains unconditional** (no conditioning term, no null dropout) and that is the model that gets the long budget. At 2,283 epochs/hour, an unconditional model either learns the corpus's radial-pod distribution cleanly within a few hundred epochs or it does not, and either answer is informative. Steering is a later problem that can be re-attached once the base distribution is credible; conditioning on a surrogate that is weak (historical real-validation R^2 0.119-0.313) is not worth destabilising the generator for.

## Round 42: unconditional run at ~129 epochs

![Unconditional samples at ~129 epochs](archive-uncond-111.png)

Rows 0, 2, 3 are generated (six panels each); rows 4-8 are real. The unconditional model at ~129 epochs produces **large multi-lobed bodies with distinct outer lobes and a flat, symmetric planform**, much closer to the real airframes than anything the conditional model produced. One row is nearly empty, so the distribution is not yet stable, but the failure mode is "sometimes nothing" rather than "always fragmented".

This supports the conditioning-instability explanation: removing the weak surrogate conditioning improved the base distribution. The run continues toward 20,000 epochs / 180 minutes; validation will be on images against real shapes, as instructed.

## Round 43: the real blocker was the dihedral augmentation, proven by controlled run

Rooting out the mode-cycling took a bisection, each step measured:

1. **Sampler?** Swept `w` and `n_steps`, then `t_start` in {None, 250, 150, 100}. `w` and `n_steps` barely moved occupancy; starting later made it **worse** (all-zero). Sampler exonerated.
2. **Data/decoder?** Denormalising the whitened latents reproduces `train_raw` to 9.5e-7, and the frozen decoder returns identical occupancy for both. Data and decoder exonerated.
3. **Loss/architecture?** On one fixed batch the network reaches MSE 0.002. On the real data stream it plateaus at 0.68-0.73. The architecture can fit; the data stream is the problem.
4. **Controlled A/B on the same 32 samples**, identical seeds: **without augmentation** the loss goes 0.655 -> 0.457 -> 0.399 and keeps falling; **with dihedral augmentation** it plateaus at 0.894 -> 0.787 -> 0.723.

Why it hurts: the corpus latents are near-isotropic. `corr(z0, rot90(z0)) = 0.088`, `corr(z0, flip) = 0.06-0.16`. A 90-degree rotation of these latents is not another valid member of the distribution; it is a different object that the network is asked to predict for the same conditioning. That inflates the irreducible loss floor by ~0.3 and the model never leaves it.

The old pipeline inherited this same augmentation (`args.aug=True` by default in `ldm_train.cmd_diff`) and its own comment justified it as a free 8x from an "axial" corpus. That justification does not hold on measured latent correlations, so this is a shared root cause across both architectures, not a quirk of the fast model.

Fix: augmentation disabled by default in `train_fast_prior.py` (opt-in `--augment`), and a fresh 150-minute unconditional run started. The augmented checkpoint is archived, not deleted.

## Round 44: post-fix trajectory (loss 1.06 -> 0.46, shapes consolidating)

With augmentation removed, the unconditional run's loss falls steadily instead of plateauing: 1.06 at epoch 1, 0.53 at 204, **0.463 at 311**, still decreasing. Visuals follow it for the first time:

* ~152 epochs: scattered, diffuse
* ~204 epochs: noisy blobs
* **~330 epochs: compact solid bodies** (row 0 of the grid), no longer disintegrating into fragments

Still far from the real targets (rows 4-8: hub plus separated pods). One row is near-empty, so coverage is not yet stable.

Measured caveat now on record: the frozen VAE decoder produces **logits from -212 to +121** on real latents. It is an extremely sharp classifier of latent space, so small latent errors flip large numbers of voxels. Any comparison of generated vs real geometry through this decoder amplifies latent error, and a cleaner decoder is a separate arm worth testing if the generated shapes keep having ragged edges after convergence.

The controlled exploration is written up in [exploration-log-aircraft-generator.md](<exploration-log-aircraft-generator.md>).

## Round 44 (later): 621 epochs, loss 0.356

Rows 0, 1, 2 are generated; rows 3-7 real. Generated shapes at ~640 epochs are **partial rosettes**: one sample shows a clear six-lobe arrangement around a central void with debris around it (row 1, panel 3), others show a central body with lobes. They are still ragged and contaminated with speckle, and most panels show loose fragments.

Reading: the model is now producing the right *kind* of structure (central body + radial lobes) but with noisy components. Loss at 0.356 is a third below every previous plateau, and still declining. The remaining speckle has an obvious candidate cause that is now measured rather than assumed: the frozen VAE decoder's logits span -212 to +121, so a latent that is merely close to a real one decodes with many boundary voxels flickering.

Training continues. The exploration record is in [exploration-log-aircraft-generator.md](<exploration-log-aircraft-generator.md>).

## Round 45: 968 epochs, loss 0.294 — structure consolidating, coverage uneven

Rows 0-2 generated, rows 3-7 real. At ~968 epochs several generated panels now show a **central hub with distinct radial lobes** in planform (row 1 panel 3, row 2 panels 2 and 5), the first time the generated geometry has matched the real topology of "one body plus radial appendages". Loss 0.294, still declining.

Honest remaining defects, visible in the same grid:
* speckle and detached fragments around the main body in most panels
* row 0 is thinner/fainter than rows 1-2, so sampling is not yet uniformly dense across seeds

Neither is being called success. The run continues toward its 150-minute budget, and the next image check decides whether the fragments are a training-budget artefact or the VAE decoder sharpness problem (logits -212..+121) noted above.

## Round 46: wide-seed grid at ~1,050 epochs, and a quantitative check of latent scale

Sampled 3 seeds across 3 regimes (9 shapes) instead of 2. Generated panels now show a **vertical mid-plane plus radial lobes**, and the real airframes show the same vertical-plane-plus-radial-pods pattern. So the coarse topology is converging.

Quantitative check of a plausible speckle cause: generated latent scale vs real. Real latents have `std 1.000`, `|x| mean 0.671`, `max 13.9`; generated at ~1,100 epochs have `std 0.802`, `|x| mean 0.565`, `max 6.49`, i.e. **84 % of the real magnitude**. So the prior is not inflating magnitudes. The earlier "inflation" hypothesis was wrong and is recorded as refuted.

Machine check while this ran: GPU 2,169 MiB used, 87 % utilisation, 57 C; host free 5.46 GiB by the guard. The run is healthy and within budget.

Remaining visible defect: speckle and detached fragments, worst in the densest panels. The decoder's logit range (-212..+121) remains the leading explanation, and it is testable in one run: decode the same generated latents with and without the VAE's latent quantisation and compare fragment counts.

## Round 47: 2,054 epochs, loss 0.268 — layout reproduced

Row 1 of the grid now contains a generated shape that is **structurally the same kind of object as the real ones**: a central hub with four to six separated, roughly radially arranged pods and no speckle. Six of the nine generated panels show a clean, solid, multi-lobed planform; the rest range from compact bodies to one sparse panel.

Side-by-side reading of the two topologies:
* real (rows 3-7): central hub, radial pods on protruding arms, very flat
* generated at 2,054 epochs: central hub, radial pods, sometimes as connected lobes rather than arm-mounted

So the pipeline now reproduces **the class of object**, which nothing before this session did. What it does not yet reproduce: arm separation, the precise six-fold angular arrangement, and per-seed consistency.

Loss history across this run: 1.06 (start) -> 0.607 (152) -> 0.463 (330) -> 0.356 (640) -> 0.294 (968) -> 0.259 (1,674) -> 0.268 (2,035). It is flattening near 0.26, which is the expected floor for a v-prediction MSE on this latent scale; further shape gains will come from sampling and decoder choices, not from more epochs on this objective.

## Round 48: what the remaining speckle actually is (measured, not guessed)

Testing four candidate explanations on the ~2,140-epoch checkpoint, each with a control:

| hypothesis | test | result |
|---|---|---|
| decoder sharpness | sweep decode threshold over -1.0, 0.0, +1.0 | component counts barely move (12/3/2 -> 14/5/2) | **refuted** |
| sampling noise | average 4 latents (ensemble) | components **worse** (10/15/13), occupancy collapses | **refuted** |
| single-sample variance | 3 seeds, n_steps 50 | components 9/2/5 | partially explains spread, not all |
| **latent under-dispersion** | per-channel std vs real | generated std **0.696 vs real 0.972 (72 %)**, per-channel correlation **0.14**, 0 channels over/under by 2x | **supported** |

A magnitude correction (multiply the generated latent by 1.15-1.45) was also tested and does **not** merge fragments (components 9/2/5 -> 11/4/6). So the fragments are not a scaling artefact either: they are separate blobs in the latent itself, and no post-hoc reshaping fixes that.

Interpretation: the prior has learned the *location* of structure but is systematically too conservative about magnitude per channel, and it places some mass as isolated islands. Real validation shapes are **always 1 component, 0 fragments**; generated ones range 2-14 components.

## What that means for the next iteration

The objective is a plain MSE over the v-target, which is minimised by the conditional *mean* over plausible layouts; isolated islands are exactly what a mean-seeking regression produces when two layout modes disagree. The standard remedies are classifier-free guidance **with a conditioning signal that has real learned structure** (tested earlier: guidance alone moved occupancy 54x), or an explicit connectivity term. Both are new experiments with preregistered criteria, not tweaks.

## Round 49: first held-out validation with fixed criteria (3/4 pass)

Criteria were written into `validate_fast_prior.py` before it first ran on the converged checkpoint, and seeds 10001-10005 had never been used for any decision.

| criterion | real reference | generated | verdict |
|---|---|---|---|
| V1 median occupancy within real min-max | 0.41 % - 6.27 % | **0.59 %** | PASS |
| V2 >= 50 % single 26-connected component | 100 % | **20 %** (1 of 5) | **FAIL** |
| V3 >= 80 % non-empty (> 100 voxels) | 100 % | 100 % (416-1,198 voxels) | PASS |
| V4 seed spread < 10x | - | 2.9x (416-1,198) | PASS |

Full record: `fastrun-uncond/validation-heldout.json`.

So the generator is now in the right **density and stability regime**, and produces multirotor-scale objects reliably, but only one sample in five is a single connected body. Real airframes are single-component 100 % of the time at voxel level (measured on 40 validation shapes).

This is a clean, honest statement of where the work stands: **density fixed, coverage fixed, connectivity not fixed.**

### The image that goes with it, read honestly (round 49b)

![Held-out validation grid](../../../../../research_programme/release_dec07/fastrun-uncond/heldout-final.png)

Rows 0-2 generated (seeds 10001-10003 x 3 regimes), rows 3-7 real. Two facts the numbers alone would have hidden:

1. **V1 is technically but misleadingly true.** The median occupancy (0.59 %) falls inside the real range because the real range is wide (0.41-6.27 %), not because the shapes match. Several generated panels are sparse scaffolds.
2. **A failure mode appears that no earlier sample showed:** hollow rings and open rectangles (row 0 panel 3, row 1 panels 1-3 right side). These are not fragments of a body; they are closed outlines with empty interiors. Row 1 panel 6 is a solid disc, also not an airframe.

So the honest summary is narrower than "3/4 pass": the generator is in the right **scale and density regime**, it does not degenerate, and it occasionally produces a clean hub-and-pods object, but it is **not yet producing aircraft reliably**. Two of three held-out rows contain no aircraft-like object at all.

That makes connectivity (V2) and the new ring/disc mode the two blocking defects, and both are layout defects, exactly what the earlier descriptor analysis predicted.

## Round 50: mean-seeking is measurable, and post-hoc fixes do not work

Measured on the converged (2,542-epoch) unconditional prior:

| statistic | real latents | generated |
|---|---|---|
| per-sample L2 norm mean | 141.7 | 104.0 |
| norm **std dev** | **25.7** | **11.4** |
| per-channel std | 0.972 | 0.696 |
| per-channel std correlation | - | 0.14 |

The generated latents are not just smaller, they are **far less variable**: half the norm spread. That is the fingerprint of a regression that has converged on the conditional mean of the layout distribution. Two post-hoc remedies were tested and both **failed**: threshold sweeps (-1..+1) barely change components, and rescaling every sample to the real mean norm leaves component counts unchanged (4,1,8,6,5 -> 4,4,8,8,6). A mean-seeking model cannot be repaired at inference.

## Round 50 fix: connectivity term in the loss

`fast_prior.Diffusion.x0_consistency` adds a deterministic term to training: the implied clean volume `x0` must be locally smooth (3x3x3 mean) where it is above 0.5. It penalises islands and rings without moving where mass sits, and adds no random sampling. Weight 0.5, applied to the unconditional run.

Early read at 65 epochs: shapes are **solid, connected and lobed** with no rings or detached islands, which none of the earlier runs showed at this epoch. That is a promising sign and nothing more; 65 epochs is far too little to claim convergence, and the old plateau took 1,000+ epochs to reach its best shapes. The 150-minute run is in progress and will be judged by [validate_fast_prior.py](<../../../../research_programme/release_dec07/validate_fast_prior.py>) plus the rendered grid.

### Round 50b: connectivity run at ~130 epochs

![Connectivity run, ~130 epochs](../../../../../research_programme/release_dec07/fastrun-conn/conn-111.png)

Loss 1.179 and falling. Compared with the plateau run at a similar epoch, bodies are **filled and connected** rather than shredded: several panels show a single solid multi-lobed mass (row 0 panel 3, row 2 panel 9), and the filament-like single-axis spikes that dominated earlier runs are much reduced. Row 1 is still sparse, so per-seed reliability is not there yet.

This is consistent with the diagnosis but does not yet satisfy any criterion. The pre-registered pass still requires, on held-out seeds: >= 50 % single-component (V2), occupancy in range (V1), >= 80 % coverage (V3), spread < 10x (V4), plus the rendered grid actually showing hub-and-pods objects.

### Round 50c: connectivity term REFUTED — it produces filaments, not aircraft

![Connectivity run, 471 epochs](../../../../../research_programme/release_dec07/fastrun-conn/conn-471.png)

At 471 epochs the run shows **long thin strokes and comb-like filaments** along every viewing axis, not connected aircraft. Loss 0.90 and falling, but the regulariser is being satisfied by a degenerate solution: making x0 locally smooth is cheapest when mass is arranged in thin lines, which the mean filter rewards without any notion of a body.

The 65-epoch view looked promising only because early training has not yet found that degenerate solution. **The term is the wrong shape of regulariser and has been stopped.** Checkpoints are archived as `fastrun-conn`.

What this rules out: adding a smoothness prior on x0 as a proxy for connectivity. A correct connectivity objective would operate on the rendered or binarised volume (e.g. a differentiable component count or a distance-to-main-body penalty), not on the pre-threshold latent.

## Round 51: decode-space loss priced out before spending GPU time

The natural fix for connectivity is a loss on the binarised volume (component count / distance to main body). Cost measured before committing:

| operation | measured |
|---|---|
| decoder forward, batch 32 | **6,803 ms** |
| decoder forward + gradient to latent, batch 32 | 5,536 ms |
| decoder forward, batch 4, no_grad | 25.4 ms |
| current training epoch | ~1,400 ms |

The decoder runs 3 upsampling stages to 48^3 across 96->48 latent channels; a decode pass is **~370x the cost of a training step at the same batch size**. A per-step decode-space loss would therefore be ~300-400x slower (5,000x at batch 32). On this GPU that converts a 100-minute experiment into weeks, so it is **not viable at training time**.

What is viable: the decoder is cheap enough (25 ms per 4 samples) for **inference-time** work, and for a **periodic second loss** every N steps if N is large enough to amortise. Neither is the same thing as a per-step regulariser, and this is recorded now so the same idea is not proposed again as if it were free.

Conclusion carried forward: training-time shaping cannot reach the decoded volume on this hardware. The realistic levers are (a) a corpus-level move, keeping more layout diversity per latent, (b) conditioning that is strong enough to select a layout, or (c) accepting multiple components and reporting it honestly as a property of the samples.

## Round 52: target properties measured, then arm-count conditioning

Measured the **target** instead of guessing what "aircraft-like" means:

| property | corpus (200 train shapes) |
|---|---|
| connected components | **1 for 200/200** |
| median extent (x, y, z) | 37, 39, **13** (flatness 0.333) |
| occupancy p10 / median / p90 | 1.05 % / 2.26 % / 3.45 % |
| dominant arm harmonic | **6 (41 %), 4 (25 %), 2 (17 %), 3 (12 %)** |

So the corpus is not a single rigid layout; it has four real arm counts. The previous conditioning used a *surrogate-predicted performance vector* with held-out R^2 of 0.12-0.31, which cannot select a layout - that is why conditioning was weak and had to be dropped.

Replaced it with a **label that is a property of the target**: the dominant rotational harmonic of the planform, computed per shape and one-hot encoded (11 classes, counts 884 six-arm / 425 four / 299 two / 191 three / rest rare). Label script: `build_arm_labels.py`; counts in `fastrun-arm/arm_labels.json`.

Smoke test: trains at the same 1.3-1.4 s/epoch with 11-class conditioning, loss 0.68 by epoch 68. Long run launched, and at inference the arm count is now a **steerable input** rather than a hoped-for side effect, which is also what the paper's "steerable generation" claim needs.

## Round 53: steering test at 292 epochs — partial, preregistered result is FAIL

Preregistered criteria were written into `test_steering.py` before any arm-conditioned checkpoint was sampled.

| criterion | required | measured | verdict |
|---|---|---|---|
| S1 diagonal accuracy | >= 50 % | **52.6 %** (chance 25 %) | PASS |
| S2 row argmax matches request | 4 of 4 rows | 2 of 4 | **FAIL** |
| S3 median occupancy in corpus range | 1.0-3.5 % | **1.22 %** | PASS |

Per-request behaviour (3 seeds each):

| requested | detected |
|---|---|
| 2 arms | 4, 4, 3 |
| 3 arms | 6, 2, 3 |
| 4 arms | **4, 3, 4** |
| 6 arms | **6, 6, 6** |

**What actually works:** 6-arm conditioning is reliable (3/3, and the 6-lobe rosette is visually unmistakable), and 4-arm produces a clear four-pod X planform. **What does not:** 2- and 3-arm requests are not honoured, probably because those classes are rarer (299 and 191 of 1,966 shapes) and because the corpus's dominant visual mode is six-fold, so a weakly-conditioned sample falls back to the 6-arm prior.

So the honest claim available today is narrower than "steerable generation": the model **responds to an arm-count condition for the two most frequent layouts**, at 52.6 % overall agreement with chance at 25 %, from 292 epochs of a run that is still training.

This is not yet sufficient for the paper's steering claim. The claim stays retracted until either (a) more training lifts 2- and 3-arm rows, or (b) the claim is rewritten to what the data supports.

## Next step (revised, bounded)

Test **B on the existing 172-epoch checkpoint first**, since it needs no training. If `w=2..3` moves occupancy by more than 10x toward the corpus range, that is real progress on the current weights. If it does not, do **A** and retrain a short smoke run, then re-apply the same preregistered test. Both paths are measurable, and neither requires another multi-hour blind run.