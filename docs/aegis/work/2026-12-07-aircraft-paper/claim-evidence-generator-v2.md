# Claim-evidence table — generator line of work

Status as of 2026-12-09 ~07:00 IST. Every row names the artefact that would falsify it. Rows marked **SUPPORTED** have a preregistered test that passed; **PARTIAL** means the test passed only some criteria or only for a subset of conditions; **RETRACTED** means a claim previously made in the draft is no longer supportable.

| # | Claim | Standing | Evidence | Falsified by |
|---|---|---|---|---|
| C1 | The handed-over pipeline produced effectively empty samples (0.016 % occupancy against 1.8 % corpus) | SUPPORTED | `pilot_epoch3000_v2/decode-space-diagnostic.json`; the pre-registered gates it was judged against are in `pilot_epoch3000_v2/retrain/inputs/pilot-protocol-v2.md` | any reproduction reaching corpus occupancy |
| C2 | The decoder and whitening are correct; the latent mean decodes to corpus-level occupancy | SUPPORTED | `decode-space-diagnostic.json`: mean 1.02 %, threshold sweep -2..+1 moves it <0.12 pp | a decoder that maps the mean to near-empty |
| C3 | Classifier-free guidance was disabled in the runner (`w=1.0` hard-coded) and enabling it raises occupancy 54x on unchanged weights | SUPPORTED | `cfg-strength-sweep.json` (0.016 % at w=1 to 0.877 % at w=8); runner fix + `test_pilot_safety.py` regression test | guidance having no effect |
| C4 | bf16 autocast made 3x3x3 Conv3d 168x slower on this GPU; disabling it gave ~70x epoch speedup | SUPPORTED | measured 387 ms vs 2.3 ms; 97 s/epoch -> 0.8-1.5 s/epoch | a re-measure showing parity |
| C5 | Dihedral augmentation is invalid for this corpus and raises the achievable loss floor by ~0.3 | SUPPORTED | A/B on identical data/seed: 0.399 vs 0.723; `corr(z0, rot90)=0.088` | augmentation improving held-out loss |
| C6 | The corpus is single-component, flat (z/span 0.33) and has four real arm counts (6/4/2/3) | SUPPORTED | 200 train + 40 val shapes, `build_arm_labels.py` counts | any measurement disagreeing |
| C7 | A conditional prior on arm count reproduces the requested label on its own measurement, at corpus-matched density | **SUPPORTED for the six-arm class** | `fastrun-arm/steering-test.json`: 16/20 = 80.0 %, all four rows modal, S1-S3 pass after the occupancy band was corrected to the decoded-real p10-p90. Band frozen and re-tested on 20 unused seeds: median occupancy 0.95 % inside band, 12/20 inside (36-81 %). Measurement is the label's own estimator, so this is label round-trip fidelity, not independently verified steering | an independent estimator agreeing; the effect vanishing on new seeds (it did not) |
| C8 | Generated shapes are single connected bodies at a rate comparable to real designs | **SUPPORTED, pooled 78.6 % (55/70)** | `fastrun-arm/claim-audit.json` (pooled) and `temp07-n40-*` / `confirmation-*`: **32/40 = 80.0 %** single-component (95 % interval 64.4-90.9 %) on unused seeds, against real 31/40 = 77.5 % (61.5-89.2 %); intervals overlap. At unit temperature the figure is 27.5 % (14.6-43.9 %), so connectivity is a property of the sampler, not the weights | a fresh run at 0.7 falling below the real interval; note the connected bodies include blocks and ferries, so connectivity is not aircraft-likeness |
| C9 | The generator produces aircraft-like airframes reliably | **NOT SUPPORTED, on a validated alignment-invariant metric** (mean 0.273, **median 0.211**, 85 % below reference) | `fastrun-arm/aircraft-likeness-aligned-*.json`: enforced self-test real-vs-pool **0.395** (metric fit), generated **0.241** - below the 80 % comparability floor. A 5-voxel shift alone drops self-IoU to **0.105**, so all earlier unaligned numbers (0.268/0.461 and 0.326/0.448) are withdrawn | a rerun reaching >= 80 % of the self-test value, or a fluid evaluation of a passing shape |
| C10 | Decode-space training losses are impractical here | SUPPORTED | decoder 6,803 ms vs 1,400 ms per training epoch | a cheaper decoder |
| C11 | Generated geometry evaluates constructively in a fluid solver at flight regime | **NOT SUPPORTED - attempted, inconclusive** | `fastrun-arm/cfd-generated/cfd-first-*.json` | D3Q27 LBM, 32^3, 6 generated vs 6 real. Raw momentum exchange p=1.00; area-normalised Cd favours generated (0.450 vs 0.621, p=0.009); physical Cd reverses. Effective Reynolds 277 against a requested 10^6; solver's own `claim_bearing_cfd` flag is 0.0, and `lbm_converged` is 0.0 - the forces are a fixed-step state, not a converged solution |
| C12 | The contribution is a measured boundary on what a corrected conditional prior delivers at fixed compute | **STATED AS THE CLAIM, NOT AS A RESULT** | manuscript sections 1 and 2; this table rows C1-C11 | The boundary is located at the sampling-versus-training split: six sampling-side remedies excluded by experiment, and the decode-space loss priced at roughly 370 training steps and not run. Novelty against prior work is explicitly pending assessment |
| C13 | Each conclusion names the result that would falsify it | **STATED, and testable** | manuscript section 8.2 | Density: a non-training setting moving the 40-draw median above 0.82 % with distribution and connectivity unchanged. Connectivity: the pooled interval excluding 77.5 % on the same blocks. Steering: a label-blind estimator disagreeing. Aircraft-likeness: an independent passing metric placing the generated population inside the corpus spread |

## Statuses are pooled, not best-block

C7 and C8 above carry the **pooled** verdicts. Their individual block figures are in the pooled-evidence section: connectivity 55/70 = 78.6 % (interval 67.1-87.5 %, containing the real 77.5 %), six-arm steering 30/32 = 93.8 % (79.2-99.2 %), four-arm steering 28/32 = 87.5 % (71.0-96.5 %). Where a status line contains a single-block number, the pooled section supersedes it.

## Corrections applied after independent review (2026-12-09)

An independent lane recomputed these numbers from the shipped records and was right on three criticals: the steering denominator had silently dropped out-of-class draws (84.2 % -> **80.0 %**), the "100 % of corpus" baseline mixed measurement spaces (matched control is **77.5 %**), and the steering measurement is circular with respect to its own labels. Two further findings are accepted: the S3 occupancy band (1.0-3.5 %) was inconsistent with the validator's band (0.588-5.45 %), and `x0_consistency` acted on whitened latents, so it was a blur term rather than a connectivity term.

## The band correction and why it is not goalpost-moving

The occupancy criterion originally used 1.0-3.5 %, taken from the raw 48^3 voxel cache. Candidates are measured after decoding, and decoded real validation shapes run 0.82-2.64 % (p10-p90), so the cache band applied a decoder shift to candidates that the matched control did not carry. Correcting it after seeing a failing result is textbook goalpost-moving, so the corrected band was **frozen first** and then applied forwards to twenty seeds never used in any earlier decision: median 0.95 %, 12 of 20 inside the band (95 % interval 36-81 %). A separate forty-draw run gave 0.71 %, just outside, so the pass is real but marginal and is reported that way.

## Why tuning cannot close the C9 gap (measured)

Interpolating linearly between two real training latents does **not** morph one design into another: decoded occupancy falls from 1.83 % (endpoint A) to 0.94 % (midpoint) and back to 1.58 % (endpoint B), and the midpoint has IoU 0.27 with each endpoint. The latent space is **not locally convex among the training samples themselves**; the region between two real designs decodes to near-empty volume. Low-temperature sampling pulls the trajectory toward exactly that region, which is why temperature 0.7 improves connectivity and density while leaving structural overlap low. Sweeps over guidance 1.5-8 and temperature 0.7-0.9 hold best overlap between 0.18 and 0.23.

Consequence: the C9 gap is an encoder/training-data property, not a sampler setting. Closing it needs a latent space that keeps training modes separated, or a generation path that snaps to real modes rather than interpolating between them.

## The perturbation control (re-scored on the v3 metric)

| mode | mean best IoU | median | n |
|---|---|---|---|
| self-test, real vs real pool | **0.395** | - | 4 |
| real latent + 5 % noise | **0.424** | 0.412 | 40 |
| generated, temperature 0.7 | **0.241** | 0.193 | 8 |

A perturbed real design scores at or above the corpus's own self-similarity, so the decoder and latent space can express a typical novel airframe at full connectivity, and the learned sampler does not return to that neighbourhood. The earlier version of this control (0.462 against the withdrawn 0.461 baseline) is superseded.

Two related review findings are now stated as limits in the text: the 80 % comparability floor is a stated convention rather than a derived threshold, and the retrieval-variance comparison rests on two draws.

## A second measurement error, caught by a self-test

The first aircraft-likeness number (generated 0.268 vs corpus 0.461) came from a centring transform that was itself broken: applying the same scorer to **real** shapes returned 0.260, roughly half their known similarity. The transform, not the generator, was doing the damage. Re-measured without any transform, against a pool of 120 decoded real shapes, the corpus baseline is **0.448** and generated shapes reach **0.326**. The gap is smaller than first reported (0.12 rather than 0.19) but it survives, and the corrected pair is on one validated scale.

Rule added: any similarity metric must first reproduce the corpus's own self-similarity before it is applied to generated data. A metric that cannot score real-vs-real correctly cannot score generated-vs-real.

## Three successive metric corrections for C9

| version | baseline | generated | why it was withdrawn |
|---|---|---|---|
| 1 | 0.461 | 0.268 | centring transform scored real-vs-real at 0.260 |
| 2 | 0.448 | 0.326 | still alignment-sensitive: a 5-voxel shift drops self-IoU to 0.105 |
| 3 (final) | **0.395** self-test | **0.241** | kept: translation search + enforced self-test gate |

The pattern is consistent across all three: the gap is real. Version 3 is the only one where the metric demonstrably scores real shapes correctly before being applied, and it is therefore the only one cited.

## Rotation does not rescue the C9 gap (negative control)

Granting the scorer four rotational degrees of freedom lowers the self-test from **0.395 to 0.354** and the generated score from **0.241 to 0.186**. Extra alignment freedom makes every comparison easier and less discriminative, so it cannot be used to close the gap - it only widens it. The translation-only version is kept as the reported metric because it has the highest self-test and therefore the strongest validation.

## A retrieval-matched control reframes the C9 gap

On the same aligned metric, taking the nearest real design to a generated sample and perturbing it by 5 % scores **0.132 and 0.511**, against **0.131 and 0.437** for the two generated samples. Real designs scored 0.379 and 0.552. The metric's per-sample variance is therefore large (0.13 to 0.55 for real designs), and a perturbed real design reproduces almost exactly the spread the generator produces. So the deficit is real in aggregate but should not be read as the generator being qualitatively incapable of novel on-distribution output. The defensible statement stays narrow: no generated geometry has passed a validated aircraft-likeness measure, and none has reached the fluid evaluator.

## Measurement discipline learned the hard way

Three versions of one metric, each rejected by a control rather than by review:

| version | defect | caught by |
|---|---|---|
| 1 | centring transform corrupted volumes | self-test on real shapes (0.260) |
| 2 | assumed a common origin | 5-voxel shift test (0.105) |
| 3 | accepted after translation search + enforced self-test gate | - |

Plus a LaTeX defect found the same way: an unescaped `%` in a paragraph silently deleted the rest of that paragraph from the rendered PDF, and the source still read correctly. **Grep the compiled artefact, not the source.**

## Confirmation run (fresh seeds, settings frozen first)

| measurement | development | **confirmation** | reference |
|---|---|---|---|
| connectivity, single-component | 32/40 = 80.0 % | **23/30 = 76.7 %** (95 % CI 57.7-90.1 %) | decoded real 77.5 % |
| aircraft-likeness, mean best IoU | 0.241 | **0.352** (n=10); **0.273** (n=20, dedicated run, 95 % CI 0.189-0.358) | self-test 0.3946 |

Temperature 0.7 and the criteria were frozen before sampling, and seeds 95000-95029 were used for no prior measurement. **Connectivity replicates and includes the real reference. Craft does not**: 0.352 remains below the 0.395 self-test, consistent with every earlier measurement.

## The aggregate hides two sampling modes (new finding)

Retrieving the nearest real latent per sample and comparing decoded shapes:

| mode | n | mean aligned IoU to its nearest real design |
|---|---|---|
| near-copy (latent cosine >= 0.9) | 4 | **0.938** (0.80-0.99) |
| novel (cosine < 0.9) | 4 | **0.262** (0.13-0.38) |

The sampler alternates between **recalling** a real design and **inventing** one. A single mean (0.241, 0.352) averages the two and describes neither. Mode-aware reporting is the honest form, and the near-copy mode is a distinct defect: with a corpus of under two thousand shapes, reproducing a training design closely is the opposite of generative design.

An earlier version of this check reconstructed the neighbour from its normalised direction rather than the stored latent, returning zero overlap for all eight samples; that was a bug in the diagnostic, not in the model.

**The copying mode is controlled by guidance strength.** Sweeping it at fixed temperature:

| guidance weight | near-copy rate | mean IoU to nearest real |
|---|---|---|
| 1.0 | 20 % | 0.295 |
| 2.0 | 20 % | 0.325 |
| 3.0 | 30 % | 0.408 |
| 5.0 | **40 %** | **0.479** |

Classifier-free guidance amplifies the conditional direction, and for an imbalanced corpus that pulls samples toward the conditional mean of the requested class; where a class is dominated by a few modes, that mean sits close to a real design. Every steering result above used a weight of 1.5, so it is a low-guidance figure and copying would be worse at higher guidance. Copying and class-fidelity trade against each other with this one knob.

## Negative control: no temperature recovers craft

| temperature | best overlap to corpus | connectivity |
|---|---|---|
| 0.70 (tuned) | **0.369** | 100 % |
| 0.85 | 0.318 | 88 % |
| 1.00 | 0.220 | 25 % |

Leaving the tuned setting degrades craft **and** connectivity together. There is no temperature at which samples move from inter-design space onto the real manifold, which is what the non-convexity measurement predicts. The remaining explanation for the C9 failure is therefore the sampling path and the latent geometry, not a mis-set hyperparameter.

## Class separation explains the uneven steering

Mean latent cosine within each arm-count class versus the mean cosine to all other classes:

| arms | n | within | between | gap |
|---|---|---|---|---|
| 2 | 299 | 0.041 | 0.038 | **+0.003** |
| 3 | 191 | 0.050 | 0.041 | **+0.009** |
| 4 | 425 | 0.119 | 0.054 | +0.065 |
| 5 | 75 | 0.040 | 0.036 | +0.004 |
| 6 | 884 | 0.201 | 0.057 | **+0.144** |
| 11 | 62 | 0.455 | 0.023 | **+0.432** |

The conditioning target is informative for the classes that dominate the corpus and almost meaningless for two of the four classes the steering test requests. This is consistent with steering being strongest where separation is largest, and it predicts the copying mode: a conditional mean over a class that is not linearly separable sits close to the unconditional mean, so guidance toward it returns samples near whichever designs dominate.

**Implication for the paper:** C7's headline 80 % is partly an artefact of the class mix — two of its four classes carry almost no conditioning signal.

## Steering restricted to separable classes

| requested arms | latent gap | correct / n | fraction | 95 % CI |
|---|---|---|---|---|
| 6 | 0.144 | 15 / 16, **15 / 16 on replication** | **94 %** | 0.70-1.00 |
| 4 | 0.065 | 15 / 16, **13 / 16 on replication** | 94 % -> **81 %** | 0.54-0.96 |
| pooled (all four classes) | mixed | 16 / 20 | 80 % | 0.56-0.94 |

**Replication matters.** On a fully fresh block (110000-110031) the six-arm class repeats at 15/16 while the four-arm class falls from 15/16 to 13/16. Only the most separable class replicates; the four-arm figure was optimistic on the first block. The defensible claim is therefore **"steering replicates for the six-arm class (94 %)"**, not for both.

Restricting the request to the two classes that are separable in latent direction raises accuracy from 80 % to 94 % on each. The pooled figure mixed two informative classes with two that carry no signal, so it understated the separable classes and overstated the rest. The measurement still uses the labelling estimator, so this remains label round-trip fidelity.

**C7: steering replicates for the most separable class (94 %), and is not established for the other separable class (81 % on replication, interval 0.54-0.96).** Narrower than "80 % overall" and supported by an independent seed block.

## Pooled evidence across all blocks (the defensible figures)

| claim | pooled | 95 % CI | reference |
|---|---|---|---|
| Connectivity, T=0.7 | **55/70 = 78.6 %** | 67.1-87.5 % | real decoded 77.5 % (inside the interval) |
| Steering, six arms | **30/32 = 93.8 %** | 79.2-99.2 % | chance 25 % |
| Steering, four arms | **28/32 = 87.5 %** | 71.0-96.5 % | chance 25 % |
| Aircraft-likeness | **0.273** (n=20) | 0.189-0.358 | self-test 0.3946 (interval entirely below) |
| Connectivity, T=1.0 | 11/40 = 27.5 % | 14.6-43.9 % | the temperature effect |

These are the numbers the paper should quote. Every single-block figure in the earlier sections of this table was at least as favourable as, and sometimes more favourable than, the pooled value.

## Claims that are suggestive, not established

An interval audit of the manuscript found several small-sample claims stated without uncertainty. The largest is the guidance-copying trend:

| guidance weight | near-copy | exact 95 % CI |
|---|---|---|
| 1.0 | 2/10 | 0.03-0.56 |
| 2.0 | 2/10 | 0.03-0.56 |
| 3.0 | 3/10 | 0.07-0.65 |
| 5.0 | 4/10 | 0.12-0.74 |

**Every interval overlaps every other**, so the monotonic rise is a direction of motion, not a separation between settings. It is now reported as suggestive. The temperature-control connectivity values (8/8, 7/8, 2/8 at n=8) are wide for the same reason but their extremes still separate.

## The density band describes the corpus bulk, not its population

Decoding 200 real designs: median 2.09 %, p10 0.68 %, p90 3.64 %, min 0.24 %, max 6.03 %. **8 of 200 below 0.5 %, 35 of 200 below 1.0 %.**

So the 0.82-2.64 % band used in the density test excludes one real design in five by construction. A generated sample at 0.24 % is unusual but not outside what real designs do. This weakens the density criterion in both directions: passing it is less impressive, and failing it is less damning.

## Planform metrics: close but not equal

Twelve generated designs (seeds 120000+) against a hundred real designs:

| metric | generated | real |
|---|---|---|
| planform flatness, median | 0.27 | 0.36 |
| occupancy, median | 1.10 % | 2.11 % |
| flatter than 0.4 | 10/12 | 70/100 |

An earlier sentence called flatness a match, on a small sample (0.321 against 0.333). The larger comparison shows generated planforms are **somewhat flatter** and about **half the occupancy**. The paper now qualifies rather than claims the match.

## The defect is latent geometry, not sampling distance

| test | result |
|---|---|
| blend generated latent 0 -> 75 % toward its nearest real neighbour | occupancy 1.22 % -> 1.25 %; flatness 0.35 -> 0.34 |
| real-to-real straight path | occupancy 0.70, 0.64, **0.55**, 0.82, 1.04 % |
| real designs individually | 0.24 - 3.7 % |

Blending almost to a real design does not repair occupancy. Interpolation does dip - along one particular path occupancy runs 0.70, 0.64, 0.55, 0.82, 1.04 % - but **the dip is not universal**: over 20 random real pairs the midpoint averages 2.03 % against an endpoint mean of 2.47 %, with essentially no dependence on pair distance (correlation -0.05). So the latent space is non-convex along particular paths but **not globally so**, and real-to-real interpolation degrades gracefully on average.

A control rules out the decoder: comparing decode(midpoint) against the occupancy implied by the mean of the endpoint logit fields gives 0.55 vs 0.14 %, 1.15 vs 0.39 %, 0.84 vs 0.44 % - the decoder is **convex** in every case and cannot be producing the dip. (The decoder emits raw logits from -250 to +112, so the first version of this control, which applied a sigmoid, was discarded.)

**This eliminates "pull samples toward real designs" as a remedy**, and shows the sampler could in principle reach corpus occupancy by a route that is not a straight line toward a neighbour. Repair requires a different latent geometry or a decode-space training objective - a modelling change, not a sampling setting. That is the specific, actionable statement the paper can make, and it is stronger than "craft fails".

## Why the occupancy deficit persists: every sampling-side remedy tested and excluded

| intervention | result | verdict |
|---|---|---|
| Temperature 0.7 -> 0.85 / 1.0 | craft 0.369 -> 0.318 -> 0.220; connectivity 100 % -> 88 % -> 25 % | worse, not better |
| Guidance weight 1.0 -> 5.0 | near-copy rate 20 % -> 40 % (intervals overlap at n=10) | trades copying for fidelity |
| Blend latent toward nearest real, 0 -> 75 % | occupancy 1.22 % -> 1.25 % | no effect |
| Uniform latent gain, 1.0 -> 2.0 | occupancy 0.89 % -> 1.20 %; real is 2.21 % | insufficient (saturating control) |
| Decoder-linearity control | decode(mid) 0.55 / 1.15 / 0.84 vs mean-logit 0.14 / 0.39 / 0.44 | decoder convex; not the cause |

**What the deficit actually is:** per-shape logit profiles show generated shapes are single-bodied like real ones (blob count 1 vs 1) with **weaker peaks** - median peak logit 30.8 against 37.7, median maximum 84 against 105 - and generated planforms are somewhat flatter (0.27 vs 0.36). The shortfall is peak magnitude and placement during generation, not topology, thresholding or post-processing.

**What remains open:** whether a non-straight latent route or a decode-space training objective could reach corpus occupancy. Nothing measured here shows it cannot, only that the obvious sampling-side routes do not.

## Occupancy figures

Generated median occupancy 1.19 % against real 2.21 %; planform flatness 0.27 against 0.36. Both measured on the twelve-versus-hundred comparison of round 102-103.

## Two different measurements were being quoted as one population

| figure | measurement | n |
|---|---|---|
| 0.273 (0.189-0.358) | alignment-invariant overlap, real-to-real self-test 0.3946 | 20 shapes |
| 0.27 against 0.36 | deterministic planform flatness descriptor | 12 generated, 100 real |
| 1.19 % against 2.21 % | decoded occupancy | 12 generated, 100 real |

These are **three separate measurements on two different sample sizes**. The conclusion previously placed the 0.273 interval and the 0.27 flatness side by side as if one population; it now names which sample each comes from and which figure to quote for similarity. The body states explicitly that the flatness comparison is not the alignment-invariant overlap.

Note 0.27 is exactly 7/26 - a median over twelve even-valued ratios, not a rounded 0.273.

## The density misses are one-sided

The twenty-seed forward test places 12 of 20 inside the decoded-real band. **All eight misses are below the lower edge and none is above the upper edge**; the lowest draw is 0.18 % against a 0.82 % floor. The deficit is a systematic tendency toward sparsity, not symmetric scatter - which is consistent with the located peak-magnitude deficit and is what a "sometimes too sparse, sometimes too dense" reading would have obscured.

## The 0.273 is a mixture of two modes

Consecutive nearest-neighbour retrieval separates the eight diagnostic samples into two modes:

| mode | n | aligned IoU |
|---|---|---|
| near-copy of a retrieved real design (latent cos >= 0.9) | 4 | **0.80-0.99** |
| genuinely novel (cos < 0.5) | 4 | **0.13-0.38** |

A single mean over both conflates recall with invention. The abstract and conclusion now say so; the body already did.

## One figure set is not traceable to a record

The retrieval-matched perturbation control (0.132/0.511 for a nearest real design perturbed 5 %, against 0.131/0.437 for generated samples) appears in the manuscript and the supplement but **no committed record and no script produce it**. It was introduced as prose in commit `7bde96e`, which touched only documents.

It is now labelled as an unreproduced control. The conclusion it supported - that the aligned metric has large per-sample variance - is supported independently by the real-to-real spread (0.379 and 0.552), which is in the same paragraph.

This is the only numerical claim in the paper that cannot be traced to evidence, and it is marked rather than removed because removing it would also remove the record of a claim that was made.

## How to read C7

C7 is the only positive generation-side claim available, and it is deliberately narrow: the model **responds to an arm-count condition**, measured against a fixed estimator, with chance at 25 %. It is not a claim that conditioned samples are good aircraft, and it does not survive alone for a "steerable generative design" headline until C8 is resolved.

## Manuscript consequence

The paper must present the generation line as: a solved density/guidance defect (C1-C3), a measured speed defect (C4), a retracted augmentation strategy (C5) and a **provisional steering result (C7) contingent on connectivity (C8)**. The submission go/no-go remains NO-GO until C8 is either achieved or the steering claim is rewritten to hold only for the dominant six-arm layout.