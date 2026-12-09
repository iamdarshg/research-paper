# Claim-evidence table — generator line of work

Status as of 2026-12-09 ~07:00 IST. Every row names the artefact that would falsify it. Rows marked **SUPPORTED** have a preregistered test that passed; **PARTIAL** means the test passed only some criteria or only for a subset of conditions; **RETRACTED** means a claim previously made in the draft is no longer supportable.

| # | Claim | Standing | Evidence | Falsified by |
|---|---|---|---|---|
| C1 | The handed-over pipeline produced effectively empty samples (0.016 % occupancy against 1.8 % corpus) | SUPPORTED | `pilot_epoch3000_v2/accepted-gate.json`, `pilot-protocol-v2.md` pre-registered gates; `decode-space-diagnostic.json` | any reproduction reaching corpus occupancy |
| C2 | The decoder and whitening are correct; the latent mean decodes to corpus-level occupancy | SUPPORTED | `decode-space-diagnostic.json`: mean 1.02 %, threshold sweep -2..+1 moves it <0.12 pp | a decoder that maps the mean to near-empty |
| C3 | Classifier-free guidance was disabled in the runner (`w=1.0` hard-coded) and enabling it raises occupancy 54x on unchanged weights | SUPPORTED | `cfg-strength-sweep.json` (0.016 % at w=1 to 0.877 % at w=8); runner fix + `test_pilot_safety.py` regression test | guidance having no effect |
| C4 | bf16 autocast made 3x3x3 Conv3d 168x slower on this GPU; disabling it gave ~70x epoch speedup | SUPPORTED | measured 387 ms vs 2.3 ms; 97 s/epoch -> 0.8-1.5 s/epoch | a re-measure showing parity |
| C5 | Dihedral augmentation is invalid for this corpus and raises the achievable loss floor by ~0.3 | SUPPORTED | A/B on identical data/seed: 0.399 vs 0.723; `corr(z0, rot90)=0.088` | augmentation improving held-out loss |
| C6 | The corpus is single-component, flat (z/span 0.33) and has four real arm counts (6/4/2/3) | SUPPORTED | 200 train + 40 val shapes, `build_arm_labels.py` counts | any measurement disagreeing |
| C7 | A conditional prior on arm count steers the dominant rotational harmonic | **PARTIAL** | `fastrun-arm/steering-test.json` at 858 epochs: 61.1 % diagonal vs 25 % chance, all four rows argmax-correct; strongest for the 6-arm class | retest on the final checkpoint failing |
| C8 | Generated shapes are single connected bodies (as the corpus is) | **NOT SUPPORTED** | held-out `validation-heldout.json`: 20 % single-component vs 100 % real | a held-out retest reaching the preregistered 50 % |
| C9 | The generator produces aircraft-like airframes reliably | **RETRACTED** | held-out grid `fastrun-uncond/heldout-final.png`: 2 of 3 rows contain no aircraft-like object; rings/discs appear | a held-out grid passing V1-V4 *and* visual review |
| C10 | Decode-space training losses are impractical here | SUPPORTED | decoder 6,803 ms vs 1,400 ms per training epoch | a cheaper decoder |

## How to read C7

C7 is the only positive generation-side claim available, and it is deliberately narrow: the model **responds to an arm-count condition**, measured against a fixed estimator, with chance at 25 %. It is not a claim that conditioned samples are good aircraft, and it does not survive alone for a "steerable generative design" headline until C8 is resolved.

## Manuscript consequence

The paper must present the generation line as: a solved density/guidance defect (C1-C3), a measured speed defect (C4), a retracted augmentation strategy (C5) and a **provisional steering result (C7) contingent on connectivity (C8)**. The submission go/no-go remains NO-GO until C8 is either achieved or the steering claim is rewritten to hold only for the dominant six-arm layout.