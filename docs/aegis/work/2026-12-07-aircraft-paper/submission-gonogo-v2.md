# Submission go/no-go — generator line, 2026-12-09

Candid verdict. "Go" would require every gate below to pass; each gate names the artefact that decides it.

## Verdict: **NO-GO**

## Gate 1 — The central claim is reproducible under a preregistered test

| requirement | status | evidence |
|---|---|---|
| Steering responds to a target-derived condition | **PARTIAL, WEAKENED** | `fastrun-arm/steering-test.json`: **80.0 %** (16/20) at 4,840 epochs vs 25 % chance; measured with the label's own estimator, so it is label round-trip fidelity rather than verified steering |
| …while staying inside the density band | **MARGINAL, band-dependent** | 0.84 % against the decoded-real band 0.82-2.64 % (pass); forward retest on 20 unused seeds 0.95 % median (pass, 12/20 in band); but a separate n=40 run gives 0.71 %, below the band. Note the earlier 1.05-3.45 % cache band is invalid for decoded candidates |
| Generated shapes are single connected bodies | **PASS, confirmed** | development 32/40 = 80.0 %; **confirmation 23/30 = 76.7 %** (95 % CI 57.7-90.1 %) on fresh seeds with the temperature frozen first; real reference 77.5 %. Unit temperature gives 27.5 % |
| Those bodies are aircraft-like | **FAIL, and the aggregate hides two modes** | 0.352 vs self-test 0.395; nearest-neighbour check shows 4 of 8 are near-copies of a real design (IoU 0.94) and 4 are novel but dissimilar (IoU 0.26). Copying is the opposite of what a small-corpus generator should do. Copying rate rises with guidance (20 % at w=1.0 to 40 % at w=5.0), so this knob trades class-fidelity against copying | | Enforced self-test 0.395 (translation-searched), generated 0.241 - below the 80 % floor. Adding rotational freedom lowers the self-test to 0.354 and the generated score to 0.186, so alignment cannot close the gap. Earlier pairs withdrawn for centring and alignment defects. No fluid evaluation of any generated geometry |

Steering and connectivity are demonstrated on unused seeds; density passes on one 20-seed retest but fails on an independent n=40 run, so it is marginal rather than demonstrated. The remaining gap is specific: connected output is not yet reliably aircraft-like, and nothing generated has been evaluated by the CFD stage. The manuscript is written around this limitation, but a paper whose headline capability is not demonstrated cannot be submitted as a positive result.

## Gate 2 — Numerical claims are pinned and re-derived

Pass for the defect findings: the guidance effect (0.016 % -> 0.877 %), the autocast slowdown (387 ms vs 2.3 ms), the augmentation A/B (0.723 vs 0.399) and the corpus statistics are each backed by a script and a saved record in this branch. Fail for the steering and connectivity claims if presented as successes.

## Gate 3 — Compiled artefacts exist

| artefact | status |
|---|---|
| Working manuscript PDF, 11 pages, build-gated | **PASS** (`manuscript-working.pdf`, verified by `compile_and_verify.py`) |
| Supplement PDF, 6 pages, generator runs + preregistered criteria | **PASS** (`supplement-working.pdf`, same gate) |
| Reproducible manifest binding runs, checkpoints and scripts | **PASS** (`generator-manifest.json`, SHA-256 per file) |
| Build gate that fails on stale, truncated or missing content | **PASS** - self-tested against both failure classes before being trusted |

The manifest earned its place: on first build it reported one listed run as missing, which exposed that two directories had been swapped - the "no-augmentation" run was sitting under the name `fastrun-uncond-plateau` and produced the held-out validation record at epoch 2,437. The directory was renamed, the superseded early conditional checkpoint moved to `archive/`, and the manifest and supplement table rebuilt to match.

## Gate 4 — Independent review

**Ran, and it failed the work.** Three lanes were dispatched to `surplus/deepseek-v4.1-flash-1017` on the new generator packet (`review-packet-v2-generator/`). The generative-methods lane recomputed every number from the shipped JSON and found three criticals: the steering denominator dropped out-of-class draws (84.2 % -> 80.0 %), the corpus baseline mixed measurement spaces (matched control 77.5 %, not 100 %), and the steering test is circular with respect to its own label estimator. All three are corrected in the manuscript, supplement, claim table and this file, and the manuscript was recompiled and re-verified.

Two remedies are **not** closed: the circularity cannot be removed without an independent estimator (my attempt returned 0 for half the real shapes and was rejected), the connectivity comparison has been redone at n=40 (27.5 % against 77.5 %, disjoint intervals), which closes that finding.

## What would change the verdict

1. A config that passes steering and the occupancy band together with a retest that replicates at n=40, since the 20-seed forward test passed and the 40-seed run did not.
2. Connectivity raised toward the corpus's 100 %, or the claim narrowed to "layout-class steering without connected geometry" and the paper re-scoped as a **negative/methodological result** rather than a positive generator.
3. An **independent arm-count estimator** that agrees with the harmonic labels on real data before it is applied to generated ones.
4. A generator that returns to the neighbourhood of real designs. Measured ceiling: a real latent plus 5 % noise scores 0.462 best-IoU (equal to the corpus's own 0.461), while the diffusion sampler scores 0.350 - so the representation can express a typical novel airframe and the sampler does not find it. That is the specific, addressable defect.

## Honest summary in one paragraph

The work established, and can defend, four concrete pipeline defects that each cost an earlier attempt: disabled classifier-free guidance, a 168x slower autocast kernel path, an invalid dihedral augmentation, and an over-strong learning rate. It established a fast retraining loop (~2,300 epochs/hour) and a partial, preregistered steering effect. It did **not** produce connected aircraft-like airframes, so no generated geometry entered the fluid-evaluation stage and the paper's central generative claim remains unestablished. The correction path is a connectivity objective that can be evaluated at training time, which was priced out at ~370x a training step on this GPU but is affordable on larger hardware.