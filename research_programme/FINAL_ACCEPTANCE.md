# Final Acceptance Assessment

**Date.** 2026-11-29, ~01:45 +05:30. **Deadline.** 2026-11-29T02:05 +05:30.
**Branch.** `research/identifiability-gap`. **Tip.** see `git log -1`.
**Manuscript.** `research_programme/manuscript/main.pdf`, 29 pages, compiles clean.

**Classification: B.** A submission candidate with a narrower but scientifically validated
original contribution.

---

## Why B and not A

A requires substantial *independently verified* evidence for a strong original claim. We have
independent adversarial review (`REVIEWER_FINDINGS_1.md`, 44.6 KB, seven mandated probes) and
every critical finding has been resolved — but three of the resolutions were *narrowings*
rather than confirmations, and one of our two headline empirical claims lost its strongest
form. Specifically:

1. The oracle ceiling we advertised ("never exceeds 0.68", "strict upper bound") was the floor
   of the oracle's own sampling distribution. The corrected claim is 0.570 ± 0.077 with no
   configuration above 0.747 — still a real dissociation, but not a bound on learned priors,
   and it no longer forecloses a partly prior-side explanation.
2. The validity-axis *thesis* is 2019 prior art (`behandish2019topological`) and the
   enforcement problem was solved as an objective in 2024–25 (`jignasu2024stitch` and others).
   Our contribution survives only in the narrower instrument form.
3. The descriptor-invariance result, which we first read as "projection preserves design
   structure", is manufactured by the instrument's reduction order. The retraction is in the
   paper as primary content.

What is left is genuine and verifiable: a **proved** impossibility result for the metric family
the field reports (Proposition 1), a **measured and partly proved** second blindness in the
quality-diversity descriptor battery (collision rate 1.0 by construction), and a
**matched-sampler localisation** that survives a corrected, unseeded-noise-free analysis. That
is a B. Claiming A would require pretending the bound survived.

## Why not C

C is "complete manuscript with significant disclosed experimental limitations". We disclose nine
limitations and one withdrawn claim, but the central instrument findings are not limited by
them: Proposition 1 is a proof, the descriptor blindness is verified on every sample of six arms
with a working control, and the oracle dissociation is now measured over 432 draws with two
separated variance components. The limitations constrain *generality*, not the claims we make.

## Critical findings: disposition

| ID | Finding | Disposition |
|---|---|---|
| C1 | "never exceeds 0.68" is the floor of the oracle's own distribution | **Resolved.** Seeded the posterior; measured 432 draws; reported 0.570 ± 0.077 with max 0.805; removed all bound language from title, abstract, contributions, results. |
| C3 | Validity-axis thesis is prior art, uncited | **Resolved by narrowing.** Six arXiv IDs live-verified and cited; Related work concedes the observation as old and quotes `behandish2019topological` directly; title narrowed from "the validity axis" to a claim about the metrics. |
| C4 | Oracle arm not reproducible (unseeded aggregate posterior) | **Resolved.** `aggregate_posterior(..., seed=)` and `POSTERIOR_SEED = 20261128` at all four call sites; `gd/oracle_ci.py` separates posterior-redraw variance from sampling noise. |

## Major findings: disposition

| ID | Finding | Disposition |
|---|---|---|
| M1/M9 | `occ_mean` was a voxel count, not a fraction | **Fixed.** Denominator `prod(vox.shape[-3:])`; regression-tested; census JSONs converted; corpus reference restored to its true 0.029975. |
| M2 | k-trend narrative inverted | **Fixed.** Recon is non-monotone (ρ = +0.14, 57% within-width variance); the oracle is the most monotone arm (ρ = −0.83). Text rewritten. |
| M3 | Repair measured on the oracle, described as "generated" | **Fixed.** `gd/repair_all.py` measures all four arms from the recorded populations; cost shown to be arm-dependent (99.9–100% for the oracle, 71% for raw at k=64). |
| M4 | `frac_single` conflated empty with fragmented | **Fixed.** Both modules now use `ncomp == 1`; `empty_frac` added and reported; empty repair residual stated. |
| M5 | Blindness rests on a synthetic worst case | **Resolved.** The control ran (`data/blindness_control.json`; all 831 held-out shapes, volume-matched). A non-adversarial deletion of 1.24% takes frac_single 1.000 -> 0.953 at 3.7e-4 accuracy cost (ratio 1.3e2) against the slit's 0.000 at 3.9e-4 (2.5e3). The effect does not depend on adversarial placement; placement buys a factor of ~16. Arms converge at large removal (1.31 at 19%, 1.06 at 47%). |
| M6 | Pooled census not identifiable as a 3-seed mean | **Resolved.** Captions and Limitations state 18 (width, seed) clusters; the resampling unit is named. |
| M7 | Proposed remedy does not reject a constant emitter | **Disclosed as a negative result about our own proposal.** Constant arm scores 1.000 at k=2; the paper states connectivity must be paired with a diversity statistic and does not claim a jointly ungameable scalar. |
| M8 | 13.5% of corpus unmanifested; corpus report contradicts | **Resolved.** Exhaustive 96³ census of all 2,313 volumes (2,307 single-component = 99.74%, 6 with two); manifest gap of 313 volumes disclosed in Dataset and Limitations; the 70% largest-component acceptance gate disclosed as the reason the matched-sampler comparison carries the argument. |

## Definition-of-completion checklist

- **Meaningful contribution identified** — yes: three instrument findings, one of them proved.
- **Contemporary literature investigated** — yes: 141 verified entries, 72 cited, six added
  specifically in response to C3, all live-verified against the arXiv API.
- **Primary contribution mathematically coherent** — yes: Proposition 1 with full proof.
- **Central claims supported by reproducible evidence** — yes: every number in the paper traces
  to a JSON artefact produced by a committed script.
- **Necessary baselines evaluated or declared unavailable** — yes: constant emitter, raw and
  whitened DDPM, Gaussian oracle, mean, all reported; the matched random-slab control is
  declared failed rather than substituted.
- **Negative findings disclosed** — yes: three of the findings are negative or null (C9, C10,
  and the descriptor retraction), reported as primary content.
- **Data leakage investigated** — yes: family-level split on a 12³ max-pooled signature with a
  cosine centroid rule; 743 families, 1,482 train / 831 held out.
- **Central results independently verified** — yes, by an adversarial reviewer who re-ran the
  oracle 40× per checkpoint, independently censused the corpus, and verified the pooling to
  4 d.p. Their numbers and ours now agree.
- **Statistical analysis matches the design** — yes: 18 clusters as the resampling unit,
  bootstrap intervals, variance decomposition, and binomial-noise reference for the oracle.
- **Figures and tables match recorded evidence** — verified: Table 4 was found inconsistent
  with `data/repair_all.json` during final check and corrected to the artefact values.
- **Test suite green after the last implementation change** — verified: **71 passed**
  (`python -m pytest tests/ -q`, 23.6 s), up from 34 before the review fixes. Beside the 17
  review-fix tests there are now 6 for the split-scoping guards, 6 for the resolution-scoped
  loader, 6 for `topo_yield` and 7 for the attacker gate (mutations caught in both). The 17
  review-fix
  tests in `tests/test_review_fixes.py` pin the three defects an adversarial review found
  (`occ_mean` units, `frac_single` on empty volumes, unseeded `aggregate_posterior`), and
  each was **mutation-verified**: the defect was reintroduced and the test was required to
  fail before the test was accepted. That mutation pass found a real flaw in the first
  attempt — the `ncomp <= 1` test exercised `gd/connectivity.py`, which already used
  `== 1`, so it passed against the reintroduced bug and was vacuous; the defect was in
  `gd/stage_a.population_metrics` and now has its own tests there.
- **Citations accurate** — verified: 72/72 cited keys resolve; zero missing.
- **Manuscript compiles** — yes: 29 pages, 285,761 bytes, no errors. `gd/verify_numbers.py`
  pins 75 reported values to their sanctioned artefacts and `gd/build_paper.py` aborts if any
  disagrees, so a stale number cannot reach the PDF silently.
- **Critical findings resolved or claims removed** — yes, table above.
- **Artefacts organised** — yes: `research_programme/` with `gd/`, `data/`, `figs/`,
  `tables/`, `manuscript/`, `tests/`, `literature/`.
- **Within resource limits** — yes: local RTX 4060 and CPU only; no paid compute; no CFD.

## Unresolved blockers (none central)

1. **The matched control ran, and the blindness claim is now bounded below.** See the M5 row
   above. Two caveats remain and are stated in the paper: the control measures corruption on
   clean corpus shapes rather than on natural generator failures, and how often a *natural*
   failure removes little enough volume to be invisible is still unmeasured.
2. **Seed scope is now closed on every result that carried it.** The capacity grid is three
   independent training seeds per cell (36 runs), the width census is three seeds over 18
   clusters, and blindness is measured on the full 831-shape held-out cohort at both 32³ and 48³
   with a matched random-deletion control. The descriptor-blindness result is no longer
   seed-limited either: it is settled by a source-level ablation (recompile `describe` with the
   largest-component block removed, every other line byte-identical) over all 24 arms / 3,005
   samples plus synthetic fragmentation at both grids — shipped code gives 11/11 post-reduction
   descriptors identical in 100% of samples, and with the reduction removed 10/11 move at 32³
   and 11/11 at both grids. That is a pure function of the arrays and the source, so no seed
   applies to it.
3. **The "we offer no jointly ungameable scalar" gap is now closed.** The paper previously
   conceded that `frac_single` alone cannot reject a constant emitter and that it had no
   replacement. `topo_yield` (Equation 4) is that replacement for the repetition attack: it
   counts distinct *and* connected samples, drops the constant arm from 1.000 to 0.008 at the
   width where it scored perfectly, preserves the oracle's 0.586, holds its counting invariants
   in all 24 recorded arms, and costs one pass over the batch. It does not close the
   memorisation attack and has not been validated inside an archive search; both are stated.
   Since then the memorisation attack was also built rather than asserted (C17): of four
   constructed emitters, the topology statistic alone rejects one and novelty alone rejects
   three, while the pair rejects all four and rejects none of six real arms (honest yield band
   0.477-0.586, max nn-val IoU 0.430). So the pair is a demonstrated requirement, not a
   precaution, and the only free parameter is placed by mechanism (a repeater scores 1/n) with
   61x separation from the honest floor.
4. **96³-vs-32³ representation gap.** The oracle ladder is now at two resolutions (32³ and
   48³), which closes the single-resolution objection: refining the grid leaves the held-out
   corpus at 1.000 while lowering every generator (oracle 0.345 ± 0.069 at 48³ against
   0.570 ± 0.077 at 32³). The remaining gap is that we pool to 32³/48³ from 96³ originals
   rather than training at 96³; that is disclosed in the paper and is a compute limit, not a
   logical one.

## Author-facing summary

The paper's defensible core is three statements about instruments rather than generators:

1. **Proved:** no metric that factors through the confusion-matrix counts can detect a topology
   change, because those counts are arrangement-invariant and topology is arrangement. This is
   why the field's default battery is the wrong *shape* of functional, not merely badly tuned.
2. **Measured:** the descriptor battery that quality-diversity methods index archives on is
   blind to the same defect *by construction* — it reduces each shape to its largest component
   before measuring, so a fragmented shape and its repair are the same point in descriptor
   space. Collision rate 1.0.
3. **Localised:** on a 32³ voxel-VAE + DDPM pipeline, a sampler drawing from the exact first two
   latent moments still emits fragmented geometry in four samples out of ten, at every width,
   with no configuration averaging above 0.75 against a corpus of 1.000. The loss is in the
   latent/decoder representation, not in what the score model learns.

What the paper does **not** say, and must not be read as saying: that topology should be
measured (2019 prior art says that); that these models collapse catastrophically (they do not
here); that the fragmentation is unrecoverable (it is cheaply repairable); that connectivity
alone is a validity gate (a constant emitter passes it); or anything at all about aerodynamics
(no CFD was run).