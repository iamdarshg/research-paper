# Claims–Evidence Matrix

Every claim in `manuscript/main.tex` with the raw artefact it rests on, the command that
regenerates it, where it is displayed, and its honest status. Claims we deliberately do **not**
make are listed separately at the end, because a paper of this shape is defined as much by
what it declines to assert.

Status vocabulary: **verified** (measured, reproducible from the committed script, and
independently re-checked), **verified-negative** (a null or negative result, measured and
reported as primary content), **disclosed** (a known limitation, stated in the paper),
**withdrawn** (we asserted it, then found it wrong; recorded so the correction is auditable),
**conjecture** (explicitly not established).

Seed scope: `18 clusters` means the 18 (width, training-seed) configurations, which is the
resampling unit for every interval. `s0` means training seed 0 only.

---

## C1 — Reconstruction already destroys topological integrity

**Statement.** A VAE trained to reconstruct its own held-out inputs emits single-component
geometry in only 34–90% of cases, depending on latent width; per-voxel accuracy remains
0.977–0.990 throughout.

**Evidence.** `data/connectivity_all3.json` (three-seed means), `data/topology/*`.
Mean over 18 clusters 0.655; per-width means 0.750 / 0.570 / 0.516 / 0.560 / 0.854 / 0.678
at k = 2,4,8,16,32,64. 57.3% of the variance is *within* width (between training seeds), with
seed spreads up to 0.562 at k = 4 (0.337 / 0.899 / 0.474).

**Regenerate.** `python gd/connectivity.py --res 32 --nsamp 128 --seeds 0 1 2` then
`gd/topo_figures.py`.
**Displayed.** Table 1, Fig. 1 (census), §6.1.
**Seed scope.** 18 clusters. **Status: verified.**

Note on the trend: reconstruction connectivity is **not** monotone in width
(ρ = +0.14, p = 0.79; Pearson on log₂k +0.22). We report this rather than the tidier
"rises with width" we first wrote.

---

## C2 — The failure survives a Gaussian oracle matched to the aggregate posterior

**Statement.** A sampler drawing from the exactly correct first two latent moments emits
single-component geometry at 0.570 ± 0.077, with no configuration averaging above 0.747 and
no configuration within 0.25 of the corpus's 1.000.

**Evidence.** `data/oracle_ci.json` — 24 draws per configuration × 18 configurations = 432
draws, in two separately attributable components: `A_posterior` (rebuild the aggregate
posterior from a fresh draw each time, which is the "what another analyst gets" variance) and
`B_sampling` (fixed posterior, independent oracle sample sets). Pooled A: mean 0.5704,
sd 0.0772, min 0.3984, max 0.8047, p05 0.4574, p95 0.7188. Pooled B: 0.5683 ± 0.0794.
Largest single draw anywhere: 0.805. Per-configuration sd 0.028–0.055, which is the binomial
noise for 128 Bernoulli trials at p ≈ 0.57 (√(p(1−p)/n) = 0.044) — so the oracle's apparent
instability is almost entirely the measurement.

**Regenerate.** `python gd/oracle_ci.py --res 32 --nsamp 128 --draws 24 --widths 2 4 8 16 32 64 --seeds 0 1 2`
**Displayed.** Abstract, §6.2, Table 1.
**Seed scope.** 18 clusters. **Status: verified.**

**Correction recorded.** Our first version reported the oracle as "never exceeds 0.68" and
called it a strict upper bound. That number was the maximum over *one unseeded draw per
configuration*, i.e. the floor of the oracle's own sampling distribution — at k=4/seed=1 the
recorded 0.680 sits in the bottom decile of that cell's distribution, which averages 0.747 and
reaches 0.805. `aggregate_posterior` now takes `seed=POSTERIOR_SEED` at all four call sites.
All "never exceeds" / "strict upper bound" language has been removed from the title, abstract,
contributions and results. **Status: withdrawn and corrected.**

---

## C3 — The defect is not prior-induced: matched-sampler ordering

**Statement.** The learned samplers are strictly worse than the oracle at every width and
degrade further with width (ρ = −0.96 raw, −0.97 white), so the defect is not what the score
model fails to learn.

**Evidence.** `data/connectivity_all3.json`; per-width means raw 0.547/0.602/0.430/0.391/0.255/0.180,
white 0.589/0.609/0.495/0.393/0.357/0.263, oracle 0.617/0.591/0.570/0.521/0.505/0.547.
**Regenerate.** as C1. **Displayed.** §6.2, Table 1. **Seed scope.** 18 clusters.
**Status: verified.**

---

## C4 — The defect survives a matched-occupancy control

**Statement.** Re-selecting each arm's threshold so its occupancy equals the corpus's does not
close the gap.

**Evidence.** `data/robustness.json`, `data/topo_stats.json` (`matched_occupancy`).
**Regenerate.** `python gd/robust.py`. **Displayed.** Table 2, §6.3.
**Seed scope.** s0. **Status: verified**, with the optimism disclosed — thresholds were
selected on the same samples they are evaluated on (Limitations item on threshold selection).
The reviewer's split-half reliability bound (0.094 max p95 absolute deviation) is smaller than
the oracle-vs-corpus gap (0.464 [0.430, 0.497]), so selection cannot explain the gap.

---

## C5 — Confusion-matrix metrics cannot detect topology (proved)

**Statement.** Any scalar metric that factors through (TP, FP, FN, TN) is invariant to the
spatial arrangement of its errors, and component count is a function of arrangement, so no
member of that family separates predictions with equal counts and different component counts.

**Evidence.** `manuscript/main.tex` Proposition 1 with full proof; `MATH_NOTES.md` §7.
**Displayed.** §4, page 6 of the PDF. **Status: derived** (a proof, not a measurement).

This is the strongest thing in the paper because it is not an empirical claim: it says the
standard battery is the wrong *shape* of functional, which is why no reweighting or threshold
tuning escapes it. It does **not** say every possible metric is blind — only the family the
field reports.

---

## C6 — A one-voxel slit is a total topological failure at 0.04% accuracy cost

**Statement.** A single-voxel slit through a clean held-out shape takes the single-component
fraction from 1.000 to 0.000 while accuracy stays at 0.99958 and IoU at 0.9869; the loss
registered by topology exceeds that registered by accuracy by a factor of ~2.4×10³.

**Evidence.** `data/blindness.json`, `data/topo_stats.json` (`blindness`).
**Regenerate.** `python gd/blindness.py && python gd/blindness_control.py`.
**Displayed.** Table 3, Table 4, Fig. 2, §6.4.
**Seed scope.** s0, n = 96 held-out shapes. **Status: verified**, with the worst-case caveat
below.

**Disclosed limitation.** The slit is placed at the object's narrowest cross-section by a
heuristic, so it is a worst case, not a typical corruption. The matched random-slab control
was run (`data/blindness_control_full.json`, all 831 held-out shapes, volume-matched): a
*non-adversarial* deletion of 1.24% of the object takes single-component fraction from 1.000
to 0.953 at an accuracy cost of 3.7e-4 — a ratio of 1.6e2 against the slit's 2.5e3 at
matched volume. The effect therefore does not depend on the adversarial placement; that
placement buys a factor of ~16 in the ratio, not the effect. The two arms converge as
removed volume grows (factor 1.31 at 19% removed, 1.06 at 47%), which is what a
volume-weighted metric predicts. What remains unmeasured is how often natural generator
failures land in the regime where deletion is small enough to be invisible..

---

## C7 — Descriptor batteries are blind by construction

**Statement.** The descriptor suite used by quality-diversity methods reduces each shape to
its largest 26-connected component *before* computing any structural descriptor, so a
fragmented shape and its repair receive **identical** descriptor vectors and a MAP-Elites
archive collides them with probability 1.0.

**Evidence.** `data/topo_stats.json` (`descriptor_invariance_audit`,
`qd_cell_collision_rate` = 1.0, `instrument_verdict` = `BLIND_BY_CONSTRUCTION`,
`peek_before_measuring_verified` = true); `gd/descriptors.py` lines 124–128;
`data/descriptor_ablation.json` (`gd/desc_ablation.py`).
Verified over every sample of all six white arms: the number of structural descriptors
differing between describe(x) and describe(Π(x)) is exactly 0. Control showing the instrument
is not inert: when a detached component is the largest part, descriptors do move
(arm count 12→8, rotor radius 2.12→6.40).
**Ablation (the load-bearing evidence).** `describe` is recompiled from its own source with the
largest-component block deleted and every other line byte-identical, so a difference in output
isolates the reduction. Over 24 arms / 3,005 samples: shipped code gives 11/11 post-reduction
descriptors identical in 100% of samples; with the reduction removed, 10/11 move (rotor radius
1.04 mean / 15.95 max voxels, arm width 6.14 / 134.2, arm count 0.58 / 11, solidity 0.068 / 1.90,
symmetry 0.023 / 0.75). Synthetic fragmentation at 32³ and 48³: 11/11 move at both.
**Regenerate.** `python gd/topo_stats.py && python gd/desc_ablation.py`.
**Displayed.** §6.5. **Seed scope.** Seed-free by construction (pure function of arrays and
source); two resolutions; 24 arms.
**Status: verified.**

**Correction recorded.** We first measured this invariance and concluded that projection
*preserves* design structure. That inference was wrong — the invariance is manufactured by the
reduction order, and it is evidence of blindness, not harmlessness. The paragraph now leads
with the retraction. **Status: withdrawn interpretation, retained measurement.**

---

## C8 — Projection repairs connectivity at an arm-dependent cost

**Statement.** Largest-component projection raises single-component fraction to 0.958–1.000
in every arm, but retention ranges from a median of 99.9–100% for the oracle to 71% for the raw
sampler at k = 64.

**Evidence.** `data/repair_all.json` (`gd/repair_all.py`, computed from the recorded
populations rather than a fresh decode). Per arm: constant 0.333→1.000, vol 0.993/0.977,
IoU 0.993/0.977; Gaussian 0.538→0.958, vol 1.000/0.200, IoU 0.957/0.200, lose>20% 0.10;
raw 0.376→0.979, vol 0.949/0.194, IoU 0.864/0.194, lose>20% **0.61**; white 0.423→0.975,
vol 0.998/0.236, IoU 0.922/0.236, lose>20% 0.23. Per-width raw vol medians
1.000/1.000/0.996/0.994/0.992/**0.710**.
**Regenerate.** `python gd/repair_all.py && python gd/fig_repair_all.py`.
**Displayed.** Table 5, Fig. 3, §6.5. **Seed scope.** s0 (a deterministic function of the
recorded populations, so the repair arithmetic itself has no seed).
**Status: verified.**

**Correction recorded.** We first measured this on the oracle only and described the result as
characterising "generated" samples, quoting 97.6–99.3% retention. That understated the cost for
the arms that matter. **Status: withdrawn scope, corrected.**

Also correct here: after projection, single-component fraction equals 1 − empty_frac to four
decimals in every arm, so the operation repairs *every non-empty sample perfectly* and cannot
create mass. Empty fractions reach 8.6% in the worst arm and are now reported.

---

## C9 — The proposed axis does not on its own reject a constant emitter

**Statement.** The constant arm scores 1.000 single-component at k = 2 — exactly the corpus
value — and 0.667 at k = 4, 32, 64, beating the oracle at four of six widths while emitting one
repeated volume with distinct-array fraction 0.008 (1/128 distinct at every width).

**Evidence.** `data/connectivity_all3.json` (`gen.mean`), `data/repair_all.json`.
**Regenerate.** as C1, C8. **Displayed.** §6.5, Table 5, Limitations.
**Status: verified-negative** — a negative result about our own proposed remedy.

This is the same trap we criticise elsewhere in the paper (a marginal statistic ranking a
degenerate emitter above a real generator), and we walked into it. Connectivity must be
reported jointly with a diversity or uniqueness statistic. **We then supplied that statistic
— see C16 — so this claim stands as the diagnosis, not as the final state of the proposal.**

---

## C16 — The joint topology/novelty scalar rejects the emitter the marginal cannot

**Statement.** `topo_yield = #distinct single-26-connected samples / n_samples` drops the
constant arm from 1.000 at k = 2 on frac_single to 0.008, while the Gaussian oracle holds 0.586
and the whitened sampler 0.438 at the same width. Mean over widths: constant 0.003, Gaussian
0.535, raw 0.376, whitened 0.423, held-out corpus 1.000. Counting invariants (yield never
exceeds either marginal) hold in all 24 recorded arms.

**Evidence.** `data/topo_yield.json` — `joint` (per arm, direct count), `summary` (per-arm
across widths), `invariants` (24/24), `record_vs_archive` (mean |Δ frac_single| 0.054, max
0.242 — the posterior-draw disagreement documented below).
**Regenerate.** `python gd/topo_yield.py`.
**Displayed.** §6.5, Equation 4, abstract, Limitations.
**Seed scope.** Seed 0 recorded populations (`data/populations_s0.npz`, 128 samples/arm),
24 arms. The scalar itself is a pure counting function, so it carries no training-seed
variance beyond the populations it is applied to.
**Status: verified.**

**Provenance note.** `record_vs_archive` does NOT show agreement, and that is correct rather
than a bug: `data/populations_s0.npz` was written before `aggregate_posterior` took a seed, so
it is a different draw of q(z|x) from the census. `gd/stage_a_pop.py` now delegates to
`connectivity.rebuild` and therefore inherits `POSTERIOR_SEED`; a regeneration will reproduce
the census. The disagreement is reported as a quantity (0.054 mean) rather than asserted away.

**What it is gameable by.** Repetition is closed by construction. Memorisation is not: 128
distinct corpus shapes would score 1.000. That is a different defect, measured by nearest-
neighbour IoU in the same battery, and neither statistic is sufficient alone.

**Tests.** `tests/test_topo_yield.py`, 6 tests, both mutations caught (counting every single
sample instead of distinct ones; treating an empty volume as connected).

---

## C17 — The pair of statistics rejects constructed attackers, and neither alone does

**Statement.** Four emitters were built explicitly: a repeater (1 distinct body x 128), a
held-out memoriser (128 distinct held-out shapes), a train memoriser (128 distinct train
shapes), and a novel-but-fragmented scatter matched to corpus occupancy. The pair
(topology, novelty) rejects all four; yield alone rejects one, novelty alone rejects three.
Neither rejects an honest arm: six real Gaussian arms span yield 0.477-0.586 with maximum
nn-val IoU 0.430, so zero are rejected.

**Evidence.** `data/topo_gate.json` — per-emitter `topo_yield`, `frac_single`,
`nn_train_iou_mean`, `nn_val_iou_mean`, `rejected_by_topo_yield`, `rejected_by_novelty`,
`rejected_by_pair`; `summary` carries the counts and the honest band.
**Regenerate.** `python gd/topo_gate.py` (needs `data/cache32.npy`).
**Displayed.** §6.5.
**Seed scope.** Deterministic given the corpus and split; one RNG seed for the attacker
constructions, which are constructions and not measurements of a generator.
**Status: verified.**

**The free parameter, and why it is where it is.** The yield cut is the only tunable. It is
placed at 0.1 by mechanism — a repeater scores exactly 1/n — rather than by quantile of the
honest arms. We first placed it at 0.5, which rejected two of six real arms; that is a
threshold fitted to noise and the paper reports the honest band instead of thresholding it.
The 61x separation between the repeater (0.008) and the honest floor (0.477) is what makes the
cut defensible; a cut inside 0.477-0.586 would not be.

**Tests.** `tests/test_topo_gate.py`, 7 tests. Both mutations caught: IoU dividing by the sum
instead of the union, and the cut moved back to 0.5. The second mutation initially SURVIVED,
because the tests read the built JSON rather than the module — the test now pins
`topo_gate.YIELD_REPEATER` against the artefact and against a hard upper bound, so a source
change without a rebuild fails loudly instead of silently.

---

## C18 — The descriptor blindness is fixable, and the fix is measurable

**Statement.** A topology-aware descriptor suite that measures components before any reduction
(class count, largest-component share, count and mass of pieces below a 2% floor, entropy of the
component-size distribution, bounding-box fill per substantial label) responds to projection on
100% of the 1,722 samples where projection removed something, against 0% for the shipped suite
on all 3,072 samples. Only one of its entries is a severity measure: the entropy shift
correlates 0.96 with the deleted mass fraction, while component count correlates 0.27 and
bounding-box fill 0.35.

**Evidence.** `data/desc_topo.json` — `per_arm` carries, for each of 24 arms, the shipped
identity fraction, the counts of identity and removal samples, the response rates on each
partition, and the three correlations; `pooled` carries the aggregate.
**Regenerate.** `python gd/desc_topo.py` (needs `data/populations_s0.npz`).
**Displayed.** §6.5, final paragraph.
**Seed scope.** Seed-free; a pure function of the recorded arrays and the source.
**Status: verified.**

**What this claim deliberately does not say.** That the suite is a better archive objective.
It is more expensive than the shipped one (full-resolution labelling rather than planform), and
it is blind to whether the largest surviving body is a plausible aircraft — the same limit the
shipped suite has, and not one any descriptor in either suite can lift.

**A vacuous claim caught by mutation testing, and corrected in place.** The first version of
this paragraph reported "moves in 0% of identity cases and 100% of removal cases: exactly the
partition it is supposed to respect", and offered both numbers as evidence of discrimination.
The 0% figure is arithmetic, not measurement: when projection is the identity the input and the
output are the same array, so every deterministic function agrees with itself. The mutation test
that pinned it (add a constant offset) SURVIVED, which is how we found out. The paragraph now
states that the identity figure is zero by construction and its only role is to certify the
partition is real; the response rate and the correlations carry the argument. Recorded here
because it is the fourth error of our own that only adversarial checking found, and the same
class as the other three: a number that looks like evidence and is definitional.

**Tests.** `tests/test_desc_topo.py`, 10 tests. Three mutations, all killed:
`describe_topo` reduced to the largest component before measuring; the suite replaced by a
constant vector; `n_comp3d` put back into the post-reduction list (a real defect in the first
version of the comparison, which made the shipped suite look non-blind).

---

## C10 — The historical collapse narrative does not reproduce

**Statement.** At 32³ on this corpus, distinct-array fractions are 0.875–1.000 and the
constant emitter is rejected by the distributional battery, so "severe free-running collapse"
is not the phenomenon here.

**Evidence.** `data/analysis_results.json` (`_no_collapse`), `data/dist_fidelity.json`.
**Regenerate.** `python analyze.py`. **Displayed.** §6.6.
**Seed scope.** s0. **Status: verified-negative.**

The historical claim belongs to an earlier project configuration and is not reproducible in
this one; we say so rather than inherit it.

---

## C11 — Capacity and budget dissociate from connectivity

**Statement.** At fixed k = 16, more training lifts reconstruction connectivity and IoU
without moving the oracle toward the corpus.

**Evidence.** `data/capacity.json` + `data/capacity_s1.json` + `data/capacity_s2.json`,
pooled into `data/capacity_all3.json`; `tables/tab_capacity.tex` is generated from the pooled
file. Over 12 cells × 3 seeds: recon connectivity 0.521–0.833 (mean 0.706), oracle 0.368–0.611
(mean 0.515), corpus 1.000.
**Regenerate.** `python gd/capacity.py --seed 0`, then `gd/capacity_seeds12.py`,
then pool (the aggregation is reproduced in this file's prose) and
`python gd/tab_capacity.py`.
**Displayed.** Table 6, §6.7. **Seed scope.** Three independent training seeds per cell
(36 runs total), 32³ only.
**Status: verified.** The dissociation is reproducible across seeds while the cell ordering is
not: per-seed grand means are 0.710/0.523, 0.695/0.523, 0.714/0.499 (recon/oracle), and the seed
spread is 0.180 mean / 0.302 max for recon against 0.080 / 0.146 for the oracle. The largest
oracle value anywhere in the grid (0.611) stays below the worst census width (0.728).
Reconstruction connectivity is non-monotone across the grid (0.521 at width 20/75 epochs
against 0.781 at width 12/75), which we do not have an explanation for beyond run-to-run
variance.

---

## C12 — The corpus is 99.74% single-component at source resolution

**Statement.** All 2,313 volumes censused at 96³: 2,307 single-component, 6 with two
components, none worse. At 32³ all 2,313 are single-component. The rasteriser applies no
dilation, closing or hole-filling.

**Evidence.** `data/corpus96_census.json` (exhaustive census, not a sample).
**Regenerate.** `python gd/corpus96_census.py`. **Displayed.** §5.
**Status: verified.**

**Disclosed, because it bounds what the corpus can show.** The corpus is rejection-filtered:
`CLI/build_aircraftverse_corpus.py:495` admits a mesh only when its validity check passes, and
`CLI/aircraft_validity.py:707` requires the largest connected component to be ≥ 70% of the
solid. Corpus connectivity is therefore partly a property of an acceptance gate, which is
exactly why the matched-sampler comparison — not the raw corpus fraction — carries the
argument. Manifest coverage is also incomplete: 2,000 manifest rows against 2,313 arrays, so
313 volumes (13.5%; 10.6% of train, 18.8% of held-out) have no recorded design specification,
performance label, source id or voxel hash. No measurement here depends on that metadata.

---

## C13 — The dissociation replicates, and sharpens, at 48³

**Statement.** Retraining the whole ladder at 48³ (six widths, two seeds, 128 samples per arm
per cell, fresh leakage-free split with 852 families) leaves the held-out corpus at exactly
1.000 single-component while lowering every generator: the Gaussian oracle to 0.345 ± 0.069
pooled (largest configuration mean 0.510, largest single draw 0.562), the raw sampler to 0.211
and the white sampler to 0.240, against 32³ values of 0.570 ± 0.077 / 0.747 / 0.805, 0.401 and
0.451.

**Evidence.** `data/stage_a_48.jsonl`, `data/recon48_census.json`, `data/census48.json`
(census + recon connectivity merged), `data/oracle_ci_48.json` (144 pooled draws over 12 cells).

**Regenerate.** `python gd/stage_a.py --res 48 --widths 2 4 8 16 32 64 --seeds 0 1 --epochs 25
--base 12 --nsamp 128 --diff_iters 3000 --trunc_on 0 --out stage_a_48.jsonl`, then
`python gd/oracle_ci.py --res 48 --draws 12 --seeds 0 1 --out oracle_ci_48.json`, then
`python gd/sec_res48.py`.

**Displayed.** Table 7, Fig. 4, §6.8 (`sec:res48`).
**Seed scope.** 12 clusters at 48³.
**Status: verified.**

**The direction of change is the argument.** Refining the grid leaves the corpus value exactly
where it was and moves every generator *down*. A defect that grew with resolution would be
consistent with a discretisation artefact — too few voxels to express a connected body — and we
would have to withdraw the representational claim. The opposite happens, so the claim survives
the strongest generality test available at this budget. Block-max pooling can only merge
components and never split them, so 1.000 at 48³ is a *stronger* statement than the same number
at 32³.

**Withdrawn within this claim.** We first wrote that reconstruction beats the oracle "at every
width" at 32³. That is false: the difference is −0.021 at k=4 and −0.054 at k=8, and it inverts
again at 48³ at k=2. The ordering is not universal at either grid, and the manuscript now says
so and records the correction rather than dropping the sentence. See `data/fig_res48` output,
which annotates the sub-zero widths explicitly so a reader can check us.

---

# Claims deliberately NOT made

| Not claimed | Why |
|---|---|
| Any aerodynamic property of any geometry | No CFD was run. Not one solver call is in this paper. |
| That reconstruction is as bad as generation | Reconstruction averages 0.655, the oracle 0.570; the *ordering* is what we claim, not an equivalence. |
| That these models suffer severe free-running collapse | C10: it does not reproduce (distinct fractions 0.875–1.000). |
| That a constrained generator is superior | We show a one-line projection reaches connectivity; superiority would need better *conditional* structure, untested. |
| That Γ or any latent statistic predicts collapse | Tested as a falsifier; F1–F4 were not adjudicable at this sample size. |
| Novelty for whitening, truncation, or the gain criterion | All published (`arXiv:2505.09458`, `arXiv:2611.13955`). |
| That the fragmentation is unrecoverable | It is cheaply repairable — that is C8, and it constrains our own thesis. |
| That the defect is purely architectural | One architecture family, three seeds. It is representational *here*. |
| Generality to fixed-wing geometry | Corpus is multirotor UAVs; thin fixed wings would plausibly fail worse, which is a prediction. |
| That connectivity alone is a validity gate | C9: a constant emitter passes it. |
| That `topo_yield` is validated as an archive objective | C16 shows it is well-defined and separates the arm C9 fails on; it has not been run inside a search. |
| That `topo_yield` resists memorisation | 128 distinct corpus shapes score 1.000; pair it with nearest-neighbour IoU. |
| That local topology matters for engineering validity | Prior art: `behandish2019topological` (2019) says exactly this. We cite and concede it. |
| That deleted components are rotors | Disc-like bbox fill (0.67–0.71 vs 0.785 for an inscribed disc) is suggestive only. `[conjecture]` |

---

# Limitations register

- **L1** Slit corruption is a worst case, placed by a heuristic at the narrowest cross-section.
  **Measured, not merely disclosed:** the volume-matched random-slab control runs over all 831
  held-out shapes x 4 repetitions and the slit/random ratio is 2.6e3 vs 1.3e2 at 32³ and
  9.8e3 vs 4.4e2 at 48³, so the adversarial advantage is a factor of ~20 in the ratio, not the
  effect. What remains open is how often a *natural* generator failure removes little enough
  volume to be invisible.
- **L2** Descriptor blindness is established by source-level ablation (C7), which is seed-free,
  and the replacement suite is measured at 32³ over 24 arms (C18). It is demonstrated on one
  descriptor suite shape (reduce-then-describe); a suite that measured before reducing would not
  have the defect and this paper does not claim all suites do.
- **L3** Matched-occupancy thresholds selected on the same samples they are evaluated on.
  **Measured:** split-half re-selection gives optimism +0.004 mean / +0.029 max for
  reconstruction and -0.000 / +0.005 for the oracle (`data/thr_heldout.json`), i.e. within noise
  and in the opposite direction to the disclosure we first wrote.
- **L4** Three seeds, one architecture family. 18 clusters at 32³, 12 at 48³, not 1,800.
- **L5** Capacity grid is **three** seeds per cell, 36 runs (`data/capacity_all3.json`); the
  qualitative dissociation reproduces, the precise ordering of cells does not (recon seed spread
  0.180 mean / 0.302 max; oracle 0.080 / 0.146).
- **L6** Two resolutions (32³ and 48³, the latter block-max pooled from 96³), one corpus family
  (multirotor UAVs). Training at 96³ is untested: a compute limit, not a logical one.
- **L7** Corpus licence inconsistent between upstream artefacts; ships STEP/STL not voxels, so
  our corpus is matched in provenance, not representation. 13.5% of arrays unmanifested; the
  corpus is rejection-filtered upstream at a 70% largest-component criterion, which is stated in
  the paper.
- **L8** No physics of any kind. No CFD was run; no aerodynamic claim is made anywhere.
- **L9** Novelty exposure: the thesis-as-observation is 2019 prior art (`behandish2019topological`
  and five others, all cited and conceded); the instrument findings are what we defend.
- **L10** Our own proposed remedy is gameable. **Closed for the attacks we could construct**
  (C16, C17): the joint scalar drops a repeater from 1.000 to 0.008 and the pair rejects all four
  constructed attackers while rejecting none of six real arms. Not closed: the scalar has not
  been validated inside an archive search, and a memoriser defeats the connectivity half alone,
  which is why the pair is the recommendation.
