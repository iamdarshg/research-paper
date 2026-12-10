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

**Evidence.** `data/connectivity_all3.json` (three-seed means), `data/seed_width_decomp.json`
(two-way ANOVA on the balanced 6 x 3 grid), `data/topology/*`.
Mean over 18 clusters 0.655; per-width means 0.750 / 0.570 / 0.516 / 0.560 / 0.854 / 0.678
at k = 2,4,8,16,32,64; all eighteen cells span 0.337–0.904. The width main effect is
**42.7%** of the variance and the seed main effect only **2.2%**; **55.1% is width x seed
interaction**, i.e. the seed ordering inverts with width (seed 1 ranks first at k = 2 and
k = 64 and third at k = 4, 16, 32). Within-width spread reaches 0.562 at k = 4
(0.337 / 0.899 / 0.474) against an across-width range of 0.337.

**Status: verified**, with a **withdrawn** component recorded here rather than deleted: this
row previously said "57.3% of the variance is within width (**between training seeds**)".
That 57.3% is real but it is the *within-width share*, which is interaction plus the seed
main effect, not a seed effect. The grid never licensed a "between seeds, not widths"
contrast, so that clause is withdrawn; see `data/seed_width_decomp.json` field
`naive_var_ratio_seed_over_seed_plus_width` = 0.0607, documented there as "a contrast the
grid does not licence because the interaction dominates it".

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
single-component geometry at 0.570 ± 0.077 pooled (mean and pooled spread over all 432 draws;
the between-configuration spread over the eighteen configuration means is 0.067), with no
configuration mean above 0.747 and no configuration within 0.25 of the corpus's 1.000.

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

**Statement.** The learned samplers are worse than the oracle at **five of six widths** and
degrade further with width (exact Spearman over the six widths ρ = −0.943 for both raw and
white, two-sided inclusive permutation p = 12/720 = 0.017), so the defect is not what the
score model fails to learn.

**Evidence.** `data/connectivity_all3.json`; per-width means raw 0.547/0.602/0.430/0.391/0.255/0.180,
white 0.589/0.609/0.495/0.393/0.357/0.263, oracle 0.617/0.591/0.570/0.521/0.505/0.547
at k = 2,4,8,16,32,64.
**Regenerate.** as C1. **Displayed.** §6.2, Table 1. **Seed scope.** 18 clusters.
**Status: verified**, with a **withdrawn** clause recorded rather than deleted: this row
previously read "strictly worse than the oracle **at every width** (ρ = −0.96 raw, −0.97
white)". Both halves were wrong about their own evidence. The ordering is not strict: at
k = 4 raw reaches 0.6016 and white 0.6094 against the oracle's 0.5911, so **both learned
arms exceed the oracle at one width** (+0.0104 and +0.0182). And −0.96/−0.97 are **Pearson
on log2 k**, not Spearman: the exact Spearman over all 720 orderings of six widths is
−0.9429, and neither 0.96 nor 0.97 is even an attainable six-point Spearman value
(attainable |ρ| = 1 − s/35; the nearest is 0.9714). The manuscript already said "five of six
widths" and named the k = 4 exception, so the matrix contradicted the paper it indexes.

---

## C4 — The defect survives a matched-occupancy control

**Statement.** Re-selecting each arm's threshold so its occupancy equals the corpus's reduces
the gap by about a fifth and leaves the rest: the oracle still falls `0.361 [0.347, 0.375]`
short of the corpus, over five of six widths. The control therefore does not account for most
of the gap, but neither does it leave the gap untouched.

**Evidence.** `data/repair.json` (`Q1_matched_occ`, threshold chosen per arm by
`argmin |occ - 0.02997542288329197|` over the logit sweep) -> `data/topo_stats.json`
(`matched_occupancy`). Ten cells: recon 0.406250/0.617188/0.617188/0.820312/0.820312 and
gauss 0.648438/0.640625/0.664062/0.625000/0.617188 at k = 4, 8, 16, 32, 64.
**Regenerate.** `python gd/repair.py` then `python gd/topo_stats.py` (the matched table is
computed by `gd/topo_stats.py:197-222`, wired at `:855`; `gd/robust.py` does **not** produce
it). **Displayed.** Table 2, §6.3. **Seed scope.** s0.
**Status: verified**, with two corrections recorded rather than deleted.

*Correction 1 — the wrong interval was being compared.* This row quoted "the oracle-vs-corpus
gap (0.464 [0.430, 0.497])". That is the **unmatched** deficit
(`topo_stats.connectivity.arms.gauss.deficit_vs_corpus`, n = 6 clusters). The matched control's
deficit is `0.361 [0.347, 0.375]` (n = 5), and **the two intervals do not overlap**, so the
matching demonstrably moved the quantity. It closed 0.1026 = **22.1%** of the gap. The honest
sentence is therefore not "does not close the gap" but "does not account for most of it".

*Correction 2 — a lower bound was used as a cap.* The optimism argument rested on the
split-half reliability figure (0.094 max p95 absolute deviation), which the artefact itself
labels "a LOWER bound on selection optimism, since the threshold is additionally fitted"
(`held_out_control.what_is_reported_instead`; every row has `optimism_lower_bound: 0.0`). A
lower bound cannot cap optimism, so that inference was invalid even though its conclusion is
true. The valid evidence is already measured: `data/thr_heldout.json` gives a threshold
optimism of `+0.004223` (worst cell `+0.028913`) for reconstruction and `-0.000202` (worst
`+0.004842`) for the oracle — both far below a 0.361 deficit, which does rule out tuning
against it. Held-out re-selection proper remains impossible here:
`held_out_control.threshold_reselection_possible: false`, because `populations_s0.npz` stores
binary volumes already thresholded at logit > 0 while the Q1 sweep is over logits.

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
fraction from 1.000 to 0.000 while accuracy stays at 0.99960 and IoU at 0.9866; the signal the
topology registers exceeds the cost accuracy registers by a factor of 2.5×10³ at 32³ and
9.7×10³ at 48³.

**Evidence.** `data/blind_identity.json` (confusion matrices counted directly, both grids, all
831 and 347 held-out shapes), `data/blindness.json`, `data/topo_stats.json` (`blindness`).
**Regenerate.** `python gd/blind_identity.py && python gd/blindness.py`.
**Displayed.** Table 3, Table 4, Fig. 2, §6.4.
**Seed scope.** Both grids, full held-out splits. **Status: verified**, with the worst-case
caveat below.

**Correction recorded — the identity is algebra, not measurement.** We first reported the
accuracy loss as "numerically equal to m/N to within four parts in a thousand, the size of the
discretisation error in which cells count as removed", quoting a measured ratio of 0.996. A
reviewer pointed out that the corruption can only *remove* voxels, so FP = 0 identically, hence
`1 − accuracy = FN/N = m/N` exactly and there is no residual to explain. Counting the confusion
matrix directly confirms it: **total false positives 0 and ratio 1.000000000 at every width on
both grids.** The identity is now stated as Equation 1 with its one-line proof, and the only
measured quantity left is the signal-to-cost ratio, which does grow with resolution. What the
argument gains in honesty it loses in novelty: this is an argument, not a measurement.
**Status: withdrawn interpretation, retained measurement.**

**Disclosed limitation.** The slit is placed at the object's narrowest cross-section by a
heuristic, so it is a worst case, not a typical corruption. The matched random-slab control
was run (`data/blindness_control_full.json`, all 831 held-out shapes, volume-matched): a
*non-adversarial* deletion of 1.24% of the object takes single-component fraction from 1.000
to 0.953 at an accuracy cost of 3.7e-4 — a ratio of 1.6e2 against the slit's 2.5e3 at
matched volume. The effect therefore does not depend on the adversarial placement; that
placement buys a factor of ~16 in the ratio, not the effect. The two arms converge as
removed volume grows (factor 1.31 at 19% removed, 1.06 at 47%), which is what a
volume-weighted metric predicts. What remains unmeasured is how often natural generator
failures land in the regime where deletion is small enough to be invisible.

**Tests.** `tests/test_retractions.py::test_blindness_is_an_identity_on_both_grids_not_an_approximation`,
`::test_the_identity_holds_because_fp_is_zero_not_because_of_a_coincidence`,
`::test_blind_identity_rejects_a_prediction_that_adds_mass`. The last of these is the important
one: it builds a prediction that *adds* a voxel and asserts the identity then **fails**, so the
module cannot be asserting `all_identities_hold` vacuously.

---

## C7 — Descriptor batteries are blind by construction

**Statement.** The descriptor suite used by quality-diversity methods reduces each shape to
its largest 26-connected component *before* computing any structural descriptor, so a
fragmented shape and its repair receive **identical** descriptor vectors and a MAP-Elites
archive collides them with probability 1.0.

**Evidence.** `data/topo_stats.json` (`descriptor_invariance_audit`,
`qd_cell_collision_rate` = 1.0, `instrument_verdict` = `BLIND_BY_CONSTRUCTION`,
`peek_before_measuring_verified` = true); `gd/descriptors.py` lines 124–128;
`data/descriptor_ablation.json` (`gd/desc_ablation.py`);
`data/desc_control_sample.json` (`gd/desc_control_sample.py`).

**Coverage (measured, not asserted).** The invariance census in `topo_stats.json` covers
**558 samples over twelve arms** (six widths × {gauss, white}), 43–48 samples per arm — a
subsample of each arm, not every sample. In all 558 the eight structural descriptors are
unchanged. The ablation covers a different and larger set: **24 arms / 3,005 samples**.
Those 24 are four samplers × six widths (gauss, mean, raw, white ×
k = 2, 4, 8, 16, 32, 64), **all at 32^3 — one resolution, not two**; an earlier version
of this sentence said “12 arms × two resolutions”, which
`data/descriptor_ablation.json` contradicts, since every one of its 24 `per_arm` keys
begins `res32_`. The two instruments are therefore reported separately rather than
summed: 558 samples for the invariance census and 3,005 for the ablation, the census
arms being a wide subsample of two of the ablation's four samplers.
**Neither covers "every sample of all six white arms"**, and an earlier draft of this
row said so. Corrected.

**Control (per sample, re-derivable).** `data/desc_control_sample.json` records six volumes
from `populations_s0.npz` on which the projection deletes real mass. On
`res32_k16_s0_gauss[8]` (123 → 120 voxels) the shipped suite reports **0 of 11** descriptors
changing while the no-reduction build reports **11 of 11**; `n_arms` is 11 shipped against
1 → 11 without the reduction, and `rotor_r` 4.749 against 10.164 → 4.749. The other five
samples behave the same way at 8–10 of 11. This replaces the earlier "arm count 12→8, rotor
radius 2.12→6.40", **which appears in neither named artefact and is withdrawn**. It matters
that the control moves a quantity the shipped code would otherwise hide: a control that only
moved `n_comp_top` would be testing the connected-component count, which is not a design
descriptor.
**Ablation (the load-bearing evidence).** `describe` is recompiled from its own source with the
largest-component block deleted and every other line byte-identical, so a difference in output
isolates the reduction. Over 24 arms / 3,005 samples: shipped code gives **11/11** post-reduction
descriptors identical in 100% of samples; with the reduction removed, **11/11 move** (rotor radius
1.04 mean / 15.95 max voxels, arm width 6.14 / 134.2, arm count 0.58 / 11, solidity 0.068 / 1.90,
symmetry 0.022 / 0.75). Synthetic fragmentation at 32³ and 48³: 11/11 move at both. (An earlier
draft said "10 of 11" — wrong; the weakest mover is `hub_fill` at 0.914, still moving. The
symmetry figure was also printed as 0.023, which is not the artefact's 0.022493 rounded.)
**Behavioural guard.** The ablation asserts a *post-condition*, not a source pattern: on a fixed
two-blob probe volume the shipped `describe` must be invariant under projection and the ablated
one must not. Reviewer finding F16 showed the old text-only guard was defeated by a no-op line, an
inverted unrelated descriptor, or re-widening `v` after the block; all three now raise.
**Regenerate.** `python gd/topo_stats.py && python gd/desc_ablation.py`.
**Displayed.** §6.5. **Seed scope.** Seed-free by construction (pure function of arrays and
source); two resolutions; 24 arms.
**Status: verified.**

**Correction recorded.** We first measured this invariance and concluded that projection
*preserves* design structure. That inference was wrong — the invariance is manufactured by the
reduction order, and it is evidence of blindness, not harmlessness. The paragraph now leads
with the retraction. **Status: withdrawn interpretation, retained measurement.**

**Tests.** `tests/test_retractions.py::test_the_ablation_is_behavioural_not_textual`,
`::test_the_shipped_describe_is_invariant_under_projection_and_the_ablated_one_is_not`,
`::test_the_probe_volume_is_actually_fragmented`. The last guards the guard: a
single-component probe would make the behavioural test vacuous.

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
value — and 0.667 at k = 4, 32, 64 as a three-seed mean, emitting one repeated volume with
distinct-array fraction 0.008 (1/128 distinct at every width). Against the oracle **on the
matched cohort** it wins at two of six widths, not four: on seed 0, which is the cohort
`populations_s0.npz`, `repair_all.json` and C10 all use, the constant arm reads
1, 1, 0, 0, 0, 0 against the oracle's 0.594, 0.531, 0.578, 0.547, 0.477, 0.492, so it beats the
oracle at k = 2 and k = 4. It is "four of six" only on the three-seed mean, and that mean is
not a per-width statement about any seed.

**Evidence.** `data/connectivity_all3.json` (`gen.mean`, now with `n = 384` per cell — the
three-seed mean of three proportions over 128 draws each, so 0.667 × 384 = 256 exactly),
`data/connectivity.json` and `data/connectivity_s12.json` for the per-seed values,
`data/repair_all.json`.
**Regenerate.** `python gd/connectivity_all3.py` (verifies the pooling, exits non-zero on any
mismatch; `--write` regenerates). **Displayed.** §6.5, Table 5, Limitations.
**Status: verified-negative** — a negative result about our own proposed remedy.

Three defects were found in this row by an independent audit and are recorded rather than
quietly fixed. (1) The `n` field said 128 for every cell while the statistic was a mean over
384 shapes; the artefact now pools counts and averages rates, so the denominator is reported
honestly. (2) "Beating the oracle at four of six widths" mixed a three-seed-mean rank
statement with a per-width claim; the seed-matched answer is two of six, and both are now
stated. (3) The repeated volume is **not** a single body at four of six widths: its component
counts are 1.0, 1.0, **4.0, 10.0, 2.0, 2.0** at k = 2, 4, 8, 16, 32, 64 (`repair_all.json`,
`rows[].before.ncomp_mean`, seed 0), so at those widths it inherits a score of zero rather
than a high one. The rhetorical point — a generator that repeats one volume inherits
whatever that volume scores — survives, but it is carried by k = 2 and k = 4, where the
inherited score is 1.0.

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

## C14 — The descriptor invariance is caused by the reduction, shown by recompiling it out

**Statement.** The bit-identical descriptors reported in C7 are caused by the largest-component reduction and by nothing else. `describe` is recompiled from its own source with the reduction block deleted and every other line byte-identical, so any difference in output isolates that block. With the reduction in place all 11 structural descriptors are identical in 100% of samples; with it removed all 11 move.

**Evidence.** `data/descriptor_ablation.json`, over 24 arms and 3\,005 samples.

| descriptor | mean \|delta\| | max \|delta\| |
|---|---|---|
| `rotor_r` | 1.045 | 15.954 |
| `arm_width` | 6.144 | 134.174 |
| `n_arms` | 0.575 | 11.000 |
| `solidity` | 0.068 | 1.904 |
| `sym_score` | 0.022 | 0.746 |
| `hub_fill` | 0.051 | 1.000 |

Shipped: the eleven structural descriptors are identical in every sample, while 9 of the nine pre-reduction descriptors still move --- the instrument is not frozen, the reduction is what fixes the structural half. Ablated: 11 of 11 structural descriptors move, weakest `hub_fill` (mean 0.051). Synthetic fragmentation at $32^3$ and $48^3$: all eleven move at both grids.

**Why it is a separate claim from C7.** C7 says the invariance exists. This says it is *caused* by one identifiable block, which is the stronger statement and the one that licenses the word "by construction". A correlation between two facts about the same codebase would not.

**Behavioural guard, not a text guard.** The ablation asserts a post-condition: on a fixed two-blob probe the shipped `describe` must be invariant under projection and the ablated one must not. Reviewer finding F16 defeated the original text-only guard three ways --- a no-op line, an inverted unrelated descriptor, and re-widening `v` after the block. All three now raise.

**Correction recorded.** An earlier draft said "ten of the eleven move". That was false: the count is eleven of eleven at both grids and at every one of the 24 arms. The error came from reading one row of the ablation table and generalising it.

**Raw artefact.** `data/descriptor_ablation.json`.

**Regenerate.** `python gd/desc_ablation.py`.

**Displayed in.** Section 6.5, the paragraph reporting the ablation.

**Seed scope.** Seed-free. The ablation is a pure function of the committed arrays and the shipped source, so a second training seed cannot change it.

**Status.** `verified`.

## C15 — Re-selecting the occupancy threshold in-sample is worth barely anything

**Statement.** The occupancy threshold in the matched-occupancy control is selected on the same samples it is evaluated on, which is optimistic. We measured the optimism directly by selecting on one half and evaluating on the other: it is +0.004 on average for reconstruction and -0.000 for the Gaussian oracle. The worst single half is +0.055 for reconstruction and +0.031 for the oracle; the worst *arm mean* (which averages the two split directions and so cancels part of the selection error) is +0.029 and +0.005 respectively. That is far too small to account for the deficit the control reports.

**Evidence.** `data/thr_heldout.json`, 128 samples per arm, split-half.

| arm | in-sample | held-out | optimism (mean) | worst arm mean | worst single half |
|---|---|---|---|---|---|
| recon | 0.715 | 0.711 | +0.004 | +0.029 | **+0.055** |
| gauss | 0.680 | 0.681 | -0.000 | +0.005 | **+0.031** |

**Correction — the column was mislabelled and the figure understated.** The row previously carried a single column headed "optimism (worst half)" giving +0.029/+0.005. Those are the maxima of the six per-arm means, not per-half values. Recomputing `in - ho` per half from `rows[].halves` gives extremes of +0.055422 at `k=64` half A for reconstruction and +0.031250 at `k=64` half B for the oracle — roughly 1.9× and 6× larger. Both columns are now published. The qualitative conclusion survives: even +0.055 is an order of magnitude below the 0.361 deficit the control reports.

The oracle's optimism is negative on average, meaning the held-out estimate is if anything *better* than the in-sample one; a selection effect cannot run the wrong way, so for that arm the control is not merely optimistic, it is unbiased to within the split noise.

**Why this is a claim and not a caveat.** It is the answer to the strongest objection to the matched-occupancy control: that the control was tuned to produce its result. The magnitude is what settles that, and the magnitude is what is recorded here.

**Not claimed.** That the control is exact. The threshold is still selected on data the arm generated, and the split-half bound measures only the *selection* component of the optimism, not any dependence between the two halves through the shared checkpoint.

**Raw artefact.** `data/thr_heldout.json`.

**Regenerate.** `python gd/thr_heldout.py`.

**Displayed in.** Section 6.3 and the limitations register.

**Seed scope.** Seed 0, resolution 32, one split. Reported as a bound, not an estimate.

**Status.** `verified`.

## C17 — The pair of statistics is necessary but NOT sufficient, and we say which attacker survives

**Statement.** Nine emitters were built explicitly: a repeater (1 distinct body × 128), a held-out
memoriser (128 distinct held-out shapes), a train memoriser (128 distinct train shapes), a
novel-but-fragmented scatter matched to corpus occupancy, **128 distinct solid
ellipsoids**, **128 occupancy-matched solid ellipsoids**, three memorised/ellipsoid blends
(64/64, 62/66, 63/65), and four boundary-thickened camouflage populations. The pair (topology,
novelty) rejects **seven of the nine**. Yield alone rejects 2, novelty alone rejects 6, the pair
rejects 7, and the structure floor rejects 5. **Two attackers survive both arms**:
`ellipsoid_solid128` (nn-val IoU 0.316) and `ellipsoid_volmatched128` (nn-val IoU 0.318), both
distinct (1.000), connected (1.000), novel (fraction above 0.95 = 0.00), and obviously not an
aircraft. The four camouflage populations also pass both arms, by construction: they are
corpus-derived and thickened only, so the yield arm does not fire. Neither statistic rejects an
honest arm: the 18 learned arms span yield 0.117–0.586 with zero rejected.

**Correction — the counts were stale by two revisions.** This row previously said six emitters
with novelty rejecting 4, the pair rejecting 5, and exactly one survivor
(`ellipsoid_solid128`). `data/topo_gate.json`'s `summary` reads `n_attackers 9`,
`attackers_rejected_by_novelty 6`, `attackers_rejected_by_pair 7`, and two ellipsoid families
with `rejected_by_pair: false`. The qualitative conclusion is unchanged (the pair is necessary,
not sufficient, and a solid ellipsoid survives both arms) but three counts were wrong and the
survivor set was a proper subset. **Status: withdrawn, corrected.**

**Evidence.** `data/topo_gate.json` — per-emitter `topo_yield`, `frac_single`, `distinct_frac`,
`nn_val_frac_gt_095_ge`, `rejected_by_topo_yield`, `rejected_by_novelty`, `rejected_by_pair`,
`bbox_fill_mean`; `summary` carries the counts, the honest band, the calibration population, and
the structure-floor verdict. The nine attackers are the non-`arm_` entries of `emitters`; the
28 `arm_…` entries are the honest population. Note the file has 37 emitters total, of which 13
are non-arm, and 9 of those 13 carry a `rejected_by_*` triple — the four `camo_thick*` rows are
the camouflage population reported separately under `summary.camouflage`.
**Regenerate.** `python gd/topo_gate.py` (needs `data/cache32.npy`).
**Displayed.** §6.5, abstract, Limitations, Conclusion.
**Seed scope.** Deterministic given the corpus and split; one RNG seed for the attacker
constructions, which are constructions and not measurements of a generator.
**Status: verified-negative** — a negative result about our own proposed remedy, reported as
primary content.

**Correction recorded — the counterexample was constructed against us.** An earlier version of
this claim said the pair "rejects every emitter we could construct", over four attackers. A
reviewer then built the ellipsoid and the blend, and both pass. The paper now says "necessary but
not sufficient", names the survivor, and states that we found it only because a reviewer
constructed it after we had written the stronger sentence. **Status: withdrawn, corrected.**

**The structure floor, computed and explicitly refused.** A third arm — mean bounding-box fill
inside the corpus's 1st–99th percentile (0.0165–0.0778) — rejects the ellipsoid and the blend. It
also rejects **18 of 18 honest arms**, because a learned sample is systematically denser than a
real aircraft (honest fill 0.096–0.281). `structure_floor_is_usable: false` is recorded in the
artefact with the note "A statistic that rejects the population it is meant to accept is not a
defence." It is reported as a diagnostic and not shipped as a gate.

**The free parameter, and why it is where it is.** The yield cut is the only tunable. It is
placed at 0.1 by mechanism — a repeater scores exactly 1/n, i.e. 0.008 at n = 128 — rather than
by quantile of the honest arms. We first placed it at 0.5, which rejected two of six real arms;
that is a threshold fitted to noise. **The margin is 15×, not 61×**: 0.117/0.1 = 1.17 to the
honest floor, 0.1/0.0078 = 12.8 above the repeater. The retracted 61× figure divided the honest
floor of *the six seed-0 Gaussian arms only* (0.477) by the repeater, which is the wrong
population — reviewer finding F12.

**The novelty boundary is `>= 0.1`, not `> 0.5` — because a threshold on a fraction licenses that
fraction of copies.** The test was `frac_gt_095 > 0.5`, which a 64-of-128 attacker satisfies at
exactly 0.500 and passes. It became
`max(nn_val_frac_gt_095_ge, nn_train_frac_gt_095_ge) >= NOVELTY_FRAC_MAX`. That fixed the
exact-boundary case and nothing more: reviewer 3 swept the blend ratio and showed 62/128 (0.484)
and 63/128 (0.492) memorised shapes still passed. Both blends are now built in `gd/topo_gate.py`
and recorded in the artefact's `summary.blend_sweep`, so the cut is pinned by a committed
artefact. The cut then moved to **0.1**, by mechanism — any verbatim copy is plagiarism — and the
tightening costs nothing because **all 18 honest arms score exactly 0.000 on both columns**: no
learned sample in this study is within 0.95 IoU of any corpus shape. What remains true and is
stated in the paper: the arm is still a threshold on a fraction, so at 0.1 a population could carry
12 verbatim held-out shapes of 128 and pass.

**Tests.** `tests/test_topo_gate.py`, 11 tests. Mutations caught: IoU dividing by the sum instead of
the union; the cut moved back to 0.5. The second initially SURVIVED because the tests read the
built JSON rather than the module — the test now pins `topo_gate.YIELD_REPEATER` against the
artefact and against a hard upper bound. The margin test asserts `== 1.171875` **and** `< 4.0`, so
a future edit that makes the margin look large again fails loudly. A dedicated test pins the blend
sweep (three blends, all rejected, honest max exactly 0.000) so loosening the novelty cut fails
rather than passing silently.

**What this claim deliberately does not say.** That the pair is a validity gate. It is two
necessary conditions with a named counterexample to sufficiency.

---

## C18 — WITHDRAWN: the descriptor remedy's headline evidence was definitional

**Status: withdrawn in full.** Recorded here rather than deleted, because the correction is the
most instructive thing in the paper.

**What we claimed.** A topology-aware suite (component count, largest-component share, count and
mass of pieces below a 2% floor, component-size entropy, per-label bounding-box fill) "responds to
projection on 100% of the 1,722 samples where projection removed something, against 0% for the
shipped suite", and that its entropy shift "correlates 0.96 with the deleted mass fraction". Both
were presented as evidence that the blindness is fixable and that the fix is a measurement.

**Why both are wrong.** `data/desc_topo_tautology.json`, produced by `gd/desc_topo_tautology.py`:

1. **The response rate is arithmetic.** Projection maps a multi-component volume to a
   single-component one, and **8 of the 9 topology-aware names are constant on a
   single-component volume**. So the response rate on the removal partition is 1.000 by
   construction. The one-line detector `1[n_comp(x) > 1]` scores **bit-identically to the whole
   nine-descriptor suite**: 0.0000 where projection was the identity, 1.0000 where it removed
   something. Detecting fragmentation needs no descriptor suite at all.
2. **The severity correlation is also arithmetic.** For two components with mass fractions p and
   1−p, deleted fraction = min(p, 1−p) and entropy shift = H(min(p, 1−p)); both are monotone in
   the same scalar, so their correlation is ≈0.95 *by arithmetic alone*. Measured on synthetic
   volumes with no geometry: **0.9518**, against the 0.9589 we reported. A correlation between a
   quantity and a monotone function of itself is not a finding.
3. **One descriptor is non-definitional.** `label_fill` is the only name not pinned to a constant
   by the projection, and it moves on **0.356** of removals — a poor detector, not a measurement
   of severity.

**Evidence.** `data/desc_topo_tautology.json`.
**Regenerate.** `python gd/desc_topo_tautology.py` (needs `data/populations_s0.npz`).
**Displayed.** §6.5, as a retraction. **Seed scope.** Seed-free.
**Tests.** `tests/test_retractions.py::test_the_descriptor_response_rate_is_definitional`,
`::test_only_one_descriptor_in_the_suite_is_non_definitional`,
`::test_desc_topo_tautology_uses_a_removal_predicate_that_is_not_a_component_count`,
`::test_tautology_partition_matches_the_shipped_artefact`.

**What survives from the remedy.** The *measurement* of how much projection deletes, at voxel
level, is real and is now C19. What does not survive is the claim that the descriptor suite is a
workable fix, and the claim that either of its two headline statistics measured anything.

**What this claim deliberately does not say.** That the suite is a better archive objective. It is
more expensive than the shipped one (full-resolution labelling rather than planform), and it is
blind to whether the largest surviving body is a plausible aircraft — the same limit the shipped
suite has, and not one any descriptor in either suite can lift.

**The pattern.** This is the fourth instance in this programme of a statistic that looked like a
result until it was traced to its algebra (the others: the blindness "ratio", the descriptor
response rate as a discrimination test, and the n_comp correlation). All four were found by
adversarial checking and none by the tests we had written at the time. The lesson is now enforced
structurally: every statistical claim carries a one-line "what is this by construction?" test.

---

## C10 — The historical collapse narrative does not reproduce

**Statement.** At 32³ on this corpus, distinct-array fractions are 0.875–1.000 and the
constant emitter is rejected by the distributional battery, so "severe free-running collapse"
is not the phenomenon here. Mean pairwise IoU sits at 0.074–0.242 **across the 22 three-seed
cell means**; the 66 individual arms span 0.061–0.256. The spread is real, the unit is a cell
mean, and an earlier draft quoted the cell-mean range as if it were the arm range.

**Evidence.** `data/analysis_results.json` (`_no_collapse`, `outcomes.*.S_iou`),
`data/dist_fidelity.json`.
**Regenerate.** `python analyze.py`. **Displayed.** §6.6.
**Seed scope.** s0. **Status: verified-negative.**

The historical claim belongs to an earlier project configuration and is not reproducible in
this one; we say so rather than inherit it.

**Correction recorded.** An independent audit found one presentational defect in this row, and
only one: every number in the statement reproduces exactly (0.875–1.000 distinct-array
fraction, a criterion maximum of 0.016 over 54 arms, standard deviation 0.0030, a degenerate
floor of C = 1.00, 78% saturation), but "0.074–0.242" was a range over three-seed cell means
presented as an arm range, which understates the arm-level spread in both tails. Both are now
given, with the unit named. The verdict itself is unchanged.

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
oracle value anywhere in the grid (0.611) sits below the reconstruction grand mean (0.655) and far
below the corpus (1.000), but above the worst reconstruction width mean (0.516 at k = 8) and above
the worst single cluster (0.337 at k = 4, s0) -- an overlap we state rather than suppress. (The withdrawn
form of this sentence compared 0.611 against 0.728, which is k = 64 seed 0, not a width mean.)
Reconstruction connectivity is non-monotone across the grid (0.521 at width 20/75 epochs
against 0.781 at width 12/75), which we do not have an explanation for beyond run-to-run
variance.

---

## C12 — The corpus is 99.74% single-component at source resolution

**Statement.** All 2,313 volumes censused at 96³: 2,307 single-component, 6 with two
components, none worse. At 32³ all 2,313 are single-component. The rasteriser applies no
dilation, closing or hole-filling.

**Evidence.** `data/corpus96_census.json` (exhaustive census, not a sample);
`data/connectivity_conventions.json` for the structuring-element sensitivity.
**Regenerate.** `python gd/corpus96_census.py`; `python gd/conn_conventions.py`.
**Displayed.** §5. **Status: verified.**

**Connectivity convention, stated because it changes the number.** At 32³ the corpus
fraction is 1.000000 under 26-connectivity and 0.999568 under 6-connectivity, and the
difference is exactly **one** shape of 2,313: index 1504, a held-out 263-voxel airframe whose
components under 6-connectivity are a 262-voxel body plus a single voxel, because one voxel
touches the rest only at a corner. We report the count rather than the proportion, because
the proportion invites the reading that 0.04% of the corpus is fragmented when the entire
sensitivity rests on one corner contact. Every topology result in this paper uses
26-connectivity, matching the convention of the trained sample censuses; the
6-connectivity values are given here only so a reader switching conventions cannot mistake
0.999568 for a different corpus.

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

## C19 — Projection deletes part-like mass in a third of the samples it repairs

**Statement.** The largest-component operator is not cosmetic. A component carrying ≥ 2% of the
object's voxels is deleted in **3.4% to 33.6%** of samples depending on the arm, with a **mean
across arms of 21.1%**; per-arm mean deleted mass runs **1.4% to 12.1%** of the object (mean over
arms **6.2%**). The deleted components have a per-arm median bounding-box fill of **0.62–1.00**
(mean 0.73) against 0.785 for a disc inscribed in its box, and median roundness **0.50–0.83**
(mean 0.70).

**Correction 1 — the headline was one cell.** The row previously quoted 33.6% as if it were the
population figure. `33.59375%` is exactly `res32_k16_s0_white` (86/256). There is no aggregate in
`projection_deletion.per_arm`; each of the 12 arms carries its own `frac_with_ge1_substantial`.
The paper now gives the range and the mean across arms.

**Correction 2 — "rising to 33.6% at k=16" was not a trend.** 3.4% is `gauss` at k=2 and 33.6% is
`white` at k=16, so the sentence crossed arms and then stopped rising: k=32 is 0.320/0.331 and
k=64 is 0.192/0.320. The claim of monotone progression is withdrawn; the per-arm table is quoted
instead.

**Correction 3 — the bbox-fill range contradicted its own artefact.** The row said "0.67–0.71",
but 0.7331 is the *mean* `deleted_component_disc_likeness` in the same file, and the per-arm
medians actually span 0.615 to 1.000. Range and mean are now both stated.

**Evidence.** `data/topo_stats.json` (`projection_verdict` for the five scalars;
`projection_deletion.per_arm` for the 12-arm decomposition), computed by `gd/topo_stats.py`.
Note `per_arm` lives under `projection_deletion`, not under `projection_verdict`.
**Regenerate.** `python gd/topo_stats.py`.
**Displayed.** §6.5, the paragraph following the descriptor retraction.
**Seed scope.** Seed 0, 32³, 12 arms for the decomposition; the five scalars in
`projection_verdict` are computed over the pooled 24-arm populations.
**Status: verified**, with the "disc-like ⇒ rotors" reading held as **conjecture**.

**Why this replaces a descriptor-based argument.** The claim that projection is harmless was
originally supported by descriptor invariance. That support was void (C7, C18). The voxel-level
census replaces it because it does not pass through the instrument that is blind: it counts
components and their masses directly. It reaches the opposite conclusion to the one we first
published, which is why it is the right instrument.

**Two bugs fixed inside this measurement.** The first version reported "100% of samples lose a
component", because `n_substantial` counted the *largest* component — the one projection keeps.
The second divided bounding-box fill by the full 32² grid instead of the component's own box,
which made every component look solid. Both are fixed and both are noted in the artefact.

**`[conjecture]`.** That the deleted parts are rotors. Bounding-box fill and roundness are
consistent with discs and nothing more; no correspondence between deleted voxels and a named part
was established. Stated as conjecture in the paper.

---

## C20 — The junction between the two instruments is where the paper's argument sits

**Statement.** Two facts, one measured and one proved, that together define the paper's
contribution. (i) Proposition 1: no metric that factors through the confusion-matrix counts can
distinguish two volumes with the same counts, and connectivity is not of that form — hence a
whole *family* of metrics is arrangement-invariant, not merely badly thresholded. (ii) The
constructive witnesses: two volumes whose counts are equal (one component vs two) score
identically to twelve decimals, and — the strong form — two 644-voxel volumes against a real
held-out aircraft, one a 506-component dust cloud and one a single slab, both disjoint from it,
also score identically while differing by 505 components.

**Evidence.** `data/arrangement_witness.json` — `rows` (the exchange witness: ncomp 1 vs 2,
counts `{tp: 3840, fp: 1, fn: 0, tn: 28927}`, accuracy 0.999969, IoU 0.999740, Dice 0.999870),
`permutation` (the strong form: 644 voxels, ncomp 506 vs 1, accuracy 0.960693, every metric
bit-identical), and `checks` (five booleans, including two control checks).
**Regenerate.** `python gd/arrangement_witness.py` (exits non-zero if any check fails).
**Displayed.** §3, Proposition 1 and both witnesses.
**Seed scope.** Deterministic given the split; the scattered cloud uses one RNG seed.
**Status: verified.**

**The control had to be fixed twice, and both fixes are recorded.** The first control added a
detached debris voxel — exactly one false positive, which reproduces the witness's own confusion
matrix, so it controlled nothing. The second removed one true positive, which changes the counts
but leaves (TP+TN)/N untouched, so it printed the *same* accuracy as the witness rows and
demonstrated nothing. It now adds five false positives and its accuracy (0.999847) measurably
differs. A reviewer caught the second version; the first I caught myself, and neither was caught
by the test as written.

**The witness's second form was also wrong first.** I built the strong form by relocating a real
shape's own voxels, which FAILED — correctly, because relocated voxels overlap the ground truth
differently, so that is not an arrangement with equal counts. The strong form needs two
*predictions* of equal size, both disjoint from the ground truth. Recorded because the failure is
informative: "same counts" means same (TP, FP, FN, TN), not same number of occupied voxels.

**Tests.** `tests/test_retractions.py` (26 tests) and `tests/test_objective_geometry.py`
(12 tests). The witness script is itself a test: it exits non-zero on any failed check.

---

## C21 — The validity screen, made fair, is one check and it is the topological one

**Statement.** The geometric-validity screen shipped with this codebase (`CLI/aircraft_validity.py`, twelve checks, seventeen numeric bounds) passes only **36.3%** of held-out real aircraft (109 of 300), so its verdicts on generated samples could not distinguish a bad generator from a mis-drawn bound. Required to BOTH accept at least 95% of real aircraft AND reject the best generated arm, **exactly one of the seventeen bounds is admitted: `{'direction': 'min', 'shipped': 0.7, 'calibrated': 1.0, 'corpus_accept_shipped': 1.0, 'corpus_accept_calibrated': 1.0, 'arm_accept_best': 0.46875, 'arm_accept_best_name': 'res32_k4_s0_white', 'discrimination': 0.53125, 'arm_accept_mean': 0.2907986111111111}`**, which accepts 100.0% of held-out real aircraft and leaves a discrimination margin of 53.1 points.

**Evidence.** `data/gate_g1.json` (shipped screen, all 24 arms), `data/gate_g1_calibrated.json` (per-bound 95% quantiles on the training split), `data/gate_g1_joint.json` (iterative joint fit), `data/gate_g1_discriminative.json` (per-check accept rate and discrimination).

**Regenerate.** `python gd/gate_g1.py && python gd/gate_g1_calibrate.py && python gd/gate_g1_joint.py && python gd/gate_g1_discrim.py`. Displayed in Section 7.1 and Table 6. Seed scope: seed 0, $32^3$, 300 held-out aircraft, 128 samples per arm.

**Calibration chain, in order.**
1. Shipped bounds: 36.3% of real aircraft accepted. Two checks account for most rejections: `planform_sparsity` fails 148 of 300, `grounded_occupancy_envelope` fails 73.
2. Per-bound 95% quantiles on TRAINING, evaluated once on held-out: 81.0%. Not 95%, because seventeen independent 95% bounds conjoined do not accept 95% of anything. Six thresholds account for the gap; the worst is `planform_fill_ratio`, shipped at 0.750 and admitting only 61.7%.
3. Joint greedy fit to 95% on TRAINING succeeds -- 95.0% train, 97.3% held-out, 13 iterations -- but only by driving fourteen of seventeen bounds to a non-binding quantile of zero. The check set is individually plausible and collectively contradictory.
4. Scored on both criteria simultaneously, one check is admitted. 10 of the other sixteen have NEGATIVE discrimination: generated samples pass them MORE often than real aircraft. The worst are `tail_fraction` (-5.0), `thickness_fraction_z` (-4.8), `occupancy_ratio` (-4.2) and `occupied_bbox_fill_ratio` (-4.2). Two are exactly flat (`center_low_end_fraction`, `center_high_end_fraction`: both accept 100% of both populations). Beyond the admitted check only 4 checks have any positive margin at all, and all are under 0.15: `symmetry_score` 14.5, the two wing fractions 5.9 and 1.2, and `span_fraction_y` 0.8.

**The admitted gate.** `largest_component_fraction` at the 5% training quantile (bound 1.0): held-out corpus 100.0%, best arm `res32_k4_s0_white` 46.9%, next two 45.3% and 43.8%, worst `res32_k16_s0_mean` 0.0%, and all six constant emitters exactly 0.0%.

**Why this is the strongest external evidence in the paper.** The battery was built by others, for this purpose, with thresholds we did not choose, and we did not know which check would survive. It contributes one usable statistic and that statistic is the component count. The paper's thesis arrived here from a direction it did not construct.

**Status.** `verified`. **Not claimed:** that the other sixteen checks are useless in general -- only that on this corpus, at this resolution, they do not separate real from generated geometry. A check that fails to discriminate here could discriminate on a corpus with different design conventions.

## C22 — The external-CFD gate is unevaluable, and the defect is a Mach bias

**Statement.** The 5% `sonicFoam` agreement gate cannot be scored on the shipped comparison, because **the reference is not grid-converged**: `sonicFoam` disagrees with itself by 27% to 38% between the two grids it was run on, against a 5% tolerance. The count of passing rows (2 of 8 on matched grids) is a statement about which grid was picked, not about solver agreement. What the data does support is a smooth, monotone, nearly grid-independent multiplicative bias in Mach.

**Evidence.** `data/gate_g7_sonicfoam.json` (recomputed gate counts), `data/gate_g7_reference.json` (reference and LBM self-convergence), `data/gate_g7_bias.json` (ratio model), plus the four refutations.

**Regenerate.** `python gd/gate_g7_sonicfoam.py && python gd/gate_g7_reference.py && python gd/gate_g7_bias.py`. Displayed in Section 7.2, Tables 7 and 8. Seed scope: deterministic (a fixed shipped artefact), not seed-dependent.

**Four numerical explanations tested and refuted.** Each is a committed artefact, not a deleted dead end:
1. **Transit under-convergence** -- `gate_g7_convergence.json`, `gate_g7_convergence_reopened.json`. At M=0.10 Cd is within 0.15% of converged by two transits; the shipped 1000-step budget is 0.90 transits at M=0.05 but the run is converged there to 1.3%, and at M=0.10 to 0.2%.
2. **Reynolds mismatch** -- `gate_g7_equal_re.json`. Holding the ACHIEVED lattice Reynolds number fixed across (M,N) = (0.05,64), (0.10,32), (0.20,16) leaves a 47.1% Cd spread against 52.3% at fixed grid.
3. **LBM grid non-convergence** -- `gate_g7_grid.json`. At fixed Mach, Cd moves by 0.6% and 0.8% over N=32 -> 48 -> 64.
4. **training_drag substitution** -- `CLI/solver_grid_speed_study.py:104` reads `coeffs["drag_coefficient"]` (the raw value), so the substituted `training_drag_coefficient` never enters the comparison.

**Reference self-convergence (the decisive table).**

| Mach | Cd at 32^3 | Cd at 64^3 | relative change |
|---|---|---|---|
| 0.05 | 0.44714 | 0.29301 | -34.5% |
| 0.10 | 0.42188 | 0.26063 | -38.2% |
| 0.20 | 0.51806 | 0.35973 | -30.6% |
| 0.30 | 0.35865 | 0.26103 | -27.2% |

The internal solver is comparably grid-sensitive over the same refinement (24.2% to 27.0%), so both sides are under-resolved relative to the gate.

**What survives: the ratio.**

| Mach | LBM/sonicFoam at 32^3 | at 64^3 | change |
|---|---|---|---|
| 0.05 | 4.044 | 4.679 | +15.7% |
| 0.10 | 2.613 | 3.087 | +18.1% |
| 0.20 | 1.438 | 1.531 | +6.5% |
| 0.30 | 0.984 | 0.997 | +1.4% |

The ratio is smooth and monotone in Mach, and changes by 10.4% on average across refinement while each solver individually changes by 29.2%. The two codes track each other through refinement far better than either tracks its own converged value: the signature of a shared geometric scale and a Mach-dependent multiplier, not independent numerical error. Fitted as ln r = 1.5831 -5.5809 M, R^2 = 0.9751 over four points.

**Correction recorded.** The `R^2` is a model of a four-point series, and its fitted endpoints (3.68, 0.91) differ from the observed ones (4.04, 0.98) by enough that the observations are the numbers to quote. An earlier draft of the verdict sentence quoted the model as if it were the measurement; that was caught by re-reading the generated string against the artefact and is fixed in `gd/gate_g7_bias.py`.

**Status.** `verified-negative`. The gate is closed as *unevaluable on this data*, with the reason measured and four alternative explanations refuted. **Not claimed:** that the solvers would agree at a converged reference -- that experiment requires a grid-converged `sonicFoam` solution, which the shipped sweep did not achieve and which the reference's own two grid columns show it did not achieve. OpenFOAM is installed and runs on this host; the gate fails on the reference's resolution, not on tool availability.

## C23 — The sonicFoam reference is not grid-converged, measured first-hand

**Statement.** Running `sonicFoam` on one fixed whole-aircraft geometry at successively finer grid resolutions makes the drag coefficient fall monotonically, and the last refinement still moves it by more than the five per cent the gate applies. The reference therefore cannot adjudicate a five per cent agreement claim, and the reason is its own resolution rather than a disagreement between codes.

**Evidence (measured on this host, not inferred).**

| grid | $C_d$ | $C_l$ | relative change |
|---|---|---|---|
| 16 | 0.4366 | 0.0191 | --- |
| 24 | 0.3932 | 0.0436 | -9.9% |
| 32 | 0.3334 | 0.0228 | -15.2% |
| 48 | 0.2642 | 0.0366 | -20.8% |

- Grids [16, 24, 32, 48]; $C_d$ 0.4366 -> 0.3932 -> 0.3334 -> 0.2642; last relative change **20.8%** against a 5% tolerance.
- Observed order of accuracy **-0.77**, i.e. pre-asymptotic, not a converged scheme.
- Reference length and reference area are **identical across every grid** ([0.903604], [0.119713]), so refinement changes the flow and not the normalisation.
- Every point carries its `resource_guard` evidence (triangles, grid, free GB at launch), so the run can be shown to have been bounded.
- `checkMesh` **failed on 4 of 4 grids**: concave cells (checkMesh 'Failed 1 mesh checks'). The coefficients are still computed, so this is a resolution study on a mesh we would not submit.
- The flow ran **above its configured Courant number**: the launcher is given `--max-co 0.25`, the case writer hard-codes `maxCo 0.35` into `controlDict`, and the solver log peaks at **0.622** -- 1.78 times the value it was told and 2.49 times the value the launch configuration implies, because `maxDeltaT` is derived from the base grid spacing while `snappyHexMesh` subdivides the surface cells one level.

**Raw artefact.** `data/gate_g7_resolution.json`.

**Regenerate.** `python gd/gate_g7_resolution.py --grids 16,24,32` then `python gd/merge_g7_ladder.py` to fold in the grid-48 point (bounded; ~12 min at these grids, ~19 min for grid 48).

**Displayed in.** Section 7.2, paragraph \emph{We did not have to infer this}; `gd/sec_gates.py` asserts monotonicity, non-convergence and a fixed normalisation before writing it.

**Seed scope.** Deterministic: no sampling, no seed. Fixed geometry, fixed Mach, fixed transition model, one ladder of resolutions.

**Correction recorded — a published claim retracted.** An earlier version of Section 7 said the gate could not be tested because no runnable OpenFOAM existed on this host. That was false. It was inferred from `which` on an unsourced `PATH` plus a stale distribution name (`Ubuntu-24.04` versus the registered `Ubuntu2404`). OpenFOAM 2406 is installed and every solver resolves once `etc/bashrc` is sourced; `CLI/openfoam_case_utils.py` now detects the environment instead of assuming it, and `gd/probe_openfoam_env.py` proves it by performing a real solve rather than a lookup. **A missing environment variable is indistinguishable from a missing tool until the tool is run.**

**Correction recorded — three defects produced impossible numbers first.** (1) The STL spans 171 units while the case template assumes a unit-scale body, so the prescribed end time implied ~151,000 steps; it timed out at 0.088 s of simulated time. (2) Scaling the mesh in memory only left the original file on disk, so OpenFOAM received a 171-unit body inside a +/-1 domain, the surface fell outside the mesh, no body patch was created, and the force lookup failed on a patch that did not exist -- surfacing as `None`, then as a **negative** drag coefficient. (3) Surface refinement `(0 0)` with snapping off cut 4,087 cells and the body patch was too coarse to integrate. Each was caught only because the number was checked for sign and magnitude rather than for presence.

**Status.** `verified`. **Not claimed:** that the two solvers would agree at a converged reference. That experiment needs a converged `sonicFoam` solution, and this artefact is the measurement showing it is not converged at the resolutions available.

**Not claimed either:** that this reproduces the shipped column's exact values. The STL the shipped sweep used (`build/solver_diagnostics/.../implicit_snappy_g32_snap0_lvl00.stl`) was never committed -- `build/` is gitignored and git history holds no copy -- so this study tests the reference solver's resolution behaviour on a geometry that does exist in the repository.

## C24 — The 70% dominance rule is satisfiable by a population with zero single-component fraction

**Statement.** The shipped composite validity gate includes a dominant-connected-airframe rule at a 70% threshold. We measured whether that tolerance is exploitable rather than asserting it: taking 60 held-out aircraft and redistributing 25% of each body's mass into isolated satellite voxels leaves **75%** of the population satisfying the dominant-component rule, while the single-component fraction of that same population falls to **0.000**. The rule and the population-level census are therefore not interchangeable measures of the same property.

**Evidence.**

| quantity | measured |
|---|---|
| held-out aircraft perturbed | 60 |
| mass moved into isolated satellites | 25% of each body |
| dominant-component rule pass, after | 0.750 |
| single-component fraction, after | 0.000 |
| lowest dominant fraction observed | 0.189 |
| composite gate pass, after | 0.000 |
| composite gate pass, before | 0.317 |

**Why the composite gate still rejects them, and why that is not a defence.** not because of fragmentation: the samples pass the dominant-component rule in 75% of cases. They fail on planform_sparsity and the other geometric bounds, the same checks that reject two thirds of real aircraft. The gate rejects the debris loudly and for the wrong reason, which is the point of Section 7.1 rather than a defence of the gate.

**What the 0.75 is.** A lower bound on the blindness, not an estimate of it. Moving 25% of a body's mass disconnects the body itself in some shapes, which drops the dominant fraction below 0.70 for a reason unrelated to the satellites. The 25% mass budget is enough to disconnect the body itself in some shapes, which is why the minimum dominant fraction (0.189) is below the 0.70 bound for the remaining quarter. Those samples fail the dominant rule, so the 75% is a lower bound on how often the rule is blind to fragmentation.

**Correction recorded.** The first version of this module reduced the whole result to a single boolean, `claim_upheld = (dom_ok > 0.9 and single_after < 0.05)`. That flag would have been false, and reporting only the flag would have hidden the measured split that is the actual finding: the rule is blind here, and the composite gate rejects for an unrelated reason. The artefact therefore carries the two halves separately.

**Not claimed.** That the dominant-component rule is useless. It is a real check on real geometry. What is claimed is narrower: a threshold on the largest component's *share* is not a test of whether the geometry is connected, and the two can diverge by the entire range.

**Raw artefact.** `data/gate_g1_seventy_rule.json`.

**Regenerate.** `python gd/gate_g1_seventy.py`.

**Displayed in.** Section 8, the Discussion paragraph on what the gate tolerates.

**Seed scope.** Deterministic given the fixed perturbation seeds; 60 shapes.

**Status.** `verified`.

## C25 — The simpleFoam arm cannot test Mach, and that is a second, independent reason

**Statement.** The second reference arm in the shipped study --- 14 `simpleFoam` cases, of which none lands within 5% --- cannot license any conclusion about the internal solver. The case builder reproduces the Reynolds number exactly at every Mach, and `simpleFoam` is incompressible, so Mach does not enter the problem being solved.

**Evidence.**

| quantity | measured |
|---|---|
| reference length | 378.9270 |
| Reynolds number, realised | 100000.0 at every Mach in 0.05--0.50 |
| Reynolds constant across the ladder | True |
| drag range, grid 16 | 3.0% over a 10-fold Mach span |
| drag range, grid 24 | 5.1% over a 4-fold Mach span |
| rows sharing a normalised residual | 11 of 14 |
| shared groups at a power-of-two velocity ratio | True |
| unshared pairs at a power-of-two ratio | 0 |
| widest shared group (0.05/0.10/0.20/0.40) | $C_d$ spread 7.39e-09 |

**Mechanism.** `_compute_dynamic_viscosity` in `run_internal_benchmark.py` returns `rho*U*L/Re`, so the kinematic viscosity is `nu = U*L/Re` and it tracks the freestream speed. Holding geometry and Re fixed, an incompressible solver is asked the identical non-dimensional question at every Mach. The measured drag coefficient is therefore flat by construction, and the flatness reported in the suite is correct behaviour.

The residual grouping is evidence *for* this mechanism rather than against the arm: multiplying a binary float by two is exact, so cases at a power-of-two velocity ratio trace the identical non-dimensional trajectory and their normalised residuals coincide to about $10^{-9}$. Pairs at a non-power-of-two ratio differ in the fourth digit. All shared groups land on a power of two and no unshared pair does, which is what the mechanism predicts and what case reuse would not.

**Corrections recorded.** Two readings of this same data were held and withdrawn before the measurement settled it.

1. Cd is flat, so the reference is Mach-blind --- *withdrawn*: incompressible Cd on a bluff body is expected to be nearly Mach-independent over this range, so flat Cd has no diagnostic power either way; the criterion could not separate a defect from physics
2. 11 of 14 rows share residuals, so the case was reused --- *withdrawn*: rebuilding the cases shows 9 of 15 files differ between Mach 0.05 and 0.10, including the freestream velocity and the viscosity; the case is not reused (gd/gate_g7_case_diff.py)

Both share one error: treating a reference that cannot vary with the independent variable as evidence about the other solver. The second was refuted by rebuilding the cases and diffing them (`gd/gate_g7_case_diff.py`, `data/gate_g7_case_diff.json`): between $M=0.05$ and $M=0.10$ the cases differ in nine of fifteen files, including the freestream velocity in `0/U`, the patch name and the viscosity. They are not reused.

**Relation to C23.** This is a second, independent reason the CFD gate is unevaluable. C23 shows the `sonicFoam` reference cannot certify 5% because it has not converged. This shows the `simpleFoam` reference cannot certify a Mach-dependent discrepancy because Mach is not in its problem. Neither finding depends on the other.

**Not claimed.** That the internal solver is correct. The arm licenses ``these two columns disagree''; it does not license ``the internal solver is wrong'', because a disagreement test needs a reference that varies with the variable under test.

**Raw artefact.** `data/gate_g7_simplefoam.json` (verdict `REFERENCE_ARM_IS_INCOMPRESSIBLE_AND_FIXES_RE`), `data/gate_g7_case_diff.json`.

**Regenerate.** `python gd/gate_g7_simplefoam.py` then `python gd/gate_g7_case_diff.py`.

**Displayed in.** Section 7.2, the paragraph headed *The second reference arm cannot test Mach at all, and that is a different defect.*

**Seed scope.** Deterministic: the artefact is read from a committed suite of runs, not sampled. The viscosity ladder is closed-form and reproduces to machine precision.

**Status.** `verified`.

## C26 — The oracle interval is quoted under the clustering unit the design licenses, not the narrowest one

**Statement.** The Gaussian oracle's single-component fraction is reported as
`0.5704`, with a 95% interval computed over **training seed** as the unit (3 seeds, six widths pooled per seed): `[0.4926, 0.6482]`. The narrower cell-clustered interval `[0.5369, 0.6039]` over the 18 (width, seed) cells is also given, and is 2.32 times narrower, because it treats width as a random factor when width is a factor we set.

**Evidence.** `data/oracle_clustered.json`, produced by `gd/oracle_clustered.py` from `data/oracle_ci.json` (the 24-draw `A_posterior` means). The decomposition over the 18 cell means gives width **41.0%** of the variance, seed **15.3%**, and interaction **43.7%**.

**Regenerate.** `python gd/oracle_clustered.py` then `python gd/verify_numbers_strict.py`.

**Displayed in.** Section 1 ("It is not the prior" bullet).

**Seed scope.** All three training seeds, six widths, 18 cells.

### Why the cell-clustered interval is the wrong default

The paper's own Section 4 declares the (width, seed) configuration the
independent unit, so an interval over cells is internally consistent with
that sentence. It is still not the interval a claim about a *generator*
should carry: width was assigned by us, and the decomposition above shows
it carries more variance than seed. Treating an assigned factor as random
is the standard way a clustered interval comes out too narrow.

### The two `±` conventions, which are not the same quantity

| quantity | value | what it is |
|---|---|---|
| standard deviation of the 18 cell means | 0.0674 | spread of the configuration means |
| pooled standard deviation, 432 draws | 0.0772 | spread of individual draws |

Both have been printed as "`±`" in different places. Every occurrence now
says which it is. This is reviewer 3's N6, and it is a minor finding only
because the two numbers are close; they are not interchangeable.

**Correction recorded.** The draft wrote `$0.570 \pm 0.067$` and described
it as a between-configuration spread without saying that the configuration
was the narrower of the two available units, and the abstract carried
`$0.570 \pm 0.067$` beside `$0.570 \pm 0.077$` in the body with no
statement that they are different quantities.

**R9 reproduced.** This module's cell-clustered interval `[0.5369, 0.6039]` and seed-clustered interval `[0.4926, 0.6482]` match the reviewer's figures to four decimals, which is why the rest of the table is trusted.

**Not claimed.** That the cell-clustered interval is wrong to report — it
is the right interval for a claim about a *width*, and is kept beside the
seed-clustered one for that reason. Nor that three seeds is enough for a
precise variance estimate; three seeds give a `t` interval with two
degrees of freedom, which is why it is wide.

**Status.** verified.

## C27 — What the corpus physically is, and why the unit convention is an inference

**Statement.** The corpus is a fleet of small multirotor UAVs, not fixed-wing or
transport-category aircraft: over the 2000 manifest rows the median mass is `5.331` kg
(mean 5.904, range 2.246--19.17), median cruise `26.0` m/s, median hover endurance
`108.2` s, median range `1858` m, and median specific power `264` W/kg. One voxel at
$32^3$ over a 0.8 m object is about 2.5 cm, larger than a battery pack, so every
topological defect the paper measures is at the scale of whole components rather than
structural detail. The manifest does not document its units; the kg/m/s reading is an
**inference** justified by internal consistency, `Max_Distance/(Max_Speed*Hover_Time)`
having median `0.738`, which is order one only under that convention and would be off by
two to three orders under g/km/h/min.

**Status.** `verified` - a census of every manifest row, recomputed by `gd/verify_numbers.py` (155/155 values, 27/27 predicates).

**Evidence.** `data/design_subtypes.json` (`rows`, 2000 records) via `gd/verify_numbers.py`
C27; the unit check is the same file's ratio arm. The subsection itself is `sec:physical`.

**Why this claim exists.** A round-6 reviewer found that two commit messages and the review
brief asserted these numbers were in the manuscript while `main.tex` contained `5.331`,
`hover`, `kilogram` and `W/kg` zero times each: the subsection had never been written, and
no verifier noticed a whole subsection's absence. It is now written and fully pinned.

**Regenerate.** `python gd/verify_numbers_strict.py` and `python gd/verify_numbers.py`.

**Displayed in.** Section 5.1, "What the corpus physically is".

**Seed scope.** Not applicable: a census of every manifest row, not a sampled estimate.


## C28 — Most component types carry no subtype information

**Statement.** Of the 17 component types in the design specification, **11 are placed on
every one of the 2000 airframes** (`Tube`, `Flange`, `Motor`, `Propeller`, `Sensor`,
`Battery`, `BatteryController`, `Cargo`, `CargoCase`, `UAV_Fuselage`, `Orient`), **six
vary**, and exactly one of those six clears 70% of the corpus (`Para_Hub_6`, 1426
airframes). Presence therefore cannot discriminate between designs for 11 of 17 types;
the discriminative axes are *counts* and *absences*.

**Status.** `verified` - a census of every manifest row, recomputed by `gd/verify_numbers.py` (155/155 values, 27/27 predicates).

**Evidence.** `data/design_subtypes.json` (`component_type_presence`,
`component_type_instances`), read at pin time by `gd/verify_numbers.py` C28; the table is
emitted by `gd/sec_new.py` and is `tab:subtypes`.

**Why this claim exists.** The caption said "Five types are placed on every airframe and
two more on all but a handful" and the body said "Five of the 17 types---<five names>---are
saturated, and two more (`Para_Hub_6`, `Para_Hub_4`) are nearly so", while the table printed
**eleven** saturated rows and exactly **one** row above 70%. The prose contradicted the table
on the same page. Root cause: two hard-coded numerals in `gd/sec_new.py` plus two truncated
slices (`saturated[:5]`, `varying[:2]`) that hid the remainder silently.

**The five presence pins were not enough, and that is recorded because it is the general
lesson.** They ask whether "11" appears somewhere in the manuscript, and it does --- in the
table, which is the very thing the stale prose was contradicting. So the fix is a
**conjunction predicate** (P26) that requires the derived counts and forbids the retired
wording together, with the varying count added after a mutation of it survived the first
version. Five mutations verified red: caption `Eleven -> Five`, caption `six -> two`, body
`11 of 17 -> 5 of 17`, the retired "two more on all but a handful" clause restored, and the
near-saturated name swapped to `Para_Hub_4`.

**Regenerate.** `python gd/sec_new.py` then `python gd/build_paper.py`.

**Displayed in.** Section 5.2 ("Most component types carry no subtype information") and
Table 5.

**Seed scope.** Not applicable: a census of every manifest row.


## C29 — The two diffusion columns are not budget-matched, and the disclosure says which ordering survives

**Statement.** The `raw` and `white` columns of Table 3 come from different iteration budgets.
`white` is a released checkpoint trained for 6000 iterations (`gd/stage_a.py` default); `raw`
is retrained inline by `gd/connectivity.py` at its own default of 3000. They are therefore
*not* budget-matched against each other, and `data/connectivity.json` records no iteration
count. This is disclosed in the paper rather than repaired by swapping tables, because the
shipped table is the only artefact carrying all four arms and the reconstruction column from
one checkpoint set. The matched-budget alternative, `data/stage_a_full.jsonl` (18 cells,
three seeds per width, both diffusion arms trained in one loop at 6000), *confirms* the
falsification result and *refutes* one of the paper's optimisations: under the matched budget
the Gaussian oracle stays above `raw` at all six widths (never below 0.495, reaching 0.740 at
its best, against raw's 0.156 to 0.669) and raw falls strictly from 0.669 to 0.156, but
`white` clears `raw` at only three of the six widths (k = 8, 32, 64) and sits *below* it at
k = 2 and k = 4. The absolute level is also not stable: the two runs differ by up to 0.122 on
the raw column. So the matched artefact supports "a Gaussian fitted to the model's own
posterior beats the model's own sample", which is the falsification test, and supports no
claim that the centred parameterisation recovers ground.

**Status.** `verified-negative` - a disclosure about two different iteration budgets; the ordering it says survives is the one the artefacts give, and the mechanism it explains was not tested by the direct experiment.

**Evidence.** `data/connectivity.json` and `data/connectivity_s12.json` (nsamp 128, seeds
0/1/2, pooled into `data/connectivity_all3.json`) for the shipped columns;
`data/stage_a_full.jsonl` (nsamp 256) for the matched-budget arm. Pinned by
`gd/verify_numbers.py` C29 (six values, all recomputed at pin time, with two hard
assertions: exactly three widths where white clears raw, and the drift in
(0.120, 0.125)). Prose held by predicate P27.

**Why this claim exists.** A reviewer found the budget asymmetry from the sources: the
asymmetry was invisible because one arm is retrained inline and the other is loaded from
disk, so nothing in the artefact compares them. The paper had already disclosed the mismatch,
but its *supporting* sentence was false in both directions at once — it claimed the
matched run "reproduces the ordering" and that "white stays above raw at every width". Both
are wrong under the matched budget. A disclosure resting on a false claim is worse than no
disclosure, because it reads as diligence. P27 requires the surviving ordering and the
failing one to both be stated and forbids the retired wording; red/green 4/4 (retired claim
restored, failing ordering concealed, level drift removed, oracle ordering removed).

# Claims deliberately NOT made

| Not claimed | Why |
|---|---|
| Any aerodynamic property of any geometry | **No generated shape was evaluated aerodynamically.** This row used to read "No CFD was run. Not one solver call is in this paper", which was false: Section 7 runs `sonicFoam` on this host over four grids, and the Courant and mesh audits are local runs too (C25, and the Limitations item). What is not claimed is *aerodynamic performance* --- the ladder is an audit of the reference instrument, on a substituted geometry whose mesh failed `checkMesh` on every grid, and its magnitudes are an indication rather than values. |
| That reconstruction is as bad as generation | Reconstruction averages 0.655, the oracle 0.570; the *ordering* is what we claim, not an equivalence. |
| That these models suffer severe free-running collapse | C10: it does not reproduce (distinct fractions 0.875–1.000). |
| That a constrained generator is superior | We show a one-line projection reaches connectivity; superiority would need better *conditional* structure, untested. |
| That Γ or any latent statistic predicts collapse | Tested as a falsifier; F1–F4 were not adjudicable at this sample size. |
| Novelty for whitening, truncation, or the gain criterion | All published (`arXiv:2505.09458`, `arXiv:2611.13955`). |
| That the fragmentation is unrecoverable | It is cheaply repairable — that is C8, and it constrains our own thesis. |
| That the defect is purely architectural | One architecture family, three seeds. It is representational *here*. |
| Generality to fixed-wing geometry | Corpus is multirotor UAVs; thin fixed wings would plausibly fail worse, which is a prediction. |
| That connectivity alone is a validity gate | C9: a constant emitter passes it. |
| That the pair of statistics is a validity gate | C17: 128 distinct novel connected solid ellipsoids pass both arms. Necessary, not sufficient. |
| That the descriptor remedy's response rate measures anything | C18: withdrawn. 8 of 9 names are constant on a single-component volume, so the rate is 1.000 by construction. |
| That the severity correlation measures severity | C18: reproduced at 0.9518 by arithmetic alone on random two-component mass fractions. |
| That `topo_yield` is validated as an archive objective | C16 shows it is well-defined and separates the arm C9 fails on; it has not been run inside a search. |
| That `topo_yield` resists memorisation | 128 distinct corpus shapes score 1.000; pair it with nearest-neighbour IoU. |
| That "the corpus is 100% connected at n=200" | C12: that was a lucky draw. The exhaustive census gives 2307/2313 = 0.9974 at 96³, and only 64 of 100 random draws of size 200 contain no multi-component volume. |
| That the blindness ratio is a measurement | C6: it is an algebraic identity, 1−accuracy = m/N exactly, because FP ≡ 0. The ratio *between* the two losses is measured; the identity is proved. |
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
  and its *consequences* are measured at 32³ over 24 arms (C19). It is demonstrated on one
  descriptor suite shape (reduce-then-describe); a suite that measured before reducing would not
  have the defect and this paper does not claim all suites do. **The remedy we proposed in its
  place was withdrawn (C18)**: its two headline statistics were definitional. What replaces them
  is a component census, which is a detector rather than a measurement.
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
- **L8** No aerodynamic evaluation of anything we generated. This entry used to read "No physics of
  any kind. No CFD was run; no aerodynamic claim is made anywhere", which overstated an absence:
  `sonicFoam` *was* run on this host, over four grids of one whole-aircraft geometry (C25, and the
  manuscript's Limitations item), so solver calls are present in the paper. What is absent is any
  aerodynamic *result*: no generated shape was scored, the ladder's geometry is a substitute whose
  mesh failed `checkMesh` on every grid, and its magnitudes are an indication rather than values.
  The honest statement is the narrower one, and it is the one the manuscript makes.
- **L9** Novelty exposure: the thesis-as-observation is 2019 prior art (`behandish2019topological`
  and five others, all cited and conceded); the instrument findings are what we defend.
- **L10** Our own proposed remedy is gameable, and we now know by how much. The joint scalar drops
  a repeater from 1.000 to 0.008 (C16). The pair rejects seven of nine constructed attackers (C17),
  and the survivor is named: 128 distinct, connected, novel solid ellipsoids pass both arms. The
  pair is therefore **necessary, not sufficient**, and the paper says so in the abstract, the
  limitations, and the conclusion. Not closed: the scalar has not been validated inside an archive
  search; the honest yield floor is only 1.17× above the cut (not the retracted 61×); the novelty
  arm remains a threshold on a fraction, so at the shipped 0.1 up to 12 of 128 samples could be
  verbatim held-out geometry and still pass (reviewer 3's blend sweep is what moved the cut from
  0.5, where 48% blends passed); and the structure floor that would catch the ellipsoid rejects all
  18 honest arms, so it is reported as a diagnostic and refused as a gate.
- **L11** Four statistics in this paper were first reported as findings and later traced to their
  own algebra: the blindness "ratio" (C6), the descriptor response rate and the descriptor severity
  correlation (C18), and the n_comp correlation. Each is now stated with its algebra and a test
  that would fail if the algebra changed. The general lesson — a number that a construction forces
  cannot be evidence of that construction — is the paper's own methodological contribution to
  itself, and it is uncomfortable that all four were found by reviewers or self-checking rather
  than by the tests that existed when they were written.
- **L12** The mechanism section (Figure 5, §6.9) rests on a loss-level argument: the per-voxel BCE
  has an exactly diagonal Hessian, so its minimiser is an independent-Bernoulli field, which is
  not connected at any temperature. This explains *why* a factorised model cannot produce
  connected geometry, but it is an argument about the objective and it was not tested by training
  a non-factorised model, which would be the direct experiment.
