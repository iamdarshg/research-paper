# Independent audit — C12, C14, C15, C16, C17, C19, C20, C22, C24, C25

**Scope.** Ten claim rows in `CLAIMS_EVIDENCE_MATRIX.md`, re-verified against the
artefact each row names, by recomputing every quoted number from the raw file rather
than by checking that the number appears somewhere. An earlier delegated attempt at this
audit died before writing its report; this one was done directly.

**Method.** Read each artefact, recompute the statistic the row claims, then compare to
the row and to `manuscript/main.tex`. Where the row quote a *range*, recompute both ends
and the mean separately. Where a row quotes a *count*, enumerate the population it
counts rather than reading the `summary` field alone. Where a row quotes one number from
a per-arm table, ask whether that number is an aggregate or a single cell.

**Result.** 6 rows verified clean, 4 rows contained defects, 1 of those 4 had three
independent defects. All defects are fixed in both the matrix and the manuscript, and a
new build gate (`P22` in `gd/verify_numbers.py`) recomputes all four classes from the
artefacts so they cannot silently return.

| Claim | Verdict | Notes |
|---|---|---|
| C12 | clean | Every number recomputes; the file's own caveat about 96³ vs 32³ is correct and load-bearing |
| C14 | clean | 24 arms, 3,005 samples; shipped = post-reduction identical 11/11 and pre-reduction moved 9/9 |
| C15 | **defect** | "worst half" column held the max of six per-arm *means*; true worst half is +0.055/+0.031 |
| C16 | clean | Every number on `topo_yield` recomputes, including the constant arm's 0.0078 at two widths |
| C17 | **defect** | Counts stale by two revisions: 6/4/5/one survivor → 9/6/7/two survivors |
| C19 | **defect ×3** | Headline was one cell; "trend" crossed arms; bbox-fill range was the mean |
| C20 | clean | Both controls present; metrics identical to the last bit; permutation witness exact |
| C22 | **defect** | "lift never passes" true only of the ill-posed criterion; Reynolds refutation was clamp-limited |
| C24 | clean | 60 samples, every fraction recomputes; the "wrong reason" note is correct |
| C25 | clean | Reference length, Re, both spreads, residual grouping all recompute |

---

## C12 — clean

`data/corpus96_census.json`: `res 96`, `n 2313`, `frac_single 0.9974059662775616`,
`ncomp_mean 1.0025940337224384`, `ncomp_max 2`, `n_multi_component 6`, histogram
`{1: 2307, 2: 6}`, `occ_mean 0.012996713349046904`, `voxels_mean 11498.660181582361`.

Recomputed independently at 32³ from `data/_ncomp32_audit.npy`: 2,313 shapes,
histogram `{1: 2313}`, max 1. So every shape is single-component after block-max
pooling, which is consistent with pooling only being able to *merge* components. The
artefact's note says exactly this, and the direction is the right one: 32³ cannot
manufacture a second component, so 32³ = 1.000 is an upper bound on connectivity and
the 96³ figure is the conservative one.

## C14 — clean

`data/descriptor_ablation.json` structure is `{"arms": {n_arrays: 24, n_samples: 3005,
shipped: {...}, no_reduction: {...}}, "synthetic": {...}, ...}`. Note `arms` mixes two
ints with two sub-dicts, so iterating `arms.values()` generically raises
`AttributeError: 'int' object has no attribute 'get'`.

Per-descriptor `(frac_identical, mean_abs_delta)`, shipped vs no-reduction build:

- **Post-reduction (11 descriptors)**: shipped is 1.000/0.0000 on all eleven; the
  no-reduction build moves all eleven (0.430–0.914 identical, deltas up to 6.144).
- **Pre-reduction (9 descriptors)**: identical between builds by construction, and both
  show the same movement (0.427–0.826 identical).

That is exactly the claim: the reduction manufactures invariance in the eleven
structural descriptors and does not touch the nine pre-reduction ones. The matrix's C7
magnitudes (rotor radius 1.04/15.95, arm width 6.14/134.2, arm count 0.58/11, solidity
0.068/1.90, symmetry 0.023/0.75) reproduce from the `no_reduction` arm, confirming those
numbers came from this ablation rather than from `descriptor_invariance_audit`.

## C15 — defect (column label, value understated 1.9× / 6×)

`data/thr_heldout.json`: `res 32`, `seed 0`, `nsamp 128`, `n_half 415/416`, 81-point
threshold grid, `corpus_occ 0.02997542288329197`.

Per-arm summary over six widths:

| arm | in-sample mean | held-out mean | optimism mean | worst arm mean | worst single half |
|---|---|---|---|---|---|
| recon | 0.715404 | 0.711181 | +0.004223 | +0.028913 | **+0.055422** |
| gauss | 0.680310 | 0.680511 | −0.000202 | +0.004842 | **+0.031250** |

**The defect.** The matrix column was headed "optimism (worst half)" and gave
+0.029/+0.005. Those are `max(summary[arm]["optimism"]["values"])` — the maximum of six
per-arm *half-averaged* means. Recomputing `frac_single_in − frac_single_ho` for each of
the 12 (arm, half) cells gives extremes of +0.055422 at k=64 half A and +0.031250 at
k=64 half B. Because each arm mean averages the A and B directions, and those carry
opposite-signed selection errors, averaging cancels part of the optimism. So the
published figure was not wrong arithmetic — it was a different quantity under a label
that claimed the other one.

**Fix.** Both columns published. The manuscript now says the worst arm mean is
+0.029/+0.005 and the worst single half is +0.055/+0.031, and notes the averaging
cancels. The qualitative conclusion survives: even +0.055 is an order of magnitude below
the 0.361 deficit the control reports.

## C16 — clean

`data/topo_yield.json`, `summary` per arm:

- `gauss`: yield `[0.586, 0.531, 0.578, 0.547, 0.477, 0.492]`, `frac_single` identical
  to it, `distinct_frac [0.922, 0.930, 0.984, 0.977, 0.984, 0.984]`, mean 0.535.
- `mean` (constant arm): yield `[0.0078, 0.0078, 0, 0, 0, 0]`, `frac_single
  [1, 1, 0, 0, 0, 0]`, `distinct_frac` flat at 0.0078, mean 0.0026.
- `raw` mean 0.376, `white` mean 0.423.

`invariants`: `n_checked 24, n_ok 24`, each row asserting the four inequalities
(yield ≤ frac_single ≤ 1, yield ≤ distinct ≤ 1). Every number recomputes.

One detail worth recording because it is easy to misread: the constant arm's yield is
0.0078 at **two** widths (k=2 and k=4), not one, and its `frac_single` is 1.0 at both.
So the joint scalar is doing the rejecting there exactly as the claim says, and the
single 1/128 distinct sample never survives the conjunction.

## C17 — defect (counts stale by two revisions)

`data/topo_gate.json` `summary`:

```
n_attackers 9            attackers_rejected_by_topo_yield 2
attackers_rejected_by_novelty 6    attackers_rejected_by_pair 7
attackers_rejected_by_structure 5  attackers_rejected_by_all_three 9
attackers_surviving_all_three []   n_honest 18
honest_rejected_by_pair 0          honest_yield_min/max 0.1171875/0.5859375
```

The matrix said **six** emitters, novelty rejecting 4, pair rejecting 5, exactly one
survivor (`ellipsoid_solid128`). Enumerating the non-arm emitters:

| attacker | yield | pair rejects | note |
|---|---|---|---|
| memorise_val128 | 1.000 | yes | novelty 1.000 |
| memorise_train128 | 1.000 | yes | novelty on train column |
| repeat_one128 | 0.008 | yes | |
| scatter_novel_fragmented | 0.000 | yes | |
| **ellipsoid_solid128** | 1.000 | **no** | nn-val IoU 0.316 |
| **ellipsoid_volmatched128** | 1.000 | **no** | nn-val IoU 0.318, volume match to 0.03% |
| blend_memo64_ell64 | 1.000 | yes | novelty 0.500 |
| blend_memo62_ell66 | 1.000 | yes | novelty 0.484 |
| blend_memo63_ell65 | 1.000 | yes | novelty 0.492 |

Nine attackers, pair rejects seven, **two** survivors. So three counts were wrong and the
survivor set was a proper subset of the real one. The qualitative conclusion is unchanged
— the pair is necessary, not sufficient, and a solid ellipsoid survives both arms — but
the row was describing an earlier revision of its own artefact.

**Counting trap.** The file has 37 emitters: 28 `arm_*` (the honest population), 9
attackers, and 4 `camo_thick*` camouflage populations reported separately under
`summary.camouflage`. The camouflage rows also carry `rejected_by_pair: false`, so a
naive "all non-arm emitters that survive" filter returns **six** survivors, not two. The
new pin excludes the `camo_` prefix explicitly and asserts both populations' sizes.

## C19 — defect ×3 (one cell quoted as the population, twice)

`data/topo_stats.json`. `projection_verdict` holds five scalars,
`projection_deletion.per_arm` holds the 12-arm table. Per-arm span vs mean:

| quantity | min | max | mean |
|---|---|---|---|
| `frac_with_ge1_substantial` | 0.0336 | 0.3359 | 0.2113 |
| `mean_deleted_frac` | 0.0144 | 0.1214 | 0.0619 |
| `second_component_median_bbox_fill` | 0.6151 | 1.0000 | 0.7331 |
| `second_component_median_roundness` | 0.5000 | 0.8333 | 0.7045 |

**Defect 1 — the headline was one cell.** The row said a substantial component is
deleted in 33.6% of samples, presented as the population figure. `0.3359375` is exactly
`86/256` = `res32_k16_s0_white`. `projection_verdict` carries that same number because
it was read from that cell; there is no aggregate anywhere in the file. Population mean
across the 12 arms is 21.1%.

**Defect 2 — the "trend" crossed arms.** "3.4% at k=2 rising to 33.6% at k=16" pairs
`gauss`-k2 with `white`-k16. Within either sampler the sequence is not monotone, and
after k=16 the values are 0.320/0.331 (k=32) and 0.192/0.320 (k=64). The monotone
progression is withdrawn.

**Defect 3 — the range was the mean.** "bbox fill 0.67–0.71" is not a range in the
artefact; 0.7331 is `deleted_component_disc_likeness`, the mean. Per-arm medians
actually span 0.615–1.000. A reader checking 0.67–0.71 against the file would find no
cell there.

Surviving claim: projection deletes part-sized mass in a large minority of samples (mean
21.1%, up to a third per arm), at a mean 6.2% of object volume; deleted components are
compact and at the upper end disc-like; and `descriptor_suite_can_test_this: false`
remains the load-bearing field.

## C20 — clean

`data/arrangement_witness.json`. `checks` confirms both controls are present
(`control_counts_differ_for_a_different_volume: true`,
`control_accuracy_also_differs: true`), so the battery is not trivially dead.

- Exchange witness: two volumes, counts `{tp 3840, fp 1, fn 0, tn 28927}` (sum 32768),
  `ncomp` 1 vs 2, every metric identical: accuracy 0.999969482421875, IoU
  0.9997396511325176 vs 0.99973965113251, Dice/precision 0.9998698086186695, recall 1.0,
  specificity 0.9999654314159292, balanced accuracy 0.9999827157079646.
- Permutation witness: 644 voxels; scattered (506 components) and slab (1 component)
  both give `{tp 0, fp 644, fn 644, tn 31480}`, accuracy 0.960693359375, IoU 0.0,
  Dice 0.0, `every_metric_bit_identical: true`.

This is the strong form: the metrics see the multiset, not the arrangement.

## C22 — defect (criterion conflation, and a refutation narrower than claimed)

`data/gate_g7_sonicfoam.json` carries **two** gradings and the prose quoted the wrong
one:

- `as_graded`: `cd_within_5pct 2`, `cl_within_5pct 0`, `both_within_5pct 0`, `n 16`.
- `well_posed_gate`: `cd_pass 2` (both at M=0.30, errors 1.58% and 0.25%) and
  **`cl_abs_pass 2`** (both at M=0.30, |ΔCl| 0.0544 and 0.0443 against a 0.05 tolerance).

Recomputed over the 8 matched rows: drag-only passes 2; joint 5%-on-both passes 0;
well-posed pair (drag relative, lift absolute) passes 1. Over all 16 rows the joint
count is also 0, and lift-absolute passes 2.

**Defect.** The prose said "2 of 8 rows pass ... the lift coefficient never does". Lift
never passes the *relative* criterion — which this paper argues is ill-posed because
lift is 2% of drag — and does pass the absolute criterion at M=0.30. So the sentence was
true only of the grading the paper rejects.

**Second defect, in the same section.** The Reynolds refutation reads as a clean kill.
`data/gate_g7_equal_re.json` shows all three rows carry `re_clamped: true` with achieved
`re_turbulent` ≈ 277 against a requested 100,000. What was held fixed is the clamped
value, three orders below the request, so the test refutes a version of the hypothesis
rather than the hypothesis. Now disclosed in the manuscript.

**Third finding, new.** `data/gate_g7_bias.json` fits `ln r = 1.5831 − 5.5809 M`
(R² 0.9751). Two consequences the manuscript had not drawn:

1. The fit crosses `r = 1` at `M* = 1.5831/5.5809 = 0.2837`, and M=0.30 is the only
   ladder point near it. **All** passes sit there. So the agreement is where the two
   solvers' errors cancel, not where they agree.
2. The fit and the pass count are mutually inconsistent. Evaluated at the ladder, the
   model gives 3.68/2.79/1.60/0.91, predicting an 8.7% error at M=0.30 — outside the
   gate — while the observed errors there are 1.6% and 0.3%. Log-space residuals
   (+0.093, −0.065, −0.104, +0.075) alternate sign: an S-shaped misfit, not scatter.
   Dropping either endpoint moves M* to 0.251 or 0.289.

Both are now in the manuscript. The bias itself is measured and survives; its functional
form is a four-point fit and is labelled as such.

## C24 — clean

`data/gate_g1_seventy_rule.json`: `n 60`, before 0.3167, after 0.0000,
`dominant_check_pass_frac_after 0.75`, `frac_samples_single_component_after 0.0`,
`min_dominant_fraction_after 0.1895`, `dominant_rule_is_satisfiable_by_fragmented_population
true`, `composite_gate_rejects_them true`.

The `why_composite_rejects` note is the honest part and recomputes: the debris sample
passes the dominant-component rule in 75% of cases and fails on planform sparsity and the
other geometric bounds — "the gate rejects the debris loudly and for the wrong reason".
`min_dominant_fraction_after_note` explains that the 25% mass budget disconnects the body
itself in some shapes, so 0.75 is a **lower** bound on the blindness.

## C25 — clean

`data/gate_g7_simplefoam.json`. Reference length 378.9270, Re 100,000 realised at every
Mach in 0.05–0.50 and constant across the ladder; drag range 3.0% at grid 16 over a
10-fold Mach span and 5.1% at grid 24 over a 4-fold span; 11 of 14 rows share a
normalised residual; every shared group sits at a power-of-two velocity ratio and no
unshared pair does; widest shared group (0.05/0.10/0.20/0.40) has Cd spread 7.39e−09.

Mechanism confirmed in source: `_compute_dynamic_viscosity` in `run_internal_benchmark.py`
returns `rho*U*L/Re`, so `nu = U*L/Re` tracks freestream speed, and `simpleFoam` is
incompressible — Mach cannot enter the problem. Flatness is correct behaviour, and the
power-of-two residual grouping is evidence *for* the mechanism, since multiplying a
binary float by two is exact.

---

## What this audit did not establish

- The slit heuristic in C24 remains the weakest link: the corruption is placed at the
  narrowest cross-section, so it is a worst case, not a typical one. That is disclosed
  in the limitations register and was not re-measured here.
- "Deleted parts are rotors" remains `[conjecture]`. Bbox fill and roundness are
  consistent with discs and nothing more; no correspondence to a named part exists.
- `gate_g7_sonicfoam.json`'s own `verdict` string still says the failure has two
  separable reasons including "a constant LBM step budget that under-resolves the
  low-Mach cases". `data/gate_g7_convergence_reopened.json` refutes that
  (`n_under_converged: 0`, errors 1.26% and 0.23%). **The stale verdict string is in the
  artefact and should be regenerated**; the manuscript no longer makes the claim.
- C14's control (`gd/desc_control_sample.py`) probes 7 fragmented samples, of which 6
  qualify; the shipped build shows 0 of 11 structural descriptors moving while the
  no-reduction build moves all 11. That is a sample, not a census of all 3,005.

## Regression guard

`gd/verify_numbers.py` predicate **P22** recomputes all four defect classes from the
artefacts at every build:

- P22a: the G7 pass set per criterion (2 / 0 / 1), that every pass sits at M=0.30, and
  that the string "never does" is not on the page.
- P22b: the C19 per-arm spans and means, that the artefact's disc-likeness equals the arm
  mean, and that neither "0.67--0.71" nor the withdrawn progression reappears.
- P22c: the worst-half extremes recomputed from `rows[].halves`, that they exceed the
  arm means, and that both figures are quoted under distinguishable names.
- P22d: the C17 counts, the two-survivor set (excluding the four camouflage emitters),
  and the three sentence fragments.

Mutation-tested four ways — restoring the lift claim, quoting 33.6% as an aggregate,
quoting the bbox mean as a range, and swapping the worst half for the arm mean — all
four are caught.