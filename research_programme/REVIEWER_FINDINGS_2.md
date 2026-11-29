# Independent adversarial review, round 2

**Reviewer.** `reviewer2`. Not an implementer of this work.
**Baseline reviewed.** Branch `research/identifiability-gap`. I began at `3a139cc` and finished at `f58f5ea`
(the tree moved under me mid-review: `d76f989` added `gd/desc_topo.py`, a new §6.5 subsection and
`data/desc_topo.json`; `f58f5ea` added scratch-file hygiene). **All findings below were re-checked against
the current `f58f5ea` source and artefacts unless a finding says otherwise.**
**Scratch.** Everything I ran lives in `research_programme/tmp_rev2/` (`r02`–`r39`). No tracked file was modified.

---

## Verdict

The theoretical core is sound and I could not break it: Proposition 1 is true, its constructive witness
checks out under my own independent `scipy.ndimage` code, and the strong form of the proposition
(identical predictions up to a permutation of voxel positions) is in fact *truer* than the shipped witness
demonstrates. The descriptor-blindness-by-construction result also survives, and its source-level ablation
genuinely recompiles the shipped function rather than an imitation.

What does not survive is a cluster of load-bearing empirical claims as *written*. The headline
"blindness identity" is not a measurement — it is an algebraic consequence of constructing the corruption
as a strict subset of the ground truth (I measured FP = 0 at every width and both resolutions), and the
only reason it reads 0.996 instead of 1.000 is that [`gd/sec_blind_res.py`](research_programme/gd/sec_blind_res.py)
multiplies an n=831 volume ratio by an n=96 occupancy. Table 3 is therefore internally inconsistent: it prints
an n=96 accuracy beside a 4.03e-4 loss that belongs to the n=831 cohort. Two sentences in the results are
simply false as written (the "worst of the six census widths (0.728)" comparison, and the inverted
worst/best at line 475). The joint gate is defeatable by an emitter that memorises exactly half its output
(the test is `> 0.5`) and by 128 distinct random ellipsoids that contain no aircraft at all. And the
manuscript's newest section — the topology-aware descriptor suite presented as "the fix is measurable" —
rests on a 100% response rate that a one-line `n_comp > 1` threshold reproduces exactly, which is precisely
the "fixed-threshold detector" the section says that number would defeat.

Individually most of these are fixable in a revision. Collectively they mean the paper as it stands
overstates what was measured in exactly the places it claims to be most rigorous about measurement, and a
strong-venue reviewer who checks the arithmetic will find that contradiction before they find the proof.

---

## Summary table

| ID | Severity | One-line claim | Status |
|---|---|---|---|
| F1 | CRITICAL | The blindness "identity" (0.996 / 1.000) is an algebraic tautology of the slit construction, not a measurement; every slit leaves FP = 0, so 1−accuracy ≡ m/N | Verified by independent recomputation |
| F2 | CRITICAL | Table 3 (blindness scaling) mixes two populations: n=96 accuracy beside an n=831-derived loss; the 0.996 ratio is an n=831 volume ratio × an n=96 occupancy | Verified; reproducible to the last printed digit |
| F3 | CRITICAL | The new "topology-aware suite" §6.5 evidence is tautological: its 100% response rate is reproduced exactly by a one-line `n_comp>1` threshold, and its 0.96 entropy correlation reproduces at 0.91 on random synthetic blobs | Verified by construction + synthetic control |
| F4 | MAJOR | The joint gate is defeatable: 128 distinct random ellipsoids pass both arms, and an emitter memorising exactly 50% of held-out shapes passes the novelty arm | Verified by executing the gate logic |
| F5 | MAJOR | main.tex:979–981 is false: "the largest oracle value (0.611) is still below the worst of the six census widths (0.728)" — the worst census width is 0.516 | Verified against `connectivity_all3.json` |
| F6 | MAJOR | The oracle's headline "0.570 ± 0.077" is a between-configuration spread presented as a standard error; ICC = 0.72, and the cluster-level CI is 4.6× wider than the naive one | Verified by variance decomposition |
| F7 | MAJOR | Five rank correlations at n=6 are reported with no multiplicity statement; the headline oracle p = 0.042 does not survive Bonferroni (α = 0.010) | Verified by recomputation |
| F8 | MAJOR | `data/census48.json` and `data/blindness_full.json` have no committed producer script; no deleted generator exists in any commit | Verified by `git log --diff-filter=D` |
| F9 | MAJOR | `gd/connectivity.py:146-149` bypasses the resolution guard in `gd/splits.py`, re-implementing the exact silent-fallback hazard the guard exists to prevent | Verified by source read |
| F10 | MAJOR | The gate's corpus row is hard-coded to `topo_yield=1.0` with the note "no two are identical", but 2 of 831 held-out shapes are byte-identical (measured 0.9976) | Verified by independent measurement |
| F11 | MAJOR | main.tex:279 asserts the corpus is "1.000 at 96³ (raw files, n=200, max c = 1)", contradicted 140 lines later by 2307/2313 = 99.74%; no artefact records an n=200 census | Verified; n=200 sample is a convenience draw (P≈0.59) |
| F12 | MAJOR | "61× separation" for the yield cut holds only over the 6 s0 arms; the full 18-arm census contains an honest arm at 0.117, i.e. 1.17× above the cut | Verified against `topo_yield.json` |
| F13 | MINOR | main.tex:475 inverts worst and best ("worst … 0.904; best … 0.337") | Verified |
| F14 | MINOR | main.tex:514–515 mixes two artefacts: endpoints 0.626/0.515 from `oracle_ci.json`, ρ = −0.83/p = 0.042 from `connectivity_all3.json` (whose own ρ is −1.00) | Verified |
| F15 | MINOR | "ten of the eleven move" has no support; `descriptor_ablation.json` reports 11/11 moved in all three settings | Verified |
| F16 | MINOR | The descriptor-ablation guard checks the *text* of the reduction block, not the invariance; a semantic re-widening passes unnoticed | Verified by perturbing a scratch copy |
| F17 | MINOR | §6.8's "oracle pooled 0.358 at 48³ vs 0.559 at 32³" compares a single-draw census against a different 32³ aggregation | Verified |
| F18 | MINOR | The arrangement witness is weaker than the proposition it advertises; the proposition's strong form needs a permutation, which the witness does not contain | Verified; proposition itself survives |
| F19 | MINOR | Discussion (line 1099) still says projection "achieves the same guarantee at 1–2% volume cost", contradicting §6.5's own "0–2% … up to 29%" | Verified |
| F20 | MINOR | Test suite is 81 tests, not the 71 stated in the brief; it also fails to collect from the repo root without `PYTHONPATH` | Verified |

---

## F1 — CRITICAL: the blindness "identity" is a tautology of the construction, not a measurement

**What the paper claims.** Abstract and §6.3: the per-voxel accuracy loss equals the removed cell fraction
for a one-voxel slit, "measured as a ratio of 0.996 at 32³ and 1.000 at 48³ — an identity to within four
parts in a thousand", with the remaining deviation attributed to "the discretisation error in which cells
count as removed" (main.tex:619–620).

**What I did.** Wrote an independent reimplementation of the slitting operator (not importing
`gd/blindness.py`) that additionally counts false positives:

```
python research_programme/tmp_rev2/r02_recompute_blindness.py
```

**Evidence — 32³, n=96 (N = 32768, clean occupancy 0.03009478):**

| width | removed m | m/N | 1 − accuracy | ratio | FP |
|---|---|---|---|---|---|
| 1 | 1320 | 0.000419617 | 0.000419617 | 1.0000 | 0 |
| 2 | 2964 | 0.000942230 | 0.000942230 | 1.0000 | 0 |
| 3 | 6314 | 0.002007167 | 0.002007167 | 1.0000 | 0 |
| 5 | 16370 | 0.005203883 | 0.005203883 | 1.0000 | 0 |
| 8 | 37581 | 0.011946678 | 0.011946678 | 1.0000 | 0 |
| 10 | 55016 | 0.017489115 | 0.017489115 | 1.0000 | 0 |

**48³, n=347 (N = 110592, occupancy 0.01777017):** identical picture — w1 removes 3949 cells,
m/N = 1−accuracy = 0.000102904, ratio 1.0000, FP = 0; and so on through w10 = 180365 / 0.004700013.

**The mechanism.** The corrupted volume is obtained by *setting cells to False*. It is therefore a strict
subset of the ground truth. Whenever prediction ⊆ target: TP = |pred|, **FP = 0**, FN = |gt| − |pred|,
TN = N − |gt|. So

    1 − accuracy = FN/N = (|gt| − |pred|)/N = m/N

exactly, for every width, every shape, every resolution, with no discretisation error at all. The identity
is not an empirical regularity that could have come out otherwise; it is forced by the definition of the
corruption operator. The per-shape mean of (1 − rᵢ/N) also equals the global (1 − vol)·occ because
Σrᵢ/(nN) = (1−vol)·occ, which is why the same number appears whether computed per-shape or globally.

**Why it matters.** The paper's framing is that a *prediction* was *confirmed* to four parts in a thousand,
and it offers a physical explanation for the residual. Both are wrong: there is no residual to explain
(the true ratio is exactly 1.000), and the "measurement" cannot fail. The substantive point — that accuracy
charges a deletion only its volume fraction, so a topologically total failure is a 0.04% accuracy event —
is **true and worth making**. It is an argument about weighting, not a measurement result, and it should be
presented as one.

**Required fix.** Delete the "identity to within four parts in a thousand" language and the discretisation
explanation. State the algebraic identity with its one-line proof (FP = 0 ⟹ 1−accuracy = m/N), present the
table as a *verification that the implementation does what the definition says*, and keep the
volume-weighting argument as the substantive claim. Alternatively, construct a corruption that also
produces false positives (e.g. a slit in the *prediction* rather than the target) to make the ratio a real
empirical quantity.

---

## F2 — CRITICAL: Table 3 mixes two populations; the 0.996 ratio is an artefact of that mix

**What the paper claims.** Table 3 (`tab:blind_res`, main.tex:641–659) reports, for 32³: held-out shapes
**96**, per-voxel accuracy **0.999580**, IoU **0.9869**, volume retained **0.9861**, removed cell fraction
**4.05e-4**, accuracy loss **4.03e-4**, loss÷(m/N) = **1.00**, signal÷cost **2.5e3**.

**What I did.** Traced which artefact each number comes from, then reproduced the arithmetic.

```
python research_programme/tmp_rev2/r03_which_n.py
python research_programme/tmp_rev2/r19_ratio996.py
```

**Evidence.**
- `data/blindness.json` is the **n = 96** artefact: w1 `voxel_accuracy` 0.9995803833007812,
  `volume_ratio` 0.9860568289848949, clean occupancy 0.03009478. The accuracy 0.999580 and volume 0.9861
  in Table 3 are **from this file**.
- `data/blindness_full.json` is the **n = 831** artefact: w1 `acc` 0.9995968815221683, `vol` 0.9865517,
  `acc_loss` 0.00040311847783169874, and `(1−vol)·0.02997542 = 4.031185e-4`. The **4.03e-4** in Table 3
  is from **this** file.
- `gd/sec_blind_res.py:83` reads `b32 = blindness_full.json["1"]` (n=831), but line 89–95 calls
  `pack(b32, 32, 0.03009478251139323, "vol", "acc")` — passing the **n=96 occupancy as a hard-coded
  literal** while the row itself is n=831.
- Reproduced both branches: with the n=96 occupancy the script prints removed fraction 4.05e-4 and ratio
  **0.996034** (exactly the paper's 0.996); with the *matching* n=831 occupancy 0.02997542288 it prints
  removed fraction 4.031185e-4 and ratio **1.000000**. The 48³ column (occupancy and row from the same
  file) prints 1.000000. `blindness.json` alone also gives 1.000000.
- The TABLE string in `sec_blind_res.py` (lines 62, 65, 69, 72) contains literal text
  (`96`, `347`, `0.999580`, `0.999897`, `0.9869`, `0.9940`, `0.9861`, `0.9942`, `2.5e3`, `9.7e3`) with no
  substitution placeholders, so the 32³ row is hand-typed from the n=96 file while the 4.05e-4/4.03e-4/0.996
  cells are computed from the n=831 file.

**Why it matters.** Two defects in one table. (i) It is internally inconsistent — 0.999580 (n=96) sits
directly beside 4.03e-4 (n=831) in the same row, and no single cohort produces both. (ii) The paper's
explanation of the 0.996 residual is wrong; the residual exists *because of* the mix. A reviewer
recomputing Table 3 from the committed files will get 4.03e-4 for the removed fraction (not 4.05e-4) and
1.000 for the ratio (not 0.996), and will find that neither matches the printed row.

**Required fix.** Rebuild Table 3 from a single declared cohort. Pick one (n=831 is the better choice and
matches `gb/blindness_full.json` and Table 4's caption), regenerate every cell through placeholders rather
than literals, and either drop the 96-shape figure or report it as a separate labelled robustness row.
Add `res` and `n` keys to `blindness_full.json` so the population is recoverable from the artefact.

*Related:* `data/blindness_full.json` has only 6 width keys (1,2,3,5,8,10) while `gd/blindness.py:150`
iterates 8 widths (including 4 and 6), and it carries no `res`/`n` metadata at all. It was produced by
something other than the committed script.

---

## F3 — CRITICAL: the new topology-aware suite's headline evidence is tautological

**What the paper claims** (new §6.5, main.tex:897–936). The replacement descriptor suite "moves in 100% of
cases" on the 1722 samples where projection removed something, "which is the number a constant vector or a
fixed-threshold detector would fail". Its shift in component-size entropy correlates with deleted mass at
"0.96", versus 0.27 for plain component count and 0.35 for bounding-box fill, establishing that the suite is
"a measurement rather than a detector".

**What I did.** Three tests, all in scratch: read the partition logic; built the trivial detector; ran the
suite on synthetic non-aircraft volumes.

```
python research_programme/tmp_rev2/r37_topo_tautology.py
python research_programme/tmp_rev2/r38_synthetic_topo.py
python research_programme/tmp_rev2/r39_trivial_detector.py
```

**Evidence 1 — the partition and the suite are the same predicate.** `gd/desc_topo.py:222` defines the
"removed something" cell as `n_x > 1`. `TOPO_NAMES` contains `satellite_mass`, `satellite_frac`,
`largest_frac`, `second_frac`, `n_satellite`, `n_substantial`, `n_comp`, and `comp_entropy`. Every one of
the first seven is zero-or-constant on a single-component volume and non-zero otherwise, and projection
sets them all to their single-component values. `comp_entropy` goes to 0 for any multi-component input.
So on `n_x > 1` **at least** `n_comp` and `satellite_mass` necessarily differ — the response rate cannot
be anything other than 1.000. Confirmed empirically that only `label_fill` is a non-definitional mover, and
it moves in just **613 / 1722 = 0.356** of removal cases.

**Evidence 2 — the trivial detector scores identically.** I implemented the "fixed-threshold detector"
the paper names as the thing that would fail:

```
detector(x) = (n_comp(x) > 1)          # one line, no descriptors
```

| cell | n | detector "moves" | suite "moves" |
|---|---|---|---|
| projection is identity | 1350 | 0.0000 | 0.0000 |
| projection removed something | 1722 | **1.0000** | **1.0000** |

The two are indistinguishable on the statistic the section offers as its primary evidence.

**Evidence 3 — the 0.96 correlation is a property of two formulas.** On 600 synthetic volumes of random
non-overlapping cubes (no aircraft, no VAE, no training, no corpus):

```
moved-when-identity rate  0.0000      (paper: 0.000)
moved-when-removed rate   1.0000      (paper: 1.000)
corr(deleted, entropy)    0.9080      (paper: 0.96)
corr(deleted, n_comp)     0.6329      (paper: 0.27)
corr(deleted, label_fill) 0.0140      (paper: 0.35)
```

Analytically: for a two-component volume with mass fractions p and 1−p, `deleted_frac = p` and
`entropy_shift = H(p) = −(p ln p + (1−p) ln(1−p))`. Both are monotone functions of the same scalar p, so
their correlation over any spread of p is ≈ 0.95. I measured corr = 0.9465 over uniform p ∈ (0, 0.5) and
0.9481 over lognormal p — i.e. the 0.96 is arithmetic, not evidence about the corpus.

**Why it matters.** The section is presented as the paper's constructive answer to its own negative result,
and its evidence does not discriminate between the proposed suite and a one-line threshold. The three-way
correlation comparison does show something real — that component *count* saturates while entropy keeps
tracking severity — but that is a statement about which summary statistic to report, not a validation of a
suite. The section's own "we would have overstated this section had we reported the separation and omitted
the correlations" is exactly what happened: both the separation and the correlation are reproduced by a
trivial construction.

**Required fix.** Replace the response-rate evidence with a test the trivial detector fails. Candidates:
(a) discriminative power against a *severity-preserving* null — e.g. can the suite separate two
fragmentations with the same `n_comp` but different deleted mass (which `n_comp` cannot); (b) evaluate on
volumes where projection is *not* the operation being scored, so the suite is not asked to detect its own
input transformation; (c) report a ROC/AUC against the shipped suite on a labelled set of
fragmentation severities. Also state plainly that `deleted_frac` and `entropy_shift` are both functions of
the component-size distribution, so their correlation is expected to be high, and justify reporting it as
anything more than a consistency check. If the section cannot be strengthened, cut it: the paper is
stronger without a constructive claim that a one-liner matches.

---

## F4 — MAJOR: the joint gate is defeatable two ways

**What the paper claims.** The pair (topo_yield, nearest-neighbour IoU) "rejects all four attackers and
none of six honest arms" (main.tex §6.6; `gd/topo_gate.py`, `data/topo_gate.json`).

**What I did.** Read the gate, then built attackers against it.

```
python research_programme/tmp_rev2/r07_gate_attacks.py
python research_programme/tmp_rev2/r08_quota_loophole.py
```

**Evidence 1 — 128 random ellipsoids pass.** An emitter that outputs 128 *distinct* single-component solid
ellipsoids, containing no aircraft structure whatsoever:

```
topo_yield = 1.000    frac_single = 1.000    distinct = 1.000
nn_val_iou = 0.1755   frac(nn IoU > 0.95) = 0.000
-> not caught by yield, not caught by novelty
```

The paper's own argument for why connectivity must be paired with diversity is that a constant emitter
scores 1.000 on connectivity. Trivial jitter defeats the diversity arm: the pair accepts an emitter with
no aircraft in it. Note this is not an exotic adversary — "generate a random blob" is the null model any
evaluation statistic should reject.

**Evidence 2 — exactly 50% plagiarism passes.** Because `gd/topo_gate.py` tests
`frac_gt_095 > 0.5` (strict), blending *k* memorised held-out shapes with 128−*k* distinct ellipsoids:

| memorised | frac >0.95 | topo_yield | rejected? |
|---|---|---|---|
| 63 | 0.492 | 1.000 | **no** |
| 64 | 0.500 | 1.000 | **no** (test is `> 0.5`) |
| 65 | 0.508 | 1.000 | yes |

An emitter that reproduces half its training set verbatim passes the published gate. The boundary is not a
knife-edge artefact of my construction; it is the literal comparison operator.

**Why it matters.** Claim 8 is that the pair is a usable evaluation gate. A gate that admits a random-blob
generator and a 50%-plagiarist is not usable as specified, and the paper's four constructed attackers give
a false impression of coverage because all four are caught — they are not a stress test of the gate's
operating point.

**Required fix.** (i) Change the novelty test to `>=` or, better, to a required *minimum* novelty
(frac >0.95 below a threshold rather than "not more than half"). (ii) Add a lower bound on
structure — e.g. require the samples to score within the corpus range on a descriptor that the ellipsoid
null cannot fake (solidity, arm count, or IoU-to-nearest-corpus-shape *above* a floor). (iii) Add the blob
emitter and the 50%-blend as attackers in `gd/topo_gate.py` and report them. Until then, soften claim 8 from
"rejects the attackers" to "rejects the four attackers we constructed", and say that the gate is not
adversary-complete.

**Cleared suspicion.** `YIELD_REPEATER = 0.1` is *not* fitted to the honest band in a way that changes a
verdict: the repeater scores 0.0078 and any cut in (0.008, 0.476) separates the six s0 honest arms. I
report this as a cleared suspicion.

---

## F5 — MAJOR: main.tex:979–981 is false

**What the paper says.** "the largest oracle value anywhere in the grid (0.611) is still below the
*worst* of the six census widths (0.728), and it is achieved at the smallest width where reconstruction is
weakest."

**What I did.** Recomputed the six census-width mean reconstructions from the committed artefacts.

```
python research_programme/tmp_rev2/r21_variance.py
```

**Evidence.** The six 3-seed mean reconstructions are
`[0.7497, 0.5700, 0.5162, 0.5600, 0.8536, 0.6783]` at k = 2, 4, 8, 16, 32, 64. The **worst** is 0.5162
(k = 8), and 0.611 > 0.5162. Across all 18 individual clusters the worst is 0.3369 (k=4, seed 0). The value
0.728 appears only as `connectivity.json` k=64 **seed 0** — a single cluster, and one of the *higher* values.

The sentence is false under every reading of "worst": not the worst of the six widths (0.516), not the worst
cluster (0.337), and 0.728 was never a "census width" value at all. The comparison was presumably meant to
be against the *worst single cluster* (0.337), which would have made the point far more strongly.

`gd/verify_numbers.py` does not catch this because 0.728 does exist in an artefact — the verifier checks
presence, not predicate semantics.

**Required fix.** Rewrite as "below the worst single (width, seed) cluster (0.337)" and re-derive. Add a
semantic assertion to the verifier for comparisons ("A below the minimum of B"), not just string presence.

---

## F6 — MAJOR: "0.570 ± 0.077" is a spread over configurations presented as a standard error

**What the paper claims.** Abstract, Table 7 and §6.2: the oracle reaches "0.57 ± 0.08 single-component
over 432 re-draws across eighteen (width, training-seed) configurations".

**What I did.** One-way random-effects decomposition of `data/oracle_ci.json` (18 cells × 24 draws) and
`data/oracle_ci_48.json` (12 cells × 12 draws).

```
python research_programme/tmp_rev2/r14_oracle_ci.py
```

**Evidence (32³, A_posterior):**

| quantity | value |
|---|---|
| pooled mean over 432 draws | 0.5704 |
| pooled sd | 0.0772 |
| cell-mean sd (n = 18) | 0.0674 |
| within-cell pooled sd | 0.0416 |
| between-cell variance component | 0.004464 (sd 0.0668) |
| ICC | **0.721** |
| cluster-level 95% CI (t, df = 17) | [0.5369, 0.6039] |
| naive draws-as-independent CI | [0.5631, 0.5777] |
| design-effect effective n | **24.6**, not 432 |

48³: pooled 0.3454, sd 0.0693; cell sd 0.0589; within-cell 0.0416; ICC 0.657; cluster CI [0.3079, 0.3828];
effective n 17.5 of 144.

**Why it matters.** §4.6 of the paper explicitly declares "(the latent width *k*, seed) configuration, not
the individual sample" to be the independent unit, and promises to "state plainly where a design cannot
support high-power testing rather than reporting p-values it cannot justify". The reported ± 0.077 then
violates the paper's own declared statistical model: 72% of the variance is between-configuration, so the
interval is 4.6× wider than the naive one at 32³ and 3.3× wider at 48³. As a *predictive spread over
configurations* the number is fine and the qualitative dissociation (0.57 vs 1.000) is untouched — but as
written it reads as the precision of the estimate.

**Required fix.** Label it explicitly as a between-configuration predictive spread (sd of cell means,
0.067 at 32³ / 0.059 at 48³) and report the cluster-level CI alongside it. Remove any implication that 432
draws buy 432 units of precision.

**Secondary point on draw count.** 24 draws per cell (12 at 48³) is thin: the within-cell sd of 0.0416 is
estimated from 17×23 degrees of freedom, which is adequate, but per-cell sd estimates (paper quotes
0.028–0.055) rest on 23 df each and the 48³ cells on 11. That is enough for the pooled claim, thin for the
per-cell extremes quoted. Marked as a limitation, not an error.

---

## F7 — MAJOR: five correlations at n = 6 with no multiplicity statement

**What I did.** Recomputed every reported rank correlation over the six width means.

```
python research_programme/tmp_rev2/r20_correlations.py
```

**Evidence.**

| arm | ρ | p (reported) | survives Bonferroni (α = 0.010)? |
|---|---|---|---|
| oracle (census gauss) | −0.8286 | 0.042 | **no** |
| raw | −0.9429 | 0.00480 | yes |
| white | −0.9429 | 0.00480 | yes |
| recon | +0.1429 | 0.787 | n/a |
| oracle_ci own width means | −1.0000 | ~0 | yes |

Five rank tests are reported, all at n = 6, none with a multiplicity note. The paper's headline "ρ = −0.83,
p = 0.042" — which carries the "oracle declines monotonically with width" claim — does not survive
Bonferroni correction and rests on six points.

**Required fix.** State n = 6 and the number of tests; report Bonferroni or Holm-adjusted p; or drop the
p-values and report the ordering as descriptive. §4.6's own promise is the standard to hold to here.

---

## F8 — MAJOR: two load-bearing artefacts have no committed producer

**What I did.**

```
D:\Git\cmd\git.exe log --all --diff-filter=D --name-only -- 'research_programme/gd/*.py'
grep -r census48 research_programme/
```

**Evidence.** No `gd/*.py` file has ever been deleted in this repository's history. A whole-repo search for
`census48` finds only consumers (`gd/fig_res48.py:31`, `gd/sec_res48.py:5,92`, `gd/tab_res48.py:1,18,31`,
`gd/verify_numbers.py:57`). `data/census48.json` — which produces all six 48³ oracle/recon columns of
Table 7 and the whole of §6.8 — therefore has **no committed generator**. The same is true of
`data/blindness_full.json` (6 width keys against `gd/blindness.py`'s 8, and no `res`/`n` metadata).

**What I did to check the content anyway.** Independently reloaded the 48³ checkpoints, verified their
metadata (`res: 48`, `base: 12`, `dec.net.0.weight` shape `(48,48,3,3,3)`), decoded 128 held-out shapes
through the encoder, and counted components with my own code:

```
python research_programme/tmp_rev2/r27_census48_provenance.py
python research_programme/tmp_rev2/r29_census48_variants.py
```

Mean |Δ| between my recomputation and `census48.json`:

| held-out split used | mean abs deviation from census48 frac_single |
|---|---|
| **48³ split** (`split_val_48.npy`) | **0.0364** |
| 32³ split (`split_val.npy`) | 0.1449 |

Per-cell values are in the same neighbourhood (e.g. k2_s0: census 0.1412, 48-split random subsample 0.1406;
k4_s0: census 0.5677 vs 0.5703). The residual is consistent with a different 128-of-347 subsample or a
different batch/eval-mode detail, not with a resolution leak.

**Conclusion, stated carefully.** I could **not** confirm a 32³ leak into `census48.json`; the evidence
points to it genuinely being a 48³ computation on the 48³ split. But the provenance claim is
**unverifiable from the repository as committed**, because the generator is absent. That is a
reproducibility defect independent of whether the numbers are right, and it is the same class of defect
that produced the original split hazard.

**Required fix.** Commit the script that writes `census48.json` and `blindness_full.json` (even a small
one), add `res`, `n`, `split_file` and `checkpoint_glob` keys to both artefacts, and record the script's
hash in `state.json`.

---

## F9 — MAJOR: `gd/connectivity.py` bypasses the resolution guard it is supposed to use

**What the paper claims** (Reproducibility section): splits are resolution-scoped through
`gd/splits.py`, which "refuses to pair a model with a split from a different grid".

**What I did.** Read the guard, then grepped every split-loading site.

**Evidence.** `research_programme/gd/splits.py:21-44` contains the correct guard:

```python
if not os.path.exists(scoped) and int(res) != 32:
    raise FileNotFoundError(f"no split for res={res}: expected {scoped}. "
        f"The legacy {legacy} belongs to a 32^3 split and would silently mispair the model if reused.")
```

But `research_programme/gd/connectivity.py:146-149` — the module that produced `connectivity_all3.json`
and the recon inputs behind `census48.json` — re-implements the loader locally with the fallback intact and
**no** `res != 32` guard:

```python
def _split(which):
    scoped = os.path.join(DATA, f"split_{which}_{args.res}.npy")
    legacy = os.path.join(DATA, f"split_{which}.npy")
    return np.load(scoped if os.path.exists(scoped) else legacy)
```

`research_programme/gd/grammar.py:448-449` similarly loads `split_train.npy` / `split_val.npy` with legacy
names hard-coded and never resolution-scoped.

**Why it matters.** This is the *same* defect class the programme already recorded and fixed once (the
unqualified `split_train.npy` written at any resolution). For res=48 the scoped files exist so the shipped
48³ run is safe — I verified `split_val_48.npy` (347) ≠ `split_val.npy` (831) and that training use was
correct via `s48.log` ("family split: families=852 train=1966 val=347"). But the safety property the paper
asserts does not hold for the two modules named above, and a future run at a new resolution would silently
reuse the 32³ split. The guard is defeated by duplication, not by a missing file.

**Required fix.** Delete the local `_split` in `connectivity.py` and import `load_split` from `gd/splits.py`;
do the same in `grammar.py`. Add a unit test that calls `connectivity._split` (or the new `load_split`) with
`res=48` after temporarily hiding `split_val_48.npy` and asserts it raises rather than falling back.

---

## F10 — MAJOR: the gate's corpus row is asserted, and its justification is factually wrong

**What the paper/artefact claims.** `data/topo_yield.json` corpus row: `frac_single 1.0`, `topo_yield 1.0`,
with the note *"every held-out corpus shape is single-component and no two are identical, so the corpus
scores 1.000 on both components"*. `gd/topo_gate.py:145` hard-codes the same in code:
`corpus_stat = dict(n=len(Xva), frac_single=1.0, distinct_frac=1.0, topo_yield=1.0)`.

**What I did.** Measured it.

```
python research_programme/tmp_rev2/r23_corpus_yield.py
```

**Evidence.**

```
held-out n=831   single-component=831   frac_single=1.000000
distinct arrays = 829 / 831            distinct_frac=0.997593
duplicate index pairs: [(474, 507), (570, 571)]
distinct single-component = 829        topo_yield=0.997593
```

Two pairs of held-out shapes are byte-identical. The corpus therefore scores **0.9976**, not 1.000, and
the note's assertion "no two are identical" is false.

**Why it matters.** The corpus is the *reference* against which every generator is judged, and its value is
asserted in code rather than computed. The error is small (0.24%) and does not change any verdict, but it is
exactly the kind of hard-coded reference value that silently drifts, and the accompanying justification is
incorrect. It also means the corpus itself would fail a strict "all distinct" novelty check at the same 0.95
threshold the gate applies to generators.

**Required fix.** Compute the corpus row instead of hard-coding it (one `set()` over packed bits), and
either fix the duplicated pairs in the corpus build or report `distinct_frac = 0.9976` honestly. Correct the
note.

---

## F11 — MAJOR: the n=200 corpus claim contradicts the paper's own census

**What the paper says.** main.tex:279: the corpus reference "equals 1.000 at both 96³ (raw files, n=200,
max c = 1) and 32³ (n=831)".

**What I did.** Ran the full 96³ census myself over all 2313 volumes, and separately examined n=200 sampling.

```
python research_programme/tmp_rev2/r16_corpus.py      (~11 min, completed)
python research_programme/tmp_rev2/r17_n200.py
```

**Evidence.**
- Full census reproduces the disclosed artefact **exactly**: 2313 files, frac_single **0.9974059663**, 6
  multi-component shapes, max ncomp 2, occupancy 0.012996713 — identical to `data/corpus96_census.json`.
  The multi-component indices are `[57, 760, 761, 1555, 1721, 1761]`, all with exactly 2 components.
- `cache32.npy` (2313, 32, 32, 32): frac_single **1.0000000000**, 0 multi, max 1. So "at 32³ all 2313 are
  single-component" is **verified**.
- First-200 in sorted name order: frac_single 0.9950, max 2, one multi. Excluding the known bad files:
  1.0000/max 1. Over 100 random n=200 draws, 64 show frac_single 1.000. Expected multi count is
  200 × 6/2313 = 0.52, and P(no multi in 200) = (1 − 6/2313)^200 ≈ 0.59.

**Why it matters.** An n=200 sample with max c = 1 is a routine outcome of a convenient draw, not a corpus
property. The paper itself discloses 2307/2313 = 99.74% at line 420, 140 lines later, and §5's rejection
disclosure would be a much weaker statement if the corpus really had no multi-component shapes. No committed
artefact records an n=200 96³ census. The sentence should not exist in this form.

**Required fix.** Replace with the full-census number and the n=831 32³ number, citing
`data/corpus96_census.json`. Delete the n=200 sample, or report it explicitly as "an early 200-shape sample
that happened to contain no multi-component shape; the full census finds six".

---

## F12 — MAJOR: the "61× separation" holds only over the six s0 arms

**What the paper claims.** The yield cut at 0.1 sits "an order of magnitude above the repeater, an order of
magnitude below every honest arm (61× separation)" (main.tex §6.6).

**What I did.** Tabulated all 24 recorded arms from `data/topo_yield.json`.

```
python research_programme/tmp_rev2/r31_yield_arms.py
```

**Evidence.** The 18 non-constant arms range from **0.11719** (`res32_k64_s0_raw`) to 0.58594. The gate
only evaluates the six s0 **gauss** arms (min 0.4766), which is where 61× comes from. Against the full
honest census the margin at the bottom is **0.117 / 0.1 = 1.17×**, not 61×:

```
lowest 3 honest yields: 0.11719 (k64_s0_raw), 0.28906 (k32_s0_white), 0.32031 (k32_s0_raw)
arms below the cut: none, but the bottom arm clears it by 17%
```

**Why it matters.** The threshold's justification depends on which arms count as "honest". The paper's
honest-band statement (0.477–0.586) describes the Gaussian oracle only. A reviewer who reads "every honest
arm" as the whole census will find a 1.17× margin and a cut that is close to rejecting a legitimate sampler
at the largest latent width — which is the *same* failure mode the authors already report having hit when
they first set the cut at 0.5 and it "rejected two of the six real arms". The hazard is not hypothetical;
it is 17% away.

**Required fix.** State the population the cut was calibrated on (the six Gaussian arms) and report the
full-census minimum (0.117) with the resulting margin. Either accept the narrow claim ("calibrated on the
oracle arm; the raw arm at k=64 clears it by 17% and would be at risk in a larger sweep") or set the cut as
a two-sided band with an explicit false-reject rate.

---

## F13–F20 — MINOR findings

### F13 — main.tex:475 inverts worst and best
"The worst single configuration reaches 0.904; the best reaches 0.337." Committed per-cluster values give
min **0.3369** (k=4, seed 0) and max **0.9037** (k=2, seed 2) — so worst = 0.337 and best = 0.904. The words
are swapped. Everything else in that paragraph verifies: mean over 18 clusters 0.6546 (paper 0.655);
three-seed means 0.7497/0.5700/0.5162/0.5600/0.8536/0.6783 (paper 0.75/0.57/0.52/0.56/0.85/0.68); range
0.3373 (0.34); within-width variance fraction 0.5729 (57%); k=2 spread 0.4537 (0.454); k=4 spread 0.5620
(0.562). `r21_variance.py`.

### F14 — main.tex:514–515 mixes two artefacts
"decline from 0.626 at k=2 to 0.515 at k=64 (ρ = −0.83, p = 0.042)". The endpoints 0.6258/0.5146 are
`oracle_ci.json` per-width means; ρ = −0.8286/0.0416 is `connectivity_all3.json`'s census-gauss column,
whose own endpoints are 0.6172/0.5469 and whose coefficient is what gets quoted. `oracle_ci.json`'s own ρ
over its six width means is **−1.0000**. No single file yields both halves of the sentence.
`r20_correlations.py`.

### F15 — "ten of the eleven move" has no support
main.tex:868. `data/descriptor_ablation.json` reports **11/11** moved in all three settings (arms n=3005,
synth32 n=126, synth48 n=124). Weakest movers are `hub_fill` (frac_identical 0.914) and `n_arms` (0.793),
so a "ten of eleven" reading is not recoverable by any threshold. The magnitudes quoted elsewhere (rotor_r
1.0448/15.9537, arm_width 6.1440/134.1742, n_arms 0.5750/11, solidity 0.0677/1.9040, sym_score
0.0225/0.7456) all verify. `r05_desc_ablation.py`.

### F16 — the ablation guard checks text, not invariance
`gd/desc_ablation.py::_build_noreduce` genuinely recompiles the shipped `descriptors.describe` via
`inspect.getsource` + `exec(compile(...))` — I confirmed this is not an imitation, and the `RuntimeError`
does fire on a comment edit inside the block. But four perturbations show the guard protects the block's
*text* only: appending a no-op line compiles fine; inverting an unrelated descriptor compiles fine; and
silently re-widening `v` immediately after the block compiles fine **and destroys the invariance the
ablation is supposed to test**. Fix: assert the post-condition (`describe(frag) == describe(proj)` for a
known-fragmented input) at ablation time, not the source string.

### F17 — §6.8's "pooled oracle" mixes two aggregations
main.tex:1042: "0.358 single-component at 48³ against 0.559 at 32³, and over its full re-draw distribution
it reaches 0.345 ± 0.069 against 0.570 ± 0.077". The 0.358 is `census48.json`'s **single-draw** pooled gauss
mean (sd 0.0711, n=12); the 0.559 is `census48.json`'s `vs_32.gauss.res32_pooled` = 0.55859375 drawn from
`connectivity_all3.json`. The 0.345 ± 0.069 are the 144-draw re-draw means. So one sentence compares a
single-draw census against a pooled value from a different artefact and then restates both as full
re-draws. Fix: use one estimator per sentence and say which.

### F18 — the witness is weaker than the proposition
`research_programme/tmp_rev2/r04_witness.py` (my own `scipy.ndimage` code, not importing
`gd/arrangement_witness.py`) reproduces the shipped witness exactly: two 16³ slabs separated by the x=16
slice (ncomp 2, 3840 voxels); adding (16,16,16) gives ncomp 1, adding (7,16,16) gives ncomp 2; both give
counts `{tp:3840, fp:1, fn:0, tn:28927}` and accuracy 0.999969482421875 / IoU 0.9997396511325176 / Dice
0.9998698086186695. The paper's quoted 0.999969 / 0.999740 / 0.999870 are correct.
**But**: the proposition's proof text says "indeed identical predictions up to a permutation of voxel
positions", and the witness is a one-voxel perturbation, not a permutation. I tested the strong form
directly: took a real held-out shape (644 voxels, ncomp 1), relocated its occupied voxels to 644 random
positions — every metric bit-identical, ncomp 1 → 509. So the proposition is *true and stronger* than the
witness shows. Recommendation: use a permutation witness (it is three lines and it matches the proof's own
language). Also note the witness's "control" row differs in counts (tp 3839) but its accuracy is
*identical* to the main rows (0.999969482421875), so it does not demonstrate that accuracy tracks counts
in general — only that it tracked them for that pair.

### F19 — the repair cost contradiction survived into the current draft
main.tex:1099 (Discussion) still says post-hoc projection "achieves the same guarantee at 1–2% volume
cost", while §6.5 (main.tex:735–737) says explicitly "The accurate statement of the cost is therefore
0–2% for a well-scaled latent and **up to 29%** for a badly-scaled one, not the 1–2% we first claimed".
The Discussion is the sentence a reviewer will read as the paper's recommendation. Fix: propagate the
corrected range.

### F20 — test-suite count and collection
`python -m pytest research_programme/tests/ -q` gives **81 passed, 1 warning** (not 71 as stated in the
brief) and **fails to collect** from the repo root with `ModuleNotFoundError: No module named 'gd'` unless
`PYTHONPATH` includes `research_programme/`. Trivial, but the reproducibility instructions should say which
directory to run from.

---

## What survives (and what I did to try to break it)

**Proposition 1 — SURVIVES, and is stronger than the shipped witness.** I wrote my own confusion-counter
and component-labeller and verified the witness end to end (F18). I then attacked the *statement* rather
than the example: a literal permutation of a prediction's occupied voxels leaves every confusion-matrix
metric bit-identical while component count moves 1 → 509. The proof's algebraic claim is correct (the counts
are sums of per-voxel terms; c(·) is not), and the constructed pair is valid. Proposition 1 is the paper's
strongest asset and I could not dent it. *Caveat:* it is a statement about metrics that factor through the
counts, and it does not say anything about correlations across arms — the paper says this correctly in
Limitation 1.

**Descriptor blindness by construction — SURVIVES.** `gd/descriptors.py` really does reduce to the largest
26-connected component before measuring; the shipped post-reduction descriptors are identical before and
after projection in 1.000 of samples in every arm; `qd_cell_collision_rate` is genuinely computed in
`gd/topo_stats.py:531-540` rather than assumed (though it must equal 1.0 by the construction, so the number
cannot come out otherwise). The source-level ablation genuinely recompiles the shipped function (F16). I
verified describe() is non-invariant on the pre-reduction quantities (occ, n_vox, ext_y, aspect_xy,
flatness, n_comp3d, min_feature all differ on a fragmented input).

**Oracle dissociation — SURVIVES qualitatively.** Corpus 1.000 vs oracle 0.570 (32³) / 0.345 (48³); no
configuration reaches the corpus; the capacity sweep does not move the oracle while it moves
reconstruction. My variance decomposition (F6) narrows the precision of the estimate and the correlation
evidence (F7) is underpowered, but the gap itself is not close. I could not construct a reading under which
the oracle reaches the corpus reference.

**48³ replication — SURVIVES as a computation, not as a provenance claim.** Checkpoint metadata confirms
`res: 48`; `s48.log` confirms the 48³ split (852 families / 1966 / 347); my independent decode on the 48³
split lands within 0.036 of `census48.json` on average, versus 0.145 for the 32³ split. There is no
evidence of a resolution leak. The defect is the missing generator (F8) and the unguarded loader (F9).

**Capacity grid, Table 6, Table 7, Table 4 — all 54 cells verified.** Every one of Table 6's 12 rows
(params/recon IoU/recon acc/recon single/oracle single), Table 7's 36 cells, and Table 4's 6 rows matches
its artefact to the printed precision. Zero mismatches. The "better training lifts reconstruction to 0.83
but leaves the oracle at 0.515" claim is correct as a description of that grid.

**Corpus reuse disclosures — SURVIVES.** 2307/2313 = 99.74% and the 13.5% manifest gap both reproduce
exactly against the files on disk. The rejection-filtering disclosure is *accurate*: I read
`CLI/build_aircraftverse_corpus.py:495` and `CLI/aircraft_validity.py:707` and both cited line numbers and
the paraphrase ("largest connected component at least 70% of the solid") are correct.

**"distinct-array fractions 0.875–1.000" and "pairwise IoU 0.074–0.242" — both VERIFIED.** These looked
like overclaims and are not: `analysis_results.json` `/outcomes/*/S_dup` over the 66 legitimate clusters
gives distinct = 1 − S_dup ranging 0.875–1.000, and per-(width, arm) means of `S_iou` give 0.0737–0.2415,
i.e. exactly the printed 0.074–0.242. I record these as clean.

**YIELD_REPEATER = 0.1 is not fitted to the honest band** — the repeater sits at 0.0078 and any cut in
(0.008, 0.476) separates the six Gaussian arms. The problem is the honest population, not the constant
(F12).

**Literature: no 2025–2026 pre-emption found.** Eight boolean arXiv API queries
(`research_programme/tmp_rev2/r18_arxiv.py`). No paper found that (i) quantifies confusion-matrix-metric
blindness to topology in generative 3D evaluation or (ii) proposes a joint connectivity+novelty statistic.
Nearest neighbours (O-Voxel 2512.14692, 3D Shape Generation survey 2506.22678) do not pre-empt. The
novelty claim in Limitation 10 stands, *subject to the caveats in "not checked"*.

---

## Probes A–J: what was run and what it showed

| probe | status | outcome |
|---|---|---|
| **A** census48 provenance | **Done, decisive** | Checkpoints genuinely 48³; independent decode on the 48³ split matches census48 (mean Δ 0.036) vs the 32³ split (0.145), so **no leak found**. But no committed generator (F8) and `gd/connectivity.py` bypasses the split guard (F9). |
| **B** ≥6 numbers re-derived | **Done, exceeded** | 54 table cells (Tables 3, 4, 5, 6, 7) re-derived. Tables 4/6/7 and Table 5's ranges verify; **Table 3 is internally inconsistent** (F2); four prose sentences fail (F5, F11, F13, F14). |
| **C** arrangement witness | **Done** | Witness verified with independent code; proposition true and stronger than the witness (F18). No defect in the proposition. |
| **D** descriptor ablation | **Done** | Ablation genuinely recompiles the shipped function (no imitation). Wrong count in the text (F15); guard is text-level only (F16). |
| **E** joint scalar / gate | **Done, attacked successfully** | Fifth and sixth attackers defeat the pair: 128 random ellipsoids pass both arms; exactly 50% memorisation passes (`> 0.5`, F4). Yield cut itself not fitted (cleared) but its honest band is overstated (F12). |
| **F** oracle CI | **Done** | ICC 0.72; ± 0.077 is a between-config spread, not a standard error; cluster CI 4.6× wider (F6). 24/12 draws per cell adequate for the pooled claim, thin for per-cell extremes. |
| **G** corpus claims | **Done** | Full 96³ census over 2313 files reproduces 2307/2313 and 13.5% exactly. Rejection-filtering disclosure accurate against both cited CLI line numbers. n=200 claim fails (F11). Corpus topo_yield mis-stated (F10). |
| **H** literature | **Done, partial** | No 2025–2026 pre-emption found across 8 queries. Several queries hit arXiv 429/503 and were retried; two phrasings returned 0 after retries. |
| **I** residual overclaims | **Done** | F1, F2, F5, F10, F11, F13, F14, F15, F17, F19. |
| **J** statistics | **Done** | Clustering ignored in the headline ± (F6); five correlations at n=6 uncorrected (F7); no multiplicity statement anywhere. |

---

## Not checked (explicit)

1. **The new mechanism section (BCE Hessian diagonal; corpus-marginal i.i.d. sampling giving frac_single
   0.000 vs 0.949 for thinned real shapes).** Added after I began. **Not examined at all.** The claim that
   the Hessian is *exactly* diagonal is checkable in principle (it would require the decoder's Jacobian to
   factor per-voxel) and it is the kind of strong structural claim that deserves a direct numerical test on
   a small checkpoint. The i.i.d. comparison likewise needs its sampler and its 0.949 baseline audited — in
   particular whether "thinned real shapes" preserves volume and whether the comparison is volumetrically
   matched, which is the same trap the matched-slab control was built to avoid.
2. **The topology-aware suite's `SEPARATES_DAMAGE_FROM_NOISE` verdict beyond the two statistics I attacked.**
   I tested the 100% response rate and the 0.96 correlation; I did not audit the 9 descriptors individually
   for redundancy, nor the `label_fill` construction.
3. **The repair-cost table (Table 5) numerically.** I read it but re-derived only the ranges quoted in §6.5
   prose (0.710/0.695 median/identity IoU at k=64, 61% of samples losing >20%), not the per-arm table cells.
   `data/repair_all.json` exists and would support a full re-derivation.
4. **`data/connectivity_all3.json` per-seed rows against the individual run logs.** I verified the
   three-seed means and the per-cluster extremes, not every one of the 18 rows against `conn_s12.log`.
5. **arXiv literature sweep is not exhaustive.** Multiple rate-limit retries; two query phrasings returned
   zero results after retries, so the absence of a pre-empting paper is "not found", not "does not exist".
   I did not search Semantic Scholar, Google Scholar, or the CVPR/NeurIPS/SIGGRAPH 2025–26 proceedings.
6. **`refs.bib` citation integrity.** I noticed `behandish2019topological` carries no arXiv id or DOI while
   every other entry does, but did not audit the bibliography systematically.
7. **The 96³ rung.** The paper says it is untested; I confirmed no 96³ generator artefacts exist. Not
   independently verified beyond that.
8. **Whether `blindness_full.json`'s 6-width set hides a width where the identity breaks.** I did not
   construct a corruption that produces false positives, so I cannot say whether the identity would survive
   one. (It would not, by the algebra in F1 — but that is a prediction, not a measurement.)

---

## Recommended disposition

**Classification B is not currently justified. Hold at C until F1–F5 and F8 are fixed.**

The acceptance record's argument for B is that "the central instrument findings are not limited by the
disclosed limitations: Proposition 1 is a proof, the descriptor blindness is verified, and the oracle
dissociation is measured". After this review that sentence survives only in part:

- Proposition 1 and the descriptor-blindness-by-construction result are solid and I could not break them.
  They are enough for a publishable negative result.
- But Table 3 (a headline table), the abstract's "identity to within four parts in a thousand", and
  main.tex:979–981 are not *limitations* — they are errors, and one of them (Table 3) is an internal
  inconsistency that a reviewer will hit by recomputing a single row. Disclosed limitations do not cover
  miscomputation.
- Claim 8 (the joint gate) is presented as a usable instrument and is defeated by two trivial constructions.
  That is a claim-scope problem, not a limitation.
- The newest section, presented as the constructive answer, is tautological in its two headline statistics.

None of this is fatal to the *paper's thesis*. All of it is fatal to the *current manuscript*, because the
paper's own standard — "we state plainly where a design cannot support high-power testing rather than
reporting p-values it cannot justify", "each is corrected in place rather than removed" — is the standard
against which these defects will be judged, and they are exactly the class of error that standard promises
not to make.

**What would move it back to B:** fix F1/F2 (one cohort in Table 3, algebra stated as algebra), F5
(correct the comparison), F3 (replace or cut the constructive section's evidence), F4 (strengthen the gate
or narrow claim 8 to "the four attackers we built"), F8 (commit the missing generators), and F11 (delete the
n=200 claim). F6/F7 are re-labelling. F9/F10/F12 are small code and text changes.

**What would justify A:** none of the above, and A was already correctly ruled out — the oracle bound did
not survive its own review. This review does not change that.

---

### Reproducing this review

All scripts are in `research_programme/tmp_rev2/` and all are read-only against tracked artefacts.

```bat
cd D:\CodeProjects\research-paper

REM --- F1: the identity is a tautology (FP = 0 at every width) ---
python research_programme\tmp_rev2\r02_recompute_blindness.py

REM --- F2: which cohort is in Table 3, and where 0.996 comes from ---
python research_programme\tmp_rev2\r03_which_n.py
python research_programme\tmp_rev2\r19_ratio996.py

REM --- F3: the new suite's evidence is tautological ---
python research_programme\tmp_rev2\r37_topo_tautology.py
python research_programme\tmp_rev2\r38_synthetic_topo.py
python research_programme\tmp_rev2\r39_trivial_detector.py

REM --- F4: the gate is defeatable ---
python research_programme\tmp_rev2\r07_gate_attacks.py
python research_programme\tmp_rev2\r08_quota_loophole.py

REM --- F5, F13: capacity prose vs artefacts ---
python research_programme\tmp_rev2\r21_variance.py

REM --- F6, F7, F14: clustering and correlations ---
python research_programme\tmp_rev2\r14_oracle_ci.py
python research_programme\tmp_rev2\r20_correlations.py

REM --- F8, F9: provenance and the split guard ---
D:\Git\cmd\git.exe log --all --diff-filter=D --name-only -- "research_programme/gd/*.py"
python research_programme\tmp_rev2\r27_census48_provenance.py
python research_programme\tmp_rev2\r29_census48_variants.py

REM --- F10, F11: corpus ---
python research_programme\tmp_rev2\r23_corpus_yield.py
python research_programme\tmp_rev2\r16_corpus.py
python research_programme\tmp_rev2\r17_n200.py

REM --- F12: the honest band is wider than claimed ---
python research_programme\tmp_rev2\r31_yield_arms.py

REM --- F18: the witness, independently ---
python research_programme\tmp_rev2\r04_witness.py

REM --- "what survives": collapse numbers and the ablation ---
python research_programme\tmp_rev2\r35_collapse_numbers.py
python research_programme\tmp_rev2\r36_iou_span.py
python research_programme\tmp_rev2\r05_desc_ablation.py

REM --- H: literature sweep (rate-limited; expect retries) ---
python research_programme\tmp_rev2\r18_arxiv.py

REM --- tests (must be run from research_programme/, or set PYTHONPATH) ---
cd research_programme
python -m pytest tests/ -q
```