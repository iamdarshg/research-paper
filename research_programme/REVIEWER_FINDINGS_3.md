# REVIEWER_FINDINGS_3.md — third adversarial review

Reviewer: `reviewer3` (independent; did not write this code).
Tree: `D:\CodeProjects\research-paper`, branch `research/identifiability-gap`.
Baseline the brief described: commit `f58f5ea`.
Baseline actually reviewed: `f58f5ea` + the uncommitted round-2 fix tree **+ two commits the
author landed while this review was running** (`15fd63e` at 18:51:01, `8169257` at 18:56:34)
+ further edits at 19:02–19:09 (`main.tex`, `gd/verify_numbers.py`,
`gd/objective_geometry.py`, `gd/fig_mechanism.py`). The tree moved under me; every number below
was recomputed against the working tree as it stood at **19:32** and the commit each claim
belongs to is stated where it matters.

All scratch code is in `research_programme/tmp_rev3/`. No tracked file was modified by me.

---

## 1. Verdict

**The round-2 fix is real, and it is a retraction rather than a defence — but the manuscript is
not yet submittable, and one live overstatement survives.**

The three CRITICAL findings are genuinely resolved, and I verified this by recomputation rather
than by reading the author's own artefacts. F1's "identity to within four parts in a thousand"
language is gone and replaced by the algebraic identity with its one-line proof (FP = 0 ⟹
1−accuracy = m/N), which I reproduced independently: my own sever reimplementation and the
shipped operator both give **0 false positives and ratio 1.000000000000 at all six widths on
both grids**, and `data/blind_identity.json` matches my numbers to 1e-12. F2's mixed-cohort
table is gone: Table 3 is now generated from **one declared cohort per grid** (n=831 at 32³,
n=347 at 48³) with a single `clean_occupancy` record feeding both the accuracy and the
occupancy row, hard assertions in `gd/sec_blind_res.py`, and placeholder substitution that
asserts every placeholder was consumed. F3's tautology is conceded in the manuscript's own
words — "the response rate is arithmetic, and we withdraw it as evidence" — and the section
names the trivial detector that scores identically and the arithmetic correlation that explains
the old 0.96. Those are retractions, not re-descriptions.

Of the seventeen remaining findings, twelve are fixed outright (F5, F7, F8, F9, F10, F11, F12,
F13, F14, F15, F16, F18), four are partly fixed (F4, F6, F17, F19), and one has drifted (F20).

**What blocks classification B today is not the substance — it is four concrete defects, two of
which the fixes themselves introduced:**

1. **A new LaTeX defect destroys a sentence in the built PDF.** The F19 fix was written with
   `$1\\%$` and `$29\\%$` (double backslash) at `manuscript/main.tex:1313-1314`. `\\` is a line
   break, so the `%` comments out the remainder of the line. The compiled
   `manuscript/main.pdf` (p. 23) prints "a volume cost that ranges from under 1 /
   well −scaledlatentto29" and has **lost the numbers 1 and 29, the phrase "for a well-scaled
   latent", and "in the worst cell (Section 6.7). The"**. This is one character in each of two
   places, and it must be fixed before anything else.
2. **The joint gate is still defeatable, by a mechanism the paper's own attacker list does not
   contain.** A "camouflaged memoriser" — held-out corpus shapes perturbed by the minimum number
   of voxels needed to push self-IoU just under the 0.95 threshold — is 100 % corpus-derived
   content at ~94 % per-shape identity, and it scores `novelty_stat = 0.0` because the novelty
   arm only sees near-verbatim copying. Padded with fresh ellipsoids it clears the yield arm too
   and **passes the gate**. §6.5's claim that the pair "rejects the repeater, both memorisers,
   and a novel-but-fragmented scatter" is therefore still false as written.
3. **"The Hessian is exactly diagonal" is a tautology presented as a measurement**, and in the
   parameter space the optimiser actually updates **98.9 % of the curvature is off-diagonal**.
   The sentence "no pair of voxels is coupled by the objective at any order" is true only in
   logit coordinates and will not survive a referee who knows what separability means.
4. **The abstract still reports `0.57 ± 0.08`** where §6.2 carefully derives `0.067` and calls
   the ± a between-configuration spread. Two different spreads for the same quantity, one
   labelled and one not.

**Recommendation: hold at C for this exact tree, release to B once (1) and (2) are fixed and
(3)/(4) reworded.** The bar the round-2 reviewer set ("Hold at C until F1–F5 and F8 are fixed")
is met on the evidence. I am not withholding B because the science is weak; I am withholding it
because the artefact a reviewer opens first — the PDF — currently has a broken sentence, and
because one headline claim about the gate is still contradicted by a two-line attacker.

---

## 2. Findings table (F1–F20)

Status is my own judgement after recomputation. `fixed` = the required fix was made *and* is
honest (narrows or retracts the claim); `partly` = the substance moved but a residual overclaim
or provenance gap remains; `regressed` = the fix introduced a new defect.

| # | Sev | Finding (round 2) | Status | Evidence (file:line, recomputed number, command) | Residual risk |
|---|-----|-------------------|--------|--------------------------------------------------|---------------|
| **F1** | CRIT | Blindness "identity" is an algebraic tautology, not a measurement | **fixed** | `main.tex:659-676` now states the identity with the proof: "the number of false positives is exactly 0 … which forces TP=|b̂|, FN=|b|−|b̂| … There is no residual to explain: the ratio is 1.000000000 at 32³ and 1.000000000 at 48³, which is double-precision round-off, not a measured agreement." Recomputed independently (`tmp_rev3/recompute_blind.py`, own sever) and with the shipped operator (`tmp_rev3/recompute_blind_shipped.py`): **FP = 0, ratio = 1.000000000000 at w ∈ {1,2,3,5,8,10} on both grids**. 32³ n=831 N=32768: w1 mean_removed 13.209386281588447, m/N 4.031184778e-4, 1−acc 4.031184778e-4; w10 m/N 1.752384705e-2. 48³ n=347: w1 m/N 1.029044005e-4; w10 4.700013217e-3. Matches `data/blind_identity.json` to 1e-12. | None material. The claim is now correctly a proof about the functional form, not an empirical coincidence. |
| **F2** | CRIT | Table 3 mixed populations (n=96 accuracy beside n=831 loss) | **fixed** | `tables/tab_blind_res.tex` is produced by `gd/sec_blind_res.py` from `data/blind_identity.json` alone; every cell is a `__PLACEHOLDER__` with `assert k not in block and k not in table` (line 171); hard assertions at lines 125-129 (`len(g["rows"]) == 6`, `r32["N"] == 32**3`, `g["all_fp_zero"]`, `g["all_identities_hold"]`); occupancy read from the same record (`g32['clean_occupancy']`), so the mixed-cohort bug cannot recur silently. `blind_identity.json` carries `res`, `n`, `split` per grid. | The **verifier does not cross-check the cohort size**: probe U4 (set `n` 831→96 in the artefact, leave prose) **passes** `gd/verify_numbers.py`. The bug class is prevented by the table generator, not by the guard. |
| **F3** | CRIT | §6.5 topology-suite response rate is definitional | **fixed** | `main.tex:984-1031`: "a one-line detector 1[c(x) > 1] scores exactly the same two rates (0.0000 and 1.0000) on the same 3072 samples … The response rate is therefore arithmetic, and we withdraw it as evidence." The 0.96 is replaced by 0.9518 and explained as "a fact about p ↦ (p, H(p))". `data/desc_topo_tautology.json`: `verdict: RESPONSE_RATE_IS_DEFINITIONAL`, `n_identity 1350 + n_removed 1722 = 3072`, `one_line_detector_rates {0.0, 1.0}`, `n_names_pinned_by_projection 8` of 9, `label_fill` 0.35598141695702673. I re-derived the arithmetic correlation from a uniform p∈(0,0.5) draw: **0.9467** against the artefact's 0.9518 (round 2 measured 0.9465) — same claim, sampling-dependent magnitude. | The section still asserts positively that the **replacement** suite's "partition is real rather than a tie". That is narrower than the old claim but it is still a constructive claim resting on the same projection experiment, and no test that a trivial `n_comp>1` detector would *fail* is supplied. The paper does not claim one, which keeps it honest, but the replacement is untested rather than validated. |
| **F4** | MAJOR | Joint gate defeatable by 128 ellipsoids and by exactly-50 % memorisation | **partly** | `gd/topo_gate.py:51` `NOVELTY_FRAC_MAX = 0.5`; line 192 `caught_by_novelty = max(nva["frac_gt_095_ge"], ntr["frac_gt_095_ge"]) >= NOVELTY_FRAC_MAX`; `nn_stats` now returns both strict `>` (line 82) and `>=` (line 83). **The 50 % hole is closed exactly**: my blend search (`tmp_rev3/attack_gate_v2.py`) gives `k=63 → stat 0.4922 passes`, **`k=64 → stat exactly 0.5000 → rejected`**, k=65/66/68 rejected; `first_rejecting_memo_count = (64, 0.5)`. The ellipsoid defeat is **real and now disclosed** (`main.tex:886-894`). My volume-matched version (`vol mean 997.5` vs target `997.4`) confirms it: `topo_yield 1.0, frac_single 1.0, distinct_frac 1.0, nn_val_iou_mean 0.0957, novelty_stat 0.0 → passes_gate True`; matched boxes likewise (`0.0962` → passes). | **Camouflaged memoriser still passes** (new finding N2). Also the shipped attacker `gd/topo_gate.ellipsoids()` is **not volume-matched**: mean 4170.5 voxels against a 982-voxel target (4.25× corpus occupancy, min 1926, max 7814), so the paper's own attacker is weaker than the honest one. 63/128 = 49.2 % memorisation still passes — a one-sample residual hole inherent to a fraction test at n=128. |
| **F5** | MAJOR | "0.611 below the worst of the six census widths (0.728)" false | **fixed** | Recomputed 18 clusters from `data/connectivity.json` (seed 0) + `data/connectivity_s12.json` (seeds 1,2): width means k2 0.7497, k4 0.5700, k8 0.5162, k16 0.5600, k32 0.8536, k64 0.6783; grand 0.6546; **worst width mean 0.5162 at k=8**. Capacity grid oracle 0.368–0.611 (mean 0.515), recon mean 0.706 (max 0.833). Relations: 0.611 > 0.516 ✓, 0.611 < 0.655 ✓, recon_cap_mean > oracle_cap_mean ✓. `verify_numbers.py` P1 recomputes this and rejects a perturbation (probe T7 gives "sep 4.00x" and fails). | None; the value 0.728 no longer appears as a width mean. |
| **F6** | MAJOR | "0.570 ± 0.077" is a between-configuration spread presented as a standard error | **partly** | `main.tex:543-548` now says "a standard deviation of $0.067$ … That second number is a *between-configuration spread*, not a standard error … cluster-level $95\%$ interval $[0.537, 0.604]$ … naive interval of $[0.564, 0.577]$ … within-configuration sd is $0.041$, the intraclass correlation is $0.63$, and the design-effect sample size is about $24$, not $432$." My recomputation from `data/oracle_ci.json` (18 cells × 24 draws = 432): pooled mean 0.5704, pooled sd 0.0772, **cell-mean sd 0.0674**, within-cell sd 0.0410, **ANOVA ICC(1) 0.7206**, design effect 17.57, **n_eff 24.6**, cluster CI [0.537, 0.604], naive CI [0.563, 0.578]. All the printed numbers except one verify. | Two residuals. (a) The printed **"intraclass correlation is 0.63" is not ICC(1) = 0.721**; it comes from the ad hoc estimator at `gd/fix_prose_r2.py:33`, `max(0,(sd²−within²))/sd²` = 0.6184 (ddof 1) / 0.596 (ddof 0). The n_eff ≈ 24 is right, so the conclusion is unaffected, but the label is wrong. (b) **The abstract still says `0.57 ± 0.08`** (`main.tex:60-65`), i.e. the pooled sd 0.077 rounded, not the 0.067 the section defends. Two different spreads for one quantity, unlabelled in the abstract. |
| **F7** | MAJOR | Five rank correlations at n=6, no multiplicity statement | **fixed** | Recomputed Spearman against log2 k, n=6: gauss **−0.8286 p=0.04156**; raw **−0.9429 p=0.00480**; white **−0.9429 p=0.00480**; recon **+0.1429 p=0.78717**; oracle_ci width means **−1.0000 p=0.0000**. Bonferroni for 5 tests = 0.0100. `main.tex:562-566` states "five rank correlations … each on six points … at a Bonferroni-corrected level of 0.01 the oracle's ρ = −0.83 does *not* survive (p = 0.042), while raw and whitened both give ρ = −0.94 at p = 0.005, which do." | None. The retraction of the oracle's monotonicity is the correct call. |
| **F8** | MAJOR | `census48.json` / `blindness_full.json` have no committed producer | **fixed** | `gd/census48.py` and `gd/desc_topo_tautology.py` are committed (in `15fd63e`); `data/census48.json` carries `res, nsamp, seeds, epochs, base, reference, recon, by_width, pooled, vs_32, recon_connectivity, recon_per_width`; `data/census48_counts.json` committed; `data/blindness_full_meta.json` committed; `gd/blind_identity.py:126-134` records `legacy_file: data/blindness_full.json, present: False`. | `data/blindness_full.json` itself still carries only width keys (`1,2,3,5,8,10`) with no `res`/`n` inside the file; its provenance is now reconstructible from the meta file, not self-describing. |
| **F9** | MAJOR | Split-resolution guard bypassed by local loaders | **fixed** | `gd/connectivity.py:41` `from gd.splits import load_split`, used at lines 149-150, with a comment at 147 recording that the old local fallback "silently defeated the guard in gd/splits.py". `gd/grammar.py:427` imports inside `main()`, used at 451-452, comment at 450 says a 48³ run on the 32³ split is what the guard exists to prevent. | None observed. No test that hides `split_val_48.npy` was added, so the guard is fixed by construction rather than pinned by a regression test. |
| **F10** | MAJOR | Gate corpus row hard-coded (`frac_single 1.0, distinct 1.0`) | **fixed** | Recomputed with `np.packbits` set over the 831 held-out arrays: n=831, **distinct 829, frac 0.9975932611311673, duplicate pairs 2**. `data/topo_gate.json` → `corpus` now reads `distinct_frac 0.9975932611311673, topo_yield 0.9975932611311673, bbox_fill_mean 0.04019097100302619, … note: "measured, not asserted: the corpus contains duplicate arrays, so its yield is below 1.0 and it would fail the novelty test applied to generators"`. Prose contains `0.9976` and the concession ("not 1.000, because the corpus itself contains duplicate arrays, a fact the earlier version of this paragraph asserted away"). | None. |
| **F11** | MAJOR | "1.000 at 96³ (raw files, n=200)" is a lucky sample | **fixed** | `data/corpus96_census.json`: n=2313, **frac_single 0.9974059662775616**, n_multi 6. `main.tex:281-287` reports 0.9974 over 2313 and explicitly retracts: "An earlier draft quoted ``raw files, $n=200$, $\max c = 1$''; that was a convenience draw … over 100 random draws of that size only 64 contain no multi-component volume, so it was a lucky sample rather than a summary." Only surviving `n=200` occurrence is that retraction sentence (verified by grep: 1 hit, `main.tex:286`). | None. |
| **F12** | MAJOR | "61× separation" overstated (only over six seed-0 gauss arms) | **fixed** | `data/topo_gate.json` summary: `honest_yield_min 0.1171875`, `honest_yield_max 0.5859375`, `repeater_yield 0.0078125`, `constant_yield_max 0.0078125` → margin 0.1/0.1172 = **1.17× at the bottom**, band ratio 5.0×. `main.tex:906-912`: "we cut at $0.1$ … below every learned arm, whose band over the full population of ${18}$ arms is $0.117$--$0.586$, a margin of $15$ times. An earlier draft quoted $61\times$ because the band was computed over the six seed-$0$ Gaussian arms only; over all four samplers and six widths it is $15\times$, and we report the smaller number." | The "15×" is max/min of the band (0.586/0.117/… ≈ 5.0× is the band ratio; 15× is 0.117/0.0078 vs repeater). Internally consistent as written but the two ratios (band ratio vs margin) are easy to conflate; a careful referee will ask which. |
| **F13** | MINOR | Worst/best cluster inverted | **fixed** | Recomputed: min **0.336943 at k=4, seed=0**; max **0.903730 at k=2, seed=2**. `main.tex:512-513`: "the lowest configuration is $0.337$ ($k=4$, training seed $0$) and the highest $0.904$ ($k=2$, seed $2$)"; restated correctly at `main.tex:1076-1077`. | None. |
| **F14** | MINOR | §6.2 mixed artefacts (endpoints from one, ρ from another) | **fixed** | `main.tex:557-566` now names both: "(`data/oracle_ci.json` width means $0.626, 0.621, 0.579, 0.543, 0.539, 0.515$; Spearman ρ = −1.000 on those six points). On the independent three-seed census the same column gives ρ = −0.83 with p = 0.042 and endpoints 0.617 to 0.547 (`data/connectivity_all3.json`)." Both artefact paths given inline. | None. |
| **F15** | MINOR | "ten of the eleven move" unsupported | **fixed** | `data/descriptor_ablation.json` keys `arms, synthetic, post_reduction_names, pre_reduction_names`; prose contains "eleven of eleven" and "At both grids the count is eleven of eleven", with per-descriptor magnitudes (rotor_r 1.04 mean / 15.95 worst, arm_width 6.14 / 134.2, n_arms 0.58 / 11, solidity 0.068 / 1.90, sym_score 0.023 / 0.75). | None. |
| **F16** | MINOR | Ablation guard checks source text only | **fixed** | `gd/desc_ablation.py` now has `_assert_ablation_is_behavioural(shipped, ablated)`, a genuine post-condition run on a fixed probe volume: it raises `RuntimeError` if the **shipped** `describe` moves under largest-component projection, and raises if the **ablated** one does *not* move on at least one post-reduction descriptor. The docstring names exactly the three defeats round 2 found (no-op line, inverted unrelated descriptor, silent re-widening of `v`) and states that all three now land in the second branch. | None. This is the right shape of fix: it tests behaviour, not text. |
| **F17** | MINOR | §6.8 mixes three aggregations | **partly** | `main.tex:1158-1161`: "Pooled over widths, the oracle averages 0.358 single-component at 48³ against 0.559 at 32³, and over its full re-draw distribution it reaches 0.345 ± 0.069 against 0.570 ± 0.077." Verified against artefacts: 0.358 = `census48.json → vs_32.gauss.res48_pooled` **0.3580729166666667**; 0.559 = `vs_32.gauss.res32_pooled` **0.55859375**; 0.345 ± 0.069 = `oracle_ci_48.json → pooled_A` mean **0.3454** sd **0.0693** (n=144); 48³ per-cell means max **0.5098**; largest single draw **0.5625**. The two aggregations are now **labelled** ("pooled over widths" vs "over its full re-draw distribution"). | The `± 0.069` / `± 0.077` are printed with no statement that they are between-configuration spreads, contradicting the careful labelling in §6.2. §6.8 silently reintroduces the F6 notation the paper just corrected. |
| **F18** | MINOR | Witness is one-voxel perturbation, not the permutation the proof implies | **fixed** | `data/arrangement_witness.json` now has a `permutation` block: two 644-voxel predictions, both disjoint from a real held-out aircraft, one a 506-component scattered cloud and one a single contiguous slab, with **identical** counts `{tp: 0, fp: 644, fn: 644, tn: 31480}` (sums to 32768 = 32³), `every_metric_bit_identical: true`, accuracy **0.960693359375**, IoU **0.0**, Dice **0.0**. I re-verified the arithmetic: (0+31480)/32768 = 0.960693359375 ✓. The corrected control is a **five-false-positive** decoration with accuracy **0.999847412109375**, measurably different from the witness rows' 0.999969482421875; `checks` includes `control_counts_differ_for_a_different_volume` and `control_accuracy_also_differs`. | None. The old criticism (control printed the same accuracy as the witness) no longer applies. |
| **F19** | MINOR | Discussion said "1–2% volume cost" vs §6.5's "0–2% … up to 29%" | **partly** — source fixed, **rendering regressed** | Source: `main.tex:1312-1314` now reads "a volume cost that ranges from under $1\\%$ for a well-scaled latent to $29\\%$ in the worst cell", and `git diff` confirms the old `$1$--$2\%$ volume cost` was deleted. **But** the new text uses `\\%` (double backslash) twice — the only two `\\%` in all of `manuscript/**/*.tex` (70 legitimate `\%` elsewhere), so the `%` comments out the rest of each line. The built `manuscript/main.pdf` p. 23 literally prints "ranges from under 1 / well −scaledlatentto29 / interesting question is therefore", losing "1", "29", "for a", "in the worst cell (Section~\ref{sec:results:repair}). The". Repro: `python -c "import pymupdf; d=pymupdf.open('manuscript/main.pdf'); print(d[23].get_text())"`; clip at `tmp_rev3/pdf_discussion_clip.png`. | **Submission-blocking until fixed.** One character each: `\\%` → `\%`, then rebuild. The PDF is also stale (`main.pdf` 18:44:02 vs `main.tex` 19:09:21), so the current PDF does not reflect the latest source at all. |
| **F20** | MINOR | Test count misstated; fails to collect from repo root | **regressed (drift)** | `cd research_programme; python -m pytest tests/ -q` → **105 passed, 1 warning in 23.09s** (the author's new commit added a test). Root invocation `python -m pytest research_programme/tests/ -q` from `D:\CodeProjects\research-paper` also works, so `conftest.py` did fix collection. **But `README.md:30` says "104 tests", `README.md:52` "104 tests", `FINAL_ACCEPTANCE.md:86` "104 tests", `FINAL_ACCEPTANCE.md:104` "104 passed"** — now off by one. | Trivial, but it is the same class of defect F20 was raised for: a stated number that does not match the tree. |

---

## 3. New findings

### N1 — CRITICAL (typographic, submission-blocking): the F19 fix broke a sentence in the PDF
`manuscript/main.tex:1313-1314` uses `$1\\%$` and `$29\\%$`. In LaTeX `\\` is a line break, so
`\\%` terminates the line and comments out everything after it. The rendered PDF (page 23) loses
the numbers, a clause, and the section cross-reference, and prints a mangled word
("well −scaledlatentto29").

Reproduce:
```powershell
cd D:\CodeProjects\research-paper\research_programme
python -c "import pymupdf; d=pymupdf.open('manuscript/main.pdf'); print(d[23].get_text())"
# or
python -c "import io; s=io.open('manuscript/main.tex',encoding='utf-8').read(); print(s.count('\\\\\\\\%'))"
```
Fix: `\\%` → `\%` in both places, then `python gd/build_paper.py`.

### N2 — MAJOR: the joint gate is defeated by a camouflaged memoriser
The novelty arm reads a nearest-neighbour IoU and rejects at `frac(≥0.95) ≥ 0.5`. It therefore
only sees **near-verbatim** copying. Perturbing each held-out shape by the *minimum* number of
voxels needed to push its self-IoU to 0.94 defeats it while keeping the content entirely
corpus-derived.

Measured (`tmp_rev3/attack_gate_v2.py`, volume-matched, gate rule reimplemented independently):

| attacker | topo_yield | novelty_stat | passes |
|---|---|---|---|
| A. 128 volume-matched ellipsoids (997.5 vs target 997.4) | 1.0000 | 0.0000 | **YES** |
| A2. 128 volume-matched boxes (999.7) | 1.0000 | 0.0000 | **YES** |
| B. exact 50 % blend, k=64 memorised | 1.0000 | 0.5000 | no (fixed ✓) |
| C. 64 camouflaged memorised shapes (mean self-IoU **0.9390**, ≤61 voxels perturbed) | 0.0000 | 0.0000 | no (fails yield) |
| **D. C + ellipsoids to pad yield, k=64** | **0.5000** | **0.0000** | **YES** |
| D, k=63 / 60 / 65 | 0.5078 / 0.5312 / 0.4961 | 0.0000 | **YES** |

So: ~94 %-identical plagiarism, camouflaged with a few dozen voxels, clears both arms. §6.5's
"the pair therefore rejects the repeater (0.008 yield), both memorisers, and a novel-but-
fragmented scatter" is still false. The paper already concedes the ellipsoid case; it should
concede this one too, or state that the novelty arm only detects near-verbatim copying.

### N3 — MAJOR: "the Hessian is exactly diagonal" is a tautology asserted as a measurement
`main.tex:1197-1205`: "The decoder is trained with per-voxel binary cross-entropy, which is a
sum of independent terms f(ℓ_i, y_i) over voxels. Its Hessian with respect to the logits is
therefore exactly diagonal: computed by autograd on the shipped loss over 216 voxels, the
largest off-diagonal entry is exactly 0 … Every cross-partial is zero, so no pair of voxels is
coupled by the objective at any order."

Measured (`tmp_rev3/hessian_check.py`):
- **Logit space**: `max|off-diag| = 0.0` at n=216 **and** n=4096; off-diagonal share 0.0. The
  claim is true. It is also immediate from the preceding sentence ("a sum of independent
  terms") — the autograd number adds nothing and should not be presented as the evidence.
- **Parameter space** (same loss, 545 parameters, two Conv3d + ReLU): `max|off-diag| =
  0.24741584071512368`, **off-diagonal share 0.9890963352026038**. In the coordinates the
  optimiser moves, essentially all curvature is off-diagonal.

"no pair of voxels is coupled by the objective at any order" holds only in logit coordinates;
voxels are strongly coupled through the shared convolution weights. Recommend: state
separability as the algebraic property it is, delete the autograd measurement, and qualify the
"at any order" sentence to logits.

### N4 — MINOR: the number verifier cannot see four classes of drift
`gd/verify_numbers.py` is a genuine guard — baseline "OK all 97 reported values … all 7 semantic
predicates hold", and it **fails** on a perturbed Table 3 value (P4), a perturbed artefact value,
and a perturbed gate band (P5 recomputes and prints the separation). But probes in
`tmp_rev3/verifier_probe.py` / `verifier_probe2.py` show it **passes** on:
- **a single drifted duplicate** — `0.99960` occurs at `main.tex:62, 652, 682` and
  `tables/tab_blindness.tex:5`; changing one occurrence passes (whole-document presence check).
- **a prose relation flip** — "a margin of $15$ times" → "$61$ times" passes (15 is checked as a
  bare string elsewhere).
- **a retracted phrase reinserted** — "identity to within four parts in a thousand" added to the
  abstract passes (it only checks that certain strings *are* present, never that retracted ones
  are absent).
- **broken arithmetic with honest-looking flags** — setting `removed_frac = 3 × accuracy_loss`
  in `blind_identity.json` while leaving `all_identities_hold: true` passes; the verifier reads
  the flag instead of recomputing FP = 0 ⟹ 1−acc = m/N.
- **a cohort-size change** — `n` 831 → 96 in the artefact passes.

Recommended: add an `absent` check list for retracted phrasings, assert every occurrence of a
duplicated number, and recompute the identity from the confusion counts rather than trusting the
boolean.

### N5 — MINOR: the printed ICC (0.63) is not ICC(1) (0.721)
`main.tex:548` prints "the intraclass correlation is $0.63$". `gd/fix_prose_r2.py:33` computes
`max(0.0, (sd**2 - within**2)) / (sd**2)` = 0.6184 (ddof 1) / 0.596 (ddof 0). The one-way ANOVA
ICC(1) on the same 18 × 24 data is **0.7206** (design effect 17.57, n_eff 24.6). The paper's
n_eff ≈ 24 is right either way; only the statistic's name is wrong. Use ICC(1) or rename it.

### N6 — MINOR: two different spreads for the same quantity
The abstract says "reaches $0.57 \pm 0.08$ single-component over 432 re-draws across eighteen
(width, training-seed) configurations", while §6.2 defends "a standard deviation of $0.067$"
(the between-configuration spread). 0.08 is the **pooled** sd over all 432 draws (0.0772); 0.067
is the sd of the 18 cell means. §6.8 then prints both `0.570 \pm 0.077` and `0.345 \pm 0.069`
with no label at all. One quantity, three notations, two of them unlabelled.

### N7 — MINOR: two different operators are both called "the slit"
`gd/blindness.py::sever` centres the slab on the waist; `gd/blindness_control.py::slit` starts
the slab at the waist, despite its docstring claiming "This MUST match `gd/blindness.py::sever`".
Removed-voxel ratios control/sever at w=1,2,3,5,8,10: **0.948, 1.095, 0.851, 1.015, 0.817,
0.836** (32³); **0.996, 1.196, 1.144, 1.266, 1.375, 1.272** (48³). Accordingly Table 3 quotes the
sever slit (acc loss **4.031e-4** at w=1) while `main.tex:744-746` quotes the control slit
(**3.819655e-4**) within seventy lines. Magnitudes agree to ~2 %, so the science survives; the
provenance does not. Fix the docstring or the operator.

### N8 — MINOR: the paper's own ellipsoid attacker is not volume-matched
`gd/topo_gate.ellipsoids()` draws `r = uniform(0.22, 0.40) * 32` per axis and then retries up to
40 times for a volume within 35 % of target; the minimum achievable volume is ≈1462 voxels
against a 982-voxel target, and the mean realised volume is **4170.5 voxels = 4.25× the corpus
occupancy** (min 1926, max 7814), after which it silently returns oversized blobs. My properly
matched version (mean 997.5 vs 997.4) still passes the gate, so the attack holds — but the
shipped attacker is weaker than the one it is meant to pin, which is precisely the trap the
matched-slab control exists to avoid.

### N9 — MINOR: the i.i.d.-vs-thinned gap closes at low occupancy, and the paper shows one point
`tmp_rev3/occupancy_sweep.py`: at matched occupancy o the Bernoulli null is 0.0000 at every
tested o, while thinned real shapes go 0.9492 (o=0.03044), 0.9023 (0.02622), 0.6914 (0.020),
0.3438 (0.015), 0.0156 (0.010), 0.0039 (0.006). The "at matched occupancy" claim is true at the
corpus occupancy and only there; the crossover belongs in the text or the caption.

### N10 — MINOR: stated test count has drifted
Suite is **105 passed**; `README.md:30`, `README.md:52`, `FINAL_ACCEPTANCE.md:86` and
`FINAL_ACCEPTANCE.md:104` all still say **104**.

---

## 4. Q1–Q5

**Q1 — Is F1/F2's fix a retraction or a defence? A retraction, verified independently.**
- The abstract no longer implies a measurement: "a one-voxel slit … reduces the single-component
  fraction from 1.000 to 0.000 while per-voxel accuracy remains 0.99960 … A topologically total
  failure is a 0.04 % accuracy event, and we explain why: accuracy is volume-weighted, so its
  sensitivity to a defect is O(m/N)" (`main.tex:60-65`).
- §6.3 states the identity with its one-line proof and says so explicitly: "There is no residual
  to explain … which is double-precision round-off, not a measured agreement … it is a proof
  about the functional form of accuracy, not a numerical coincidence we discovered"
  (`main.tex:659-676`).
- **My own recomputation, not the artefact's**: FP = 0 and ratio = 1.000000000000 at all six
  widths on both grids, from both my sever and the shipped one. The reported 4.03e-4 / 1.03e-4
  are exactly 1 − accuracy at w=1. The volume-weighting argument is retained as the substantive
  claim, which is the correct division of labour.
- Table 3 is built from **one declared cohort** per grid (n=831 / n=347), with `res`, `n`,
  `split` and `clean_occupancy` in the same record and every cell placeholder-generated.
- Verdict: **retraction**. The only residual is that the guard does not cross-check `n` (N4).

**Q2 — Is F3's fix a retraction or a defence? A retraction.**
- `data/desc_topo_tautology.json` says `verdict: RESPONSE_RATE_IS_DEFINITIONAL`, and the
  manuscript says the same thing in its own voice: the trivial detector `1[c(x) > 1]` scores
  0.0000 / 1.0000 on the same 3072 samples; `label_fill` — the only descriptor not pinned by
  projection — moves on 0.356 of removals; "the response rate is arithmetic, and we withdraw it
  as evidence" (`main.tex:984-1031`).
- The 0.96 correlation is withdrawn and replaced by 0.9518 with the reason: it is "a fact about
  p ↦ (p, H(p))". I re-derived that arithmetic independently: a uniform p∈(0,0.5) draw gives
  **0.9467**, the artefact 0.9518, round 2 0.9465 — same phenomenon, sampling-dependent
  magnitude, and the paper's interpretation is correct.
- The section does **not** claim the suite is validated. It concludes "none of these measures …
  can be reported as a topological quality score" and "Detecting fragmentation needs no
  descriptor suite at all: run a connected-component labelling and threshold the count."
- Verdict: **retraction**, not a regression. The one remaining positive claim — that the
  *replacement* partition "is real rather than a tie" — is narrower and is not offered as
  validation, but it is also not tested against a detector that would fail it.

**Q3 — Is F4's fix real? Half of it is; the gate is still defeatable.**
- The `>` → `>=` change is real and closes the exact-50 % hole **exactly**: with volume-matched
  padding, `k=63 → stat 0.4922 passes`, **`k=64 → stat 0.5000 → rejected`**, `k=65/66/68 →
  rejected`. The boundary is at the sample, as claimed.
- (a) **128 distinct random single-component ellipsoids with no aircraft structure**: with
  volume properly matched (mean 997.5 vs target 997.4) they score `topo_yield 1.0000,
  frac_single 1.0000, distinct_frac 1.0000, nn_val_iou_mean 0.0957, novelty_stat 0.0000` and
  **pass by the full margin on both arms**. Matched boxes behave identically (0.0962). The paper
  now concedes this case by name, so the *claim* is honest even though the *gate* is weak.
- (b) **exactly 50 % memorisation**: rejected (margin zero — it sits precisely on the boundary).
- **But** a camouflaged memoriser (self-IoU 0.939, ≤61 voxels changed per shape) plus ellipsoid
  padding passes with `yield 0.4961–0.5312, novelty_stat 0.0000`. The gate is defeatable by
  plagiarism with a thin disguise, which is not in the paper's attacker list.
- Verdict on the gate as a *paper claim*: the honest framing is "necessary, not sufficient, and
  it does not detect paraphrased plagiarism". As written, "rejects both memorisers" is still too
  strong.

**Q4 — The BCE-Hessian claim and the i.i.d. comparison.**
- **Diagonal claim: true but tautological.** logit-space `max|off-diag| = 0.0` at 216 and at
  4096 voxels — but that follows in one line from "a sum of independent terms", so presenting
  the autograd number as the evidence is a category error, not a falsehood. In **parameter**
  space the same loss has `max|off-diag| = 0.2474` and **off-diagonal share 0.9891**, so "no
  pair of voxels is coupled at any order" is true only in logits.
- **Volume match: it was not matched, and the author has now partly fixed it mid-review.** My
  audit found the shipped control at mean volume **859.3** against the null's **997.3** (a 14 %
  deficit) because 61.1 % of shapes are already at or below the 997-voxel target, so "thinning"
  is a no-op for most. Exact per-sample matching moved 0.9492 → 0.9414; a strict "only shapes
  ≥ target, thin each to exactly 997" control (n=112) gave **0.8839**. Before I finished writing
  this, the working tree gained `thinned_corpus_control_strict` (`frac_single 0.9017857142857143`,
  n=112, `occ_mean 0.030426025390625`, `occupancy_ratio_vs_null 0.9997062360217307` = 0.029 %
  deficit, `n_shapes_rejected_as_too_small 144`) and `main.tex:1242-1274` now reports both
  controls and states the loose one's 14 % deficit explicitly, with the strict number as the
  headline. **Conclusion survives either way** (0.90–0.95 vs 0.0000), and the fix is the right
  one. Residual: the occupancy sweep (N9) shows the gap is regime-specific and the paper shows
  only the corpus-occupancy point.

**Q5 — The repair-cost contradiction.** Fixed in the source: `main.tex:1312-1314` now reads
"a volume cost that ranges from under $1\%$ for a well-scaled latent to $29\%$ in the worst
cell", and `git diff` confirms the old "$1$–$2\%$ volume cost" is deleted. **However** the new
text was typed with `\\%`, so the built PDF currently prints a mangled sentence and loses the
numbers (N1). Q5 is answered "yes, retracted in source — but the retraction does not render until
the escaping is fixed and the PDF rebuilt".

---

## 5. What survives

I tried to break these and could not.

- **The algebraic identity (F1).** Two independent sever implementations, six widths, both
  grids, FP = 0 everywhere, ratio 1.000000000000 to 12 decimal places. It is a theorem about the
  functional form, correctly stated.
- **Table 3's single-cohort construction (F2).** Placeholder generation plus hard assertions plus
  occupancy read from the same record means the old bug cannot recur silently. I could not
  produce a table whose numbers disagree with `blind_identity.json`.
- **The F3 retraction.** The concession is specific, names the trivial detector, gives the
  arithmetic correlation, and withdraws the evidence. I could not find a place where §6.5 still
  treats the response rate as validation.
- **The descriptor blindness by construction.** §6.5's ablation over 3005 samples plus synthetic
  fragmentation at both grids, now guarded by a *behavioural* post-condition (F16), is sound. The
  claim is properly limited to the reduce-then-describe pattern.
- **Proposition 1 and the new permutation witness (F18).** The 644-voxel scattered-cloud vs slab
  construction gives identical confusion counts ({0, 644, 644, 31480}, summing to 32768) with
  component counts 506 and 1 — the strong form of arrangement-invariance, and the corrected
  five-false-positive control now genuinely differs (0.999847 vs 0.999969).
- **The statistical relabelling (F5/F6/F7/F13/F14).** Every recomputed number matches: worst
  width mean 0.5162 at k=8, cluster extremes 0.336943 (k=4, s0) / 0.903730 (k=2, s2), cell-mean
  sd 0.0674, within 0.0410, cluster CI [0.537, 0.604], n_eff 24.6, and the five Spearman ρ with
  the correct Bonferroni outcome.
- **The provenance work (F8/F10/F11/F12).** `census48.py`, `desc_topo_tautology.py` and the
  measured corpus row (829/831 distinct) exist and reproduce; the 2313-volume 96³ census
  (0.9974059662775616) and the 15× band (0.117–0.586 against 0.008) are correct.
- **The guards (F9/F16).** Both now go through `load_split`; the ablation asserts behaviour.
- **The i.i.d. fragmentation conclusion (Q4).** Even under the strictest volume match — only
  shapes ≥ 997 voxels, all thinned to exactly 997 — real shapes stay connected in 0.8839 of
  cases against 0.0000 for the Bernoulli null. The conclusion does not depend on the control
  that was flawed.
- **Overall honesty of the rewrite.** The paper now reports its own three errors, concedes the
  gate counterexample it did not find, and retracts three statistics in place. That is unusual
  and it is the reason my verdict is "hold briefly", not "reject".

---

## 6. Not checked

- **The 96³ rung.** All generator results are 32³ and 48³; 96³ is only the corpus census. I did
  not train or evaluate anything at 96³.
- **Per-cell numerics of Tables 4/5/6** beyond the rows I recomputed (I verified the capacity
  grid aggregates, not each of the 12 cells against its run log).
- **`connectivity_all3.json` per-seed rows against the original run logs.** I recomputed from the
  artefact, not from training.
- **The nine descriptors individually.** I verified the aggregate counts, the pinning table and
  the response fractions, not each descriptor's implementation.
- **`label_fill`'s construction** beyond its 0.356 movement rate and its positive correlation
  (0.417) with deleted mass.
- **References.** `refs.bib` integrity, citation accuracy, and whether the 2025 pre-emption
  literature is complete were not re-examined this round.
- **The repaired-geometry quality claims** (repair volume cost per cell, 29 % worst case). I
  verified the *prose retraction* of the 1–2 % figure and its rendering, not the underlying
  `repair.json` arithmetic.
- **`runs/res32_k16_s0/vae.pt` load path.** The checkpoint loads as a nested dict with no
  top-level `weight` keys under my heuristic; the Hessian result does not depend on it (it is a
  property of the loss function), so I did not chase the format.
- **Anything requiring a GPU or retraining.** No training was run.

---

## 7. Reproducing this review

All commands from `D:\CodeProjects\research-paper\research_programme\` unless noted.
Python is `python` from PATH; git is `D:\Git\cmd\git.exe`.

```powershell
# 0. tree state as reviewed (and what it was at the start)
& D:\Git\cmd\git.exe log --oneline -3          # 8169257 / 15fd63e / f58f5ea
& D:\Git\cmd\git.exe status --porcelain
Compare-Object (Get-Content tmp_rev3/git_status_start.txt) (Get-Content tmp_rev3/git_status_now.txt)

# 1. F1 / Q1 — the identity, independently and with the shipped operator
python tmp_rev3/recompute_blind.py             -> tmp_rev3/blind_identity_recompute.json
python tmp_rev3/recompute_blind_shipped.py     -> tmp_rev3/blind_identity_shipped_sever.json
python tmp_rev3/control_vs_sever.py            -> tmp_rev3/control_vs_sever.json   # N7

# 2. F4 / Q3 — attackers against the gate's own rule
python tmp_rev3/attack_gate.py                 -> tmp_rev3/attack_gate.json         # shipped-style
python tmp_rev3/attack_gate_v2.py              -> tmp_rev3/attack_gate_v2.json      # volume-matched + camouflage (N2)
python tmp_rev3/attack_gate_residual.py        -> tmp_rev3/attack_gate_residual.json

# 3. Q4 — Hessian (logit vs parameter space)
python tmp_rev3/hessian_check.py               -> tmp_rev3/hessian_check.json       # N3

# 4. Q4 — thinning volume match, strict control, occupancy sweep
python tmp_rev3/thinning_audit.py              -> tmp_rev3/thinning_audit.json
python tmp_rev3/thinning_strict.py             -> tmp_rev3/thinning_strict.json
python tmp_rev3/occupancy_sweep.py             -> tmp_rev3/occupancy_sweep.json     # N9

# 5. F5 / F6 / F7 / F13 / F14 / F17 — statistics from the raw records
python tmp_rev3/spot_checks.py                 -> tmp_rev3/spot_checks.json
python tmp_rev3/stats_checks.py                -> tmp_rev3/stats_checks.json        # ICC / n_eff (N5)

# 6. F16 / F17 / F18
python tmp_rev3/f16_f18_checks.py              -> tmp_rev3/f16_f18_checks.json

# 7. N4 — is the verifier actually a guard?  (mutates only a scratch copy)
python tmp_rev3/verifier_probe.py              -> tmp_rev3/verifier_probe.json
python tmp_rev3/verifier_probe2.py             -> tmp_rev3/verifier_probe2.json

# 8. N1 — the PDF defect
python -c "import pymupdf; d=pymupdf.open('manuscript/main.pdf'); print(d[23].get_text())"
python -c "import io; s=io.open('manuscript/main.tex',encoding='utf-8').read(); print(s.count(chr(92)*2+'%'))"

# 9. F20 / N10 — test count
python -m pytest tests/ -q                     # 105 passed, 1 warning

# 10. the paper's own guard
python gd/verify_numbers.py                    # "OK all 97 reported values ... all 7 semantic predicates hold"
```

Scratch artefacts: `tmp_rev3/*.json`, `tmp_rev3/pdf_discussion_clip.png`,
`tmp_rev3/git_status_start.txt`, `tmp_rev3/git_status_now.txt`,
`tmp_rev3/verifier_probe/` (throwaway copy, safe to delete).

---

### One-paragraph summary for the release decision

The round-2 fixes are honest: three CRITICAL findings were retracted rather than defended, and I
confirmed the retractions by recomputation, not by reading the author's JSON. Twelve more
findings are properly fixed, four are partly fixed, and one stated number has drifted. What
remains is small in number and large in consequence: a double-backslash typo that currently
destroys a sentence in the built PDF, one gate claim still contradicted by a two-line attacker,
one tautology presented as a measurement, and an abstract number that contradicts its own
section. All four are one-line to one-paragraph fixes. **Hold at C for this exact tree; B is
justified as soon as they are made and the PDF is rebuilt.**
