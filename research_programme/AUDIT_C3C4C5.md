# Adversarial audit — claims C3, C4, C5

Independent recomputation from raw artefacts. Script: `gd/audit_c3c4c5.py` (new file; reads
JSON and computes with numpy/plain Python; imports no project analysis module for arithmetic).
No existing file was modified. Numbers below are that script's output.

**Verdicts**

- **C3 — OVERREACHES.** Every per-width mean reproduces to rounding, but "strictly worse than
  the oracle at every width" is false in its own artefact (k=4), and its ρ = −0.96/−0.97 are
  Pearson values inside a sentence whose statistic is Spearman (−0.94).
- **C4 — OVERREACHES, with one BROKEN provenance link.** All ten Table 2 cells reproduce
  exactly; the matrix's supporting comparison quotes the *unmatched* gap 0.464 [0.430, 0.497]
  instead of this control's matched gap 0.3609 [0.3378, 0.3841], and uses a lower bound (0.094)
  as if it capped selection optimism; the named regenerate command cannot produce the numbers.
- **C5 — SURVIVES.** Counts sum to N, all eight stored metrics reproduce to 0.00e+00, two
  arrangements with identical counts differ 1 vs 2 components, and the permutation witness
  reproduces exactly.

---

## C3 — "The learned samplers are strictly worse than the oracle at every width and degrade further with width (ρ = −0.96 raw, −0.97 white)"

*(matrix lines 73–75; manuscript §6.2, main.tex:549–554)*

**Per-width means, recomputed from `data/connectivity_all3.json` rows** (`gen.<arm>.frac_single_component`):

| arm | k=2 | k=4 | k=8 | k=16 | k=32 | k=64 |
|---|---|---|---|---|---|---|
| raw | 0.546875 | 0.601562 | 0.429688 | 0.390625 | 0.255208 | 0.179688 |
| white | 0.588542 | 0.609375 | 0.494792 | 0.393229 | 0.356771 | 0.263021 |
| oracle | 0.617188 | 0.591146 | 0.570312 | 0.520833 | 0.505208 | 0.546875 |

Against the matrix's cited 0.547/0.602/0.430/0.391/0.255/0.180, 0.589/0.609/0.495/0.393/0.357/0.263
and 0.617/0.591/0.570/0.521/0.505/0.547: max |Δ| = 4.4e-4, 4.6e-4, 3.1e-4 — 3-dp rounding. **Match.**

**"At every width" is false.** At k=4, raw = 0.601562 and white = 0.609375 both **exceed** the
oracle's 0.591146. That is 2 of 12 arm×width comparisons inverted. `main.tex:549–554` already
says "worse than the oracle at five of six widths" and states the k=4 exception explicitly; the
matrix row contradicts the manuscript it indexes.

**ρ.** Exact Spearman over all 720 orderings (average ranks for ties): raw **−0.942857**, white
**−0.942857**, oracle **−0.828571**, with two-sided inclusive permutation p = 12/720 = **0.016667**
(raw, white) and 42/720 = **0.058333** (oracle) — reproducing `main.tex:528–534`. The cited
−0.96 / −0.97 are **Pearson on log₂k**: **−0.956236** and **−0.972266**. Unattainable as Spearman
regardless: on six points without ties the only attainable |ρ| are 1 − s/35, and the nearest to
0.96 and 0.97 is 0.9714, so neither digit is a possible rank correlation. The manuscript calls
this statistic Spearman everywhere, which is correct for −0.94 and wrong for −0.96/−0.97.

**Internal consistency.** No derived summary fields exist on the arms, so I tested the
constructive relation instead: `connectivity_all3` is the exact per-k 3-seed mean of
`connectivity.json` + `connectivity_s12.json`, max |Δ| = **0.00e+00**; and in every cell
frac_single + frac_ncomp_gt1 + empty_frac = 1.0, with n·frac_single integral on the per-seed
files. **The artefact is sound.**

**Provenance — broken.** "Regenerate as C1" means `python gd/connectivity.py --res 32 --nsamp 128
--seeds 0 1 2` then `gd/topo_figures.py`. `gd/connectivity.py:138` defaults `--out` to
`connectivity.json` and `:174` writes a per-seed `"seed"` field, so that command emits an 18-row
per-seed file; `connectivity_all3.json` is a 6-row file with `"seed": null` and no tags. **23
scripts under `gd/` mention the file and not one opens it for writing** (all are `json.load`); it
entered git in `2457c2c` alongside the per-seed files with no averaging script. The aggregation
is real and independently checkable, but no committed command produces it.

---

## C4 — "Re-selecting each arm's threshold so its occupancy equals the corpus's does not close the gap"

*(matrix lines 86–94; manuscript Table 2 main.tex:576–590, §6.3 main.tex:596–601)*

**Recomputation.** I re-selected the threshold myself as argmin |occ(t) − 0.0299754| over the
`Q1_matched_occ` sweep in `data/repair.json` and read frac_single there. That reproduces every
stored `*_matched` entry and all ten Table 2 cells to 0.00e+00:

| arm | k=4 | k=8 | k=16 | k=32 | k=64 |
|---|---|---|---|---|---|
| reconstruction | 0.406250 | 0.617188 | 0.617188 | 0.820312 | 0.820312 |
| Gaussian oracle | 0.648438 | 0.640625 | 0.664062 | 0.625000 | 0.617188 |
| thr (recon / gauss) | −0.50 / −0.60 | −0.40 / −0.55 | −0.30 / −0.35 | −0.30 / −0.60 | −0.20 / −0.45 |

Table 2 prints 0.406/0.617/0.617/0.820/0.820 and 0.648/0.641/0.664/0.625/0.617. **Exact.**

**Internal consistency.** `topo_stats.matched_occupancy` per_k agrees with the raw sweep to
0.00e+00, and its stored means equal mine: oracle deficit **0.3609375**, reconstruction
**0.34375**. Minor note: the stored ci95 is a bootstrap interval ([0.346875, 0.375], width
0.0281) which is narrower than the Student-t interval over 5 clusters ([0.337778, 0.384097],
width 0.0463); means agree exactly, so this is a reporting choice, not an error.

**The claim overreaches in two measurable ways.**

1. *Wrong row quoted.* Matrix line 93–94 compares 0.094 against "the oracle-vs-corpus gap (0.464
   [0.430, 0.497])". That number is
   `topo_stats.connectivity.arms.gauss.deficit_vs_corpus` = 0.4635417, ci95 [0.4296875,
   0.4973958] — the **unmatched** (logit>0, seed 0, 6 clusters) deficit. This control's gap is
   **0.3609375 [0.337778, 0.384097]**. The two intervals **do not overlap**. Occupancy matching
   closes 0.463542 − 0.360938 = **0.102604, i.e. 22.1%** of the gap. So "does not close the gap"
   is directionally true but should read "does not account for most of it — about a fifth".
2. *Direction of the bound.* `held_out_control` states `what_is_reported_instead`: "split-half
   reliability of frac_single: a **LOWER** bound on selection optimism, since the threshold is
   additionally fitted", with `threshold_reselection_possible: false` and every row's
   `optimism_lower_bound = 0.0`. `max_p95_abs_dev = 0.09375` reproduces the matrix's "0.094".
   A lower bound cannot cap optimism; the inference "smaller than the gap, therefore selection
   cannot explain the gap" requires an upper bound. As written, the argument is invalid even
   though its conclusion happens to be true.

The conclusion *is* true, on better evidence that the matrix does not cite: `data/thr_heldout.json`
re-selects the threshold on half the held-out set and reads the other half, giving optimism mean
**+0.004223** (worst +0.028913) for reconstruction and **−0.000202** (worst +0.004842) for the
oracle — reproducing `main.tex:1777–1779`. Against a 0.361 deficit, a worst-case +0.029 optimism
genuinely cannot explain it.

**Provenance — broken.** Matrix "Regenerate: `python gd/robust.py`" and Evidence
"`data/robustness.json`". `gd/robust.py` writes only `A_threshold`/`C_oracle`/`B_resolution`, the
string "matched" never appears in it, and `robustness.json`'s keys are
`['A_threshold','B_resolution','C_oracle','nsamp','res','seed','thresholds']` with no matched or
deficit field. Real chain: `data/repair.json` (`gd/repair.py:190–201` sweep, `:198–200` argmin →
`Q1_matched_occ`) → `data/topo_stats.json` (`gd/topo_stats.py:197–222` `analyse_matched_occ`,
wired at `:855`). Two of three cited links are wrong.

---

## C5 — "No scalar of (TP, FP, FN, TN) separates predictions with equal counts and different component counts"

*(matrix lines 100–105; Proposition 1, main.tex:317–343, witnesses :345–372)*

**Recomputation from `data/arrangement_witness.json`** (grid 32³, N = 32768; ground truth ncomp 2,
3840 occupied):

- `bridged` and `decorated` share counts **{tp:3840, fp:1, fn:0, tn:28927}**, summing to 32768.
- All eight stored metrics reproduce to **0.00e+00** from those counts: accuracy 0.999969482421875,
  IoU = precision 0.9997396511325176, Dice = F1 0.9998698086186695, recall 1.0,
  specificity 0.9999654314159292, balanced accuracy 0.9999827157079646.
- Component counts differ: **1 vs 2**. Max metric difference between the two arrangements:
  **0.00e+00**.
- The witness is not trivially insensitive: the fp=5 control registers accuracy
  0.999847412109 ≠ 0.999969482422, so the battery does respond to *volume*.
- Permutation witness: 644 voxels, counts_scattered = counts_slab = {tp:0, fp:644, fn:644,
  tn:31480}, recomputed accuracy **0.960693359375**, IoU 0.0, Dice 0.0, components **506 vs 1**,
  and 506 ≤ 644 so the count is feasible.
- Independent brute force on a 3×3×3 toy: two 3-voxel predictions, counts (0, 3, 9, 15) both,
  components 1 vs 3, accuracy 0.555556 both, IoU 0.0 both. No function of the counts can separate
  them, which is the proposition stated as a tautology.

**Internal consistency.** Every row's counts sum to N, every derived metric matches its counts,
and the file's own `checks` block (confusion_counts_identical, every_metric_identical,
component_count_differs) agrees with my recomputation. **Sound.**

**Provenance — real.** Proposition 1 with `\label{prop:arrangement}` and its proof is in
`main.tex:317–343`; the witnesses at `:353` and `:365–366` quote exactly 0.999969/0.999740/0.999870
and 0.960693 with 506 components; `gd/arrangement_witness.py` exists and writes the artefact;
`MATH_NOTES.md:660` is "Proposition 7.4 (no confusion-matrix metric can detect topology)" inside
§7 at `:589` — the citation is accurate. This is a proof, not a measurement, and the matrix labels
it so.

**Is it important?** Yes, and it is the strongest item here: it is a statement about the *shape*
of the functional, so no reweighting of accuracy/IoU/Dice/precision/recall/F1 escapes it. Its
honest limit — stated correctly in the matrix — is that it covers only that family, not every
possible topological metric.

---

## What I could not check

1. **The per-sample values beneath the means.** I did not re-run any sampler, decoder or
   checkpoint pass (no GPU work), so I verified the *arithmetic* from the stored per-sample
   fractions and their exact 3-seed aggregation, not that those fractions describe the volumes
   they were computed from.
2. **The provenance of `connectivity_all3.json`'s averaging step.** No committed script writes it;
   I established what it equals (the exact 3-seed mean) and when it entered git (`2457c2c`), but
   I cannot say which uncommitted step produced the file.
3. **Whether `gd/repair.py` and `gd/robust.py` regenerate their artefacts bit-identically today.**
   I read their code paths and compared fields; I did not execute them (that would re-run training
   and decoding). The C4 provenance verdict rests on what the scripts *write*, which is decisive
   because `robust.py` has no matched-occupancy code path at all.
4. **The bootstrap CIs in `topo_stats.json`.** I recomputed the means exactly but not the
   bootstrap resampling, so the narrower width of the stored interval versus Student-t is
   reported, not adjudicated.
5. **`main.tex:550`'s "p = 0.005".** It is not the permutation p (12/720 = 0.0167) but the
   asymptotic t-approximation (0.004805, df = 4). I flag it as an internal inconsistency in §6.2 —
   two conventions for the same statistic, unlabelled — but it is a third statistic, not a
   fabricated one, and it is outside the three claims assigned to me.

---

## Verification of this audit's own tooling

A recomputation is worth nothing unless its checks can fail. Evidence, all reproducible:

- **Determinism.** `python gd/audit_c3c4c5.py` twice gives byte-identical output; all 130 numeric
  lines stable across runs taken an hour apart while other agents were editing the tree.
- **The checks are live (mutation test).** `python gd/_redgreen_c3c4c5.py` copies the real
  artefact to a temp dir, breaks exactly one thing, and requires a complaint:
  shifting every frac_single by +0.01 → CAUGHT ("per-width means … max delta 1.02e-02");
  making frac_single + ncomp_gt1 + empty ≠ 1 → CAUGHT (names the offending cell k=8 raw);
  breaking all3 = 3-seed mean for one cell → CAUGHT ("max delta 4.68e-01"). **3/3.**
  An earlier version of this harness reported "MISSED" for the second mutation; that was a wrong
  expected-substring in the harness, not a dead check, and the fix is recorded here so the
  distinction is auditable.
- **The audit is independent.** Checked against the parsed AST, not the source text: it imports
  only numpy/json/math/os/sys/itertools, and no `gd.*`, `stage_a`, `topo_stats`, `repair`,
  `robust`, `connectivity` or `scipy`. (The first version of this test did a substring search and
  failed on its own docstring — the test was wrong, and it was rewritten to parse imports.)
- **Proposed pytest file.** `gd/_proposed_test_audit_c3c4c5.py` (6 tests, **all passing**) encodes
  the above as assertions. It is deliberately NOT in `tests/`: adding it changes pytest's collected
  count, and `test_documented_counts.py` polices that count against
  `state.json`/`FINAL_ACCEPTANCE.md`/`CLAIMS_EVIDENCE_MATRIX.md`, which my brief forbids me to edit.
  Install it by moving it into `tests/` **together with** the count updates; the three edits are
  one atomic change.

**Project suite status (not a result of this audit).** The suite is green:
`python -m pytest research_programme/tests -q` → **241 passed, 1 skipped** (242 collected), exit 0,
262 s. Two qualifications, both honest: (i) the tree was being edited by another agent throughout
this session — collected count moved 232 → 238 → 241 → 242 and `main.pdf`, `main.tex`, `state.json`,
`FINAL_ACCEPTANCE.md` and `tests/test_retractions.py` were all rewritten live — so this green run
reflects the tree at 21:47, not at the start; (ii) my two files contribute **zero** collected tests,
so this suite was never evidence about my work, which is why the mutation and determinism evidence
above exists.