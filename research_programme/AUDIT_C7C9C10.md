# Independent audit of claims C7, C9, C10

Auditor: separate agent, no authorship of the code under test.
Repository: `D:\CodeProjects\research-paper`. Programme root: `research_programme`.
Script written for this audit: `research_programme/gd/audit_c7c9c10.py`
(captured output `research_programme/gd/_audit_out.txt`). It reads the artefact JSON
with plain Python/`numpy` and recomputes; it imports project modules only **after**
the arithmetic, to compare. No existing file was modified.

---

## Verdicts

- **C7 — OVERREACHES.** The 24-arm / 3,005-sample ablation arithmetic is exact and its provenance is real, but "verified over every sample of all six white arms" is 558/768 = 72.7 % of those samples, and the quoted control (arm count 12→8, rotor radius 2.12→6.40) appears as a value nowhere in either named artefact and cannot be reproduced from any real sample.
- **C9 — OVERREACHES.** The printed 1.000/0.667 is exact for the three-seed mean, yet the artefact's own `n` field says 128 while the 0.667 cells require 384, no single seed ever scores 0.667, "beating the oracle at four of six widths" is 2 of 6 on seed 0, the "one repeated volume" is a 4-/10-/2-/2-component mesh at four of the six widths, the 0.008 does not come from either named artefact, and `connectivity_all3.json` has no writer anywhere in the repository.
- **C10 — SURVIVES, with one presentational defect.** Every number in the claim itself reproduces exactly (0.875–1.000, max 0.016 over 54 arms, sd 0.0030, C = 1.00 floor, 78 % saturation); the only error is that "0.074–0.242" is a three-seed cell-mean range presented as an arm range.

*Arithmetic right ≠ claim significant.* C7 and C10 both have arithmetic that checks out to the last printed digit; what fails for C7 is coverage and the supporting control, and what passes for C10 is that its claim is narrow enough to be carried by the arithmetic. C9 is the one where the arithmetic itself is computed against the wrong population.

---

## C7 — descriptor blindness to fragmentation

### Claim as written

Matrix (`CLAIMS_EVIDENCE_MATRIX.md:160-165`):

> The descriptor suite … reduces each shape to its largest 26-connected component *before* computing any structural descriptor, so a fragmented shape and its repair receive **identical** descriptor vectors and a MAP-Elites archive collides them with probability 1.0.

Evidence (`:169-172`):

> Verified over every sample of all six white arms: the number of structural descriptors differing between describe(x) and describe(Π(x)) is exactly 0. Control showing the instrument is not inert: when a detached component is the largest part, descriptors do move (arm count 12→8, rotor radius 2.12→6.40).

Ablation (`:175-178`):

> Over 24 arms / 3,005 samples: shipped code gives **11/11** post-reduction descriptors identical in 100% of samples; with the reduction removed, **11/11 move**.

### What I recomputed

From `data/descriptor_ablation.json` directly (`arms.n_arrays` = 24, `arms.n_samples` = 3005):

| condition | descriptors that move | frac_identical |
|---|---|---|
| shipped `describe` | **0 of 11** | 1.000000 on every one of the 11, mean\|d\| = 0.0, max\|d\| = 0.0, n = 3005 |
| `describe_noreduce` | **11 of 11** | see below |

Ablated magnitudes, mean\|Δ\| / max\|Δ\| — all match the matrix to printed precision:

```
n_arms      0.573978   max  11.000000
rotor_r     1.033811   max  15.953678
arm_width   6.096026   max 134.174178
solidity    0.067401   max   1.903963
sym_score   0.022254   max   0.745568
hub_fill    0.914143   max   1.000000   <- weakest mover; the matrix's "hub_fill 0.914"
```

Synthetic arms in the same file: `res32` n_input 120 / n_fragmented 126 and `res48`
n_input 120 / n_fragmented 124, each giving shipped 0/11 and ablated 11/11.

The mechanism is where the matrix says it is: `gd/descriptors.py:124-128` collapses
to the largest 26-connected component *after* the nine pre-reduction descriptors
(`:113-123`) and *before* the eleven post-reduction ones (`:130-152`).

**Arithmetic verdict: the ablation is right.** Three things around it are not.

### Artifact internal consistency — four problems

**(1) Coverage is 72.7 %, not "every sample".**
`data/topo_stats.json` → `descriptor_invariance_audit.per_arm` has **12** arms
(6 `_white` + 6 `_gauss`), with n = 43–48 per arm, total **558 samples**.
`populations_s0.npz` holds 6 white arms × 128 = **768** white-arm samples.
558/768 = **72.7 %**. The cap is explicit at `gd/topo_stats.py:458`
(`descriptor_invariance_audit(npz_path, n_max=48)`), and the same function filters
keys to `_white`/`_gauss`, so the `raw` and `mean` arms are **never audited at all**.
The word "every" is false for the audience the sentence is written for.

**(2) "Eight structural descriptors" and "11/11 post-reduction" are different sets, unlabelled.**
The audit compares 8 names (n_arms, rotor_r, hub_r, hub_fill, ring_fill, arm_width,
solidity, sym_score). The ablation compares 11 (those 8 plus n_comp_top, z_center,
z_spread). The matrix states both numbers in adjacent sentences without saying which
population each covers.

**(3) The blind set is only part of the suite — and the excluded part is the fragmentation detector.**
Under the **shipped** `describe`, the nine pre-reduction descriptors do move when a
fragment is removed:

```
occ           frac_identical 0.426955   mean|d|   0.008129   max|d|    0.053040
n_vox         frac_identical 0.426955   mean|d| 266.359375   max|d| 1738.000000
n_comp3d      frac_identical 0.426955   mean|d|   9.484375   max|d|   62.000000
min_feature   frac_identical 0.430616   mean|d| 761.590551   max|d| 5769.000000
ext_x         frac_identical 0.820632   mean|d|   6.671875   max|d|   24.000000
ext_z         frac_identical 0.825957   mean|d|   7.906250   max|d|   25.000000
```

So the claim "reduces each shape … **before computing any structural descriptor**, so a
fragmented shape and its repair receive **identical descriptor vectors**" is true only
of the structural subset. `n_comp3d` — the descriptor whose whole job is to count
components — changes on 57.3 % of samples. A reader takes "identical descriptor vectors"
as "the suite cannot see fragmentation"; the suite can, in a third of its coordinates.

**(4) The control 12→8 / 2.12→6.40 does not exist as a value.**

- Numeric-leaf scan of `data/topo_stats.json` + `data/descriptor_ablation.json`
  (5,108 numeric leaves): **0** values equal 2.12 ± 0.005, **0** equal 6.40 ± 0.005.
  The only substring hits for "6.4" are `mean_abs_delta: 6.4723961453197` and
  `max_abs_delta: 6.4257499992464` — coincidences.
- Negative search over all **1,722 fragmented samples** in the ablation's own 24 arms:
  shipped `describe` changes `n_arms` **0** times (expected); ablated `describe_nr`
  changes it **622** times; the closest any sample comes to the quoted pair is
  `res32_k4_s0_gauss` sample 52 at **12→7** arms, rotor **4.716→4.213**
  (L1 distance 5.783 from 12→8 / 2.12→6.40).
- `cache32.npy` contains **0 fragmented shapes** of 2,313, so the control cannot come
  from the cache either.
- The ablation's own probe, `_fragmented_probe()` at `gd/desc_ablation.py:77-86`
  (two blobs of 216 and 27 voxels), gives ablated **2** arms → shipped **12** arms,
  rotor **17.819 → 3.536** — the **opposite direction** to the quoted example.
- The only control actually recorded anywhere is `descriptor_shift_note`:
  "n_arms 4 vs 4, rotor_r 7.778 vs 7.778, solidity 0.758 vs 0.758" — which shows no
  movement at all, i.e. it demonstrates a *failure* to demonstrate anything.

The control's job is to prove the instrument is not inert. The evidence supplied for
that job is unattested by the artefacts and unreproducible from the data.

### Provenance — real

`gd/topo_stats.py:830` sets `--out` default to `os.path.join(DATA,"topo_stats.json")`
and dumps at `:914`; `gd/desc_ablation.py:262-263` writes `descriptor_ablation.json`.
The ablation is genuinely behavioural, not a text edit of a report: `:69`
string-replaces the reduction block, `:71` `exec(compile(...))`s the result, and
`:89 _assert_ablation_is_behavioural` raises on three named defeat modes (no-op line,
inverted unrelated descriptor, re-widened `v`). This is the strongest part of C7.

### Judgement

**Arithmetic: correct. Claim: overreaches.** The MAP-Elites collision result and the
"11/11 identical" core are sound and independently confirmed. What fails: the coverage
sentence ("every sample", actually 72.7 % and silently dropping two samplers), the
scope of "identical descriptor vectors" (11 of 20 coordinates, not all), and — most
seriously — the control, which is the only thing standing between this result and an
untested instrument. A review should not accept the control on the strength of the
manuscript sentence alone.

---

## C9 — the constant arm and frac_single

### Claim as written

Matrix (`CLAIMS_EVIDENCE_MATRIX.md:230-235`):

> The constant arm scores 1.000 single-component at k = 2 — exactly the corpus value — and 0.667 at k = 4, 32, 64, beating the oracle at four of six widths while emitting one repeated volume with distinct-array fraction 0.008 (1/128 distinct at every width).

Manuscript (`manuscript/main.tex:813-816`) says the same in prose.

### What I recomputed

`data/connectivity_all3.json` → `gen.<arm>.frac_single_component`:

```
k    mean        gauss       raw         white       recon_val
2    1.000000    0.617188    0.546875    0.588542    0.749699
4    0.666667    0.591146    0.601562    0.609375    0.569996
8    0.000000    0.570312    0.429688    0.494792    0.516245
16   0.000000    0.520833    0.390625    0.393229    0.559968
32   0.666667    0.505208    0.255208    0.356771    0.853590
64   0.666667    0.546875    0.179688    0.263021    0.678299
```

The constant-arm column is **1.000000 / 0.666667 / 0.000000 / 0.000000 / 0.666667 /
0.666667** — the printed 1.000 and the printed triple 0.667 are numerically correct
**as a three-seed mean**.

### Artifact internal consistency — six problems

**(1) The 0.667 cells are computed over 384 samples while the artefact says n = 128.**
`gen.n` is `128.0` in every row. 0.666667 × 128 = **85.3333**, not an integer; 0.666667
× 384 = **256.0000** exactly. So the `n` field misdescribes the population. I rebuilt
the aggregate from the per-seed files — `data/connectivity.json` (seed 0) and
`data/connectivity_s12.json` (seeds 1, 2) — and `all3` equals `mean(seed0, seed1,
seed2)` with **max |Δ| = 0.000e+00**. The pooling arithmetic is exact; only the
declared denominator is wrong.

**(2) No single seed ever scores 0.667, and "four of six" is 2 of 6 on the seed C9's own artefacts use.**

Constant arm per seed:

```
k=2    [1.0, 1.0, 1.0]
k=4    [1.0, 1.0, 0.0]
k=8    [0.0, 0.0, 0.0]
k=16   [0.0, 0.0, 0.0]
k=32   [0.0, 1.0, 1.0]
k=64   [0.0, 1.0, 1.0]
```

On **seed 0** — the seed that `populations_s0.npz`, `repair_all.json` and C10's declared
scope all use — the constant arm is 1, 1, 0, 0, 0, 0 against gauss
0.593750 / 0.531250 / 0.578125 / 0.546875 / 0.476562 / 0.492188, i.e. it beats the
oracle at **2 of 6** widths. It is "four of six" only on the three-seed mean. The
sentence mixes cohorts inside one clause: an artefact-level mean statistic is used to
make a per-width claim about what "the constant arm scores."

The second named artefact agrees with seed 0, not with the mean. From
`data/repair_all.json` `before.frac_single`, constant arm: **1.000 (k=2), 1.000 (k=4),
0.000 (k=8), 0.000 (k=16), 0.000 (k=32), 0.000 (k=64)** → 2 of 6.

**(3) "One repeated volume" is a fragmented volume at four of six widths.**
The distinctness half is exactly true: `data/topo_yield.json` gives n_distinct = 1 and
distinct_frac = **0.0078125** at every width. But n_single = 128/128 only at k = 2 and
k = 4; at k = 8, 16, 32, 64 it is **n_single = 0, frac_single = 0.0**. `repair_all.json`
confirms with component counts on that repeated volume: ncomp_mean **1.0 (k2), 1.0 (k4),
4.0 (k8), 10.0 (k16), 2.0 (k32), 2.0 (k64)**, voxels 493/436/351/386/589/636,
empty_frac 0.0 throughout. The rhetorical point — "a generator that repeats one volume
inherits whatever that volume scores" — is correct in principle, but at four of six
widths it inherits a score of *zero*, because the volume it repeats is in pieces. The
claim's force comes precisely from the inherited score being high.

**(4) The named evidence does not contain the 0.008, and one artefact has no producer.**

- `connectivity_all3.json` and `repair_all.json` contain **no** `distinct` /
  `n_unique` / `S_dup` key. The 0.008 lives in `data/topo_yield.json`, which is a C16
  artefact, not an artefact listed under C9.
- **No committed script writes `connectivity_all3.json`.** `gd/connectivity.py:138`
  defaults `--out` to `"connectivity.json"` and `:207` writes
  `os.path.join(DATA, args.out)`. I enumerated every `.py` under the programme root:
  all 17 other files mentioning `connectivity_all3` are readers
  (`gd/audit_c3c4c5.py`, `gd/exact_perm_p.py`, `gd/seed_width_decomp.py`,
  `gd/fig_res48.py`, `gd/sec_res48.py`, `gd/tab_res48.py`, `gd/which_rho.py`,
  `gd/verify_numbers.py`, `gd/verify_perm_independent.py`, `gd/add_r4_table.py`,
  `gd/make_acceptance.py`, `gd/audit_deliverables.py`, and the `tmp_rev2/`,
  `tmp_rev3/` scratch scripts). `gd/audit_c3c4c5.py:274-277` already runs this exact
  check and asserts a writer exists — that assertion is currently satisfiable only
  trivially, by a file that merely mentions the name.
- `git log -- research_programme/data/connectivity_all3.json` shows a single commit,
  `2457c2c` ("replicate the whole ladder at 48^3 …", 2026-11-29 04:48). No pooling
  script was ever committed.

**(5) The three artefacts for this claim disagree by up to 0.666667.**

Across the 24 (k, arm) cells, `connectivity_all3`, `repair_all` and `topo_yield` agree
in only **3 of 24** (k2_mean, k8_mean, k16_mean).

```
k=32 mean : connectivity_all3 0.666667  vs  repair_all 0.000000   Δ = 0.666667
k=64 mean : connectivity_all3 0.666667  vs  repair_all 0.000000   Δ = 0.666667
k=4  mean : connectivity_all3 0.666667  vs  repair_all 1.000000   Δ = 0.333333
k=64 white: connectivity_all3 0.263021  vs  repair_all 0.421875   Δ = 0.158854
k=2  white: connectivity_all3 0.588542  vs  repair_all 0.437500   Δ = 0.151042
```

The cause is documented (`gd/stage_a_pop.py:39`: `populations_s0.npz` is a different
q(z|x) draw from `connectivity_all3`), which makes it a legitimate difference between
two cohorts — but `data/topo_yield.json`'s `record_vs_archive` declares the total spread
as `d_frac_single_max = 0.242188`, which **understates the measured worst gap by 2.75×**.
The manuscript's disclosure does not cover a discrepancy of that size between artefacts
it cites side by side.

**(6) The corpus reference row used for "exactly the corpus value" is corrupted.**

Recomputed from `data/cache32.npy` with `gd/splits.py::load_split` (train 1,482 /
val 831, overlap 0, union 2,313 = whole cache, so the split is clean):

```
recomputed occ_mean : train 0.030438710   val 0.029975423
artefact occ_mean   : train 0.029975000   val 0.029975000
|Δ train| = 0.000463710        |Δ val| = 0.000000423
```

`reference.corpus_train.occ_mean` is a **byte-identical copy of the val figure**. All
other train fields (ncomp_mean 1.0, p90 1.0, frac_single 1.0) do match my recomputation,
so only that field is wrong — but it is the field that says "exactly the corpus value",
and it is the same in `connectivity.json` and `connectivity_s12.json`, so the defect
entered upstream of the pooling.

### Provenance

`connectivity_all3.json` — **no producer found**. `repair_all.json` — real
(`gd/repair_all.py:139-140`). `topo_yield.json` — real (`gd/topo_yield.py:176-177`).
The regenerating command in the matrix ("as C1, C8") produces
`connectivity.json` (one seed) and `repair_all.json`, **not** `connectivity_all3.json`;
the pooling step that makes `all3` out of `connectivity.json` +
`connectivity_s12.json` is unowned.

### Judgement

**Arithmetic: correct for the mean, wrong for the population it is attributed to.
Claim: overreaches.** The printed digits are real numbers from a real file. But the
sentence asks the reader to believe four things the artefact does not support: that `n`
is 128 when the mean needs 384; that the constant arm "scores 0.667" when no seed does;
that it beats the oracle at four of six widths when the seed-matched artefacts say two
of six; and that the repeated volume is a single connected body when component counts
say 4, 10, 2, 2. Plus the named evidence lacks the diversity figure it is credited with,
and the primary artefact has no writer.

---

## C10 — "severe free-running collapse does not reproduce"

### Claim as written

Matrix (`CLAIMS_EVIDENCE_MATRIX.md:461-466`):

> At 32³ on this corpus, distinct-array fractions are 0.875–1.000 and the constant emitter is rejected by the distributional battery, so "severe free-running collapse" is not the phenomenon here.

Manuscript (`manuscript/main.tex:1058-1065`):

> distinct-array fractions for legitimate samplers span 0.875–1.000, mean pairwise IoU spans 0.074–0.242, and the constant emitter is cleanly rejected (distinct ≈ 0.008, pairwise IoU 1.000). … every legitimate arm at every analysable cluster has C<0.10 (maximum 0.016 over all 54 arms, standard deviation 0.0030 over those same arms) … The identifiability-gap ratio saturates in the same way (78% of clusters take the extreme value).

Scope note: the matrix records seed s0 and `verified-negative` status.

### What I recomputed

Everything below is recomputed from `data/analysis_results.json` (`outcomes`,
`truncation`) and `data/dist_fidelity.json` with plain Python.

| quantity | manuscript | recomputed | verdict |
|---|---|---|---|
| distinct-array, legitimate arms, min | 0.875 | **0.875000** (`k2_s1_white`) | exact |
| distinct-array, legitimate arms, max | 1.000 | **1.000000** | exact |
| C maximum over 54 arms | 0.016 | **0.015994094488188976** | exact |
| C sd over those same arms | 0.0030 | **0.00297304749627310** | exact (Δ 4.337e-19) |
| degenerate floor | 1.00 | **1.0** in all 18 constant cells | exact |
| constant distinct-array | ≈0.008 | **0.0078125** | exact |
| constant pairwise IoU | 1.000 | **1.000000** | exact |
| RIG saturation | 78 % | **14/18 = 0.7778** | exact |
| mean pairwise IoU range | 0.074–0.242 | **0.061340–0.255962** (arms) | **MISMATCH** |

The 54-arm cohort is exactly "arms in {gauss, raw, white}", 18 cells × 3 samplers, with
the constant arm and the truncation arms excluded. Reproducing that membership is what
makes the sd land at 2.97e-3 rather than, say, 0.41 (which is what pooling the constant
arm in would give). The exclusion is deliberate and correct, and `sd_primary_only`
(0.002494845) separately confirms the white-only variant. `_no_collapse = true` is
consistent with `max < 0.10`.

The separation is large and real: degenerate floor 1.00 vs legitimate max 0.015994,
a **62.5×** gap. The "distributional battery rejects it" statement also holds
directionally — `data/dist_fidelity.json` `res32_k2_s0_mean` has `degenerate: true`,
`spread_ratio_median: 0.0`, `sd_ratio_min: 0.0`, `energy_distance: 6.241485` against
4.864–11.600 for the other arms.

### The one defect

**"mean pairwise IoU spans 0.074–0.242" reports a cell-mean range as an arm range.**

```
per-ARM range (n=54)                : 0.061340 (k64,s0,white) – 0.255962 (k2,s0,gauss)
per-(k,arm) 3-seed CELL-MEAN (n=18) : 0.073700 (k64,raw)       – 0.241526 (k2,gauss)
```

0.0737 and 0.2415 match the printed 0.074 and 0.242 to three decimals, so the number is
not invented — it is the cell-mean range. But the same sentence quotes 0.875, which is
an **arm-level** minimum (the cell-level minimum over the same 18 cells would be
0.901042). The sentence therefore mixes two aggregation levels in one clause, and the
arm-level IoU range is materially wider: **0.061–0.256**, not 0.074–0.242.

### Provenance

`data/analysis_results.json` — **real**: `gd/analyze.py:1663` sets `--out` default to
`os.path.join(DATA,"analysis_results.json")`. However the matrix's stated regenerate
command is `python analyze.py`, and `research_programme/analyze.py` **does not exist** —
the correct command is `python gd/analyze.py`. `data/dist_fidelity.json` exists and is
internally consistent, but covers **1 of 24 (k, arm) cells** (4 entries, all
`res32_k2_s0_*`, n = 64 each). The reported claim is stated over the whole k-sweep;
its distributional half is evidenced at one cell only. That is a coverage limit on the
supporting battery, not an error in any number.

### Judgement

**Arithmetic: correct. Claim: significant, and it survives.** This is the cleanest of
the three. The headline is a negative result stated narrowly ("severe collapse is not
the phenomenon here"), every figure under it reproduces, the criterion is explicitly
declared saturated and the paper says so rather than converting saturation into support
(`main.tex:1063-1065`) — which is the honest handling. The defects are: one aggregation
level mislabelled in a range, and a regenerate path that points at a file that does not
exist. Neither moves the claim.

---

## What I could not check

1. **No producer was executed.** Running `gd/topo_stats.py`, `gd/desc_ablation.py`,
   `gd/repair_all.py` or `gd/analyze.py` would retrain or re-decode and rewrite the
   artefacts, which the rules forbid. So "the script produces this artefact" is verified
   by reading the write call and the output path, not by running it and hashing.
2. **The C7 control 12→8 / 2.12→6.40 cannot be traced to any source.** I scanned every
   numeric leaf of both named artefacts (0 hits), searched all 1,722 fragmented samples
   of the ablation's own 24 arms, brute-forced two-blob constructions, and searched
   `cache32.npy`. `git log -S "2.12"` was started and killed after 120 s because it is
   too slow on this repository, so "not in history" is a search result, not a proof.
   Whether the control was ever measured — and if so on what population — I cannot say.
3. **How `connectivity_all3.json` was aggregated is unrecoverable**, because no script
   writes it. I verified only that it equals `mean(connectivity.json,
   connectivity_s12.json)` to 0.000e+00, which fixes the arithmetic but not the custody.
4. **Which q(z|x) draw C9 intends** where it cites `connectivity_all3` (all3) alongside
   `repair_all` (populations_s0) cannot be settled from the artefacts — they differ by
   up to 0.666667 and both are declared valid for their own cohort. The manuscript does
   not say which one the sentence is about.
5. **The 0.008 in C9's statement** has no home in either artefact named under C9; it is
   a `topo_yield.json` figure. I could not determine whether the matrix line intends
   `topo_yield` as an implicit third source.
6. **I did not audit the MAP-Elites archive itself** (the "collides with probability
   1.0" half of C7). I verified the descriptor-identity premise, not the downstream
   archive behaviour; the latter would need the archive artefacts, which are outside the
   evidence the matrix names for C7.

---

## Test-suite state at audit time

Final state, from `research_programme/`, on the working tree as it closed:

```
python -m pytest tests -q
241 passed, 1 skipped, 1 warning in 279.26s
```

**Green.** Nothing in this audit touches the suite: I added only
`gd/audit_c7c9c10.py` and this report, and modified no existing file.

For the record, an intermediate run in the same session was **not** green —
`1 failed, 240 passed, 1 skipped` — and the failure was a sibling agent's in-flight
edit, not mine:

```
tests/test_documented_counts.py::test_every_per_file_test_count_is_true
AssertionError: a per-file test count has drifted:
  CLAIMS_EVIDENCE_MATRIX.md: says test_retractions.py has 23 tests, it has 24
```

`git show HEAD:research_programme/tests/test_retractions.py` had 23 `def test_`
functions while the working copy had 24 (one added:
`test_the_seed_width_decomposition_exhausts_the_variance_and_is_not_a_seed_effect`),
and `CLAIMS_EVIDENCE_MATRIX.md:638` still said "23 tests". Excluding only that gate
gave `240 passed, 1 skipped, 1 deselected`. The owning agent has since updated the
matrix and the gate now passes; the final full run above is the proof.

This is recorded rather than repaired: the fix belonged to whoever owned the
uncommitted edit, and this audit is forbidden from modifying existing files.