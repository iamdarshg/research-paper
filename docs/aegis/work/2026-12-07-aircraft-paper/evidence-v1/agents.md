# agents.md — what has to be true before this paper can be submitted

Written 2026-12-06. This file is the operating contract for the rewrite. It is not a
roadmap of everything that could be done; it is the minimum set of things that must be
**built, run, and measured** for the paper to be publishable this week.

---

## 1. The subject, fixed

The paper is:

> **Toward Generative Design of Aircraft-Like Structures with Diffusion Models and
> CFD-Informed Evaluation**

Three load-bearing ideas. The name may change. These may not.

1. **A latent generative pipeline.** Aircraft voxel geometry → VAE encoder → continuous
   latent → diffusion over that latent → decoder → voxel geometry. It must be shown to
   produce shapes that a person would recognise as aircraft.
2. **CFD-informed evaluation.** Generated geometry is scored by an aerodynamic solver, and
   that score is available to the design loop — not distributional similarity pretending to
   be engineering merit.
3. **Conditioning.** A structured vector steers the generator toward a *stated flight
   regime*, and the steering must be **measurable**.

The acceptance bar the user set, verbatim:

> "the idea requested needs validation that the pipeline produces real results, not just
> valid topologies; it should [produce] a real aircraft looking thing which actually
> optimises the characteristics as per the input flight regime."

So the paper is not allowed to conclude "the pipeline works". It has to conclude, with
numbers, that **conditioning on a flight regime moves the generated population toward that
regime**, that the moved population still looks like aircraft, and that an independent
aerodynamic evaluation agrees the movement is real.

**Out of scope, permanently.** Topological integrity, metric blindness, the validity screen,
the identifiability gap, latent-spectrum analysis. Those are finished negative results. They
appear only as *why* voxel-accuracy is the wrong objective for a CFD-informed loop — one
paragraph, with a citation to our own measurements, never as the destination.

---

## 2. What already exists (verified, do not rebuild)

| Asset | Where | State |
|---|---|---|
| Corpus geometry | `data/aircraftverse_2k/voxels/*.npy` | 2,313 files, 96³ float32, binary, mean occ 0.0163 |
| Corpus manifest | `data/aircraftverse_2k/aircraftverse_manifest.jsonl` | 2,000 records, 51.9 MB |
| **Measured performance** | manifest `performance` key | **16 fields on all 2,000**: `Hover_Time`, `Max_Speed`, `Mass`, `Power_MFD`, `Power_MxSpd`, `Distance_MxSpd`, `Max_Distance`, `Speed_MFD`, `Max_uc_at_MFD`, four `*_ratio_*`, `Interferences` |
| **Design parameters** | manifest `design_spec.parameters` | 30–182 per design (median 35), 16 optimisation kinds (`arm_length`, `wing_span`, `fuselage_length`, …) |
| Component specs | manifest `design_spec.components` | 17 types; `Motor`/`Propeller` 12,520 instances → rotor count recoverable |
| VAE + unconditional DDPM | `runs/res32_k{2,4,8,16,32,64}_s{0,1,2}/` | 18×`vae.pt` + 18×`diff_white.pt`, all present |
| Training stack | `gd/stage_a.py` | `train_vae` ~53 s/25 epochs; `train_diffusion(Z,k,seed,steps=200,iters=6000,hidden=512,depth=4)` |
| LBM solver | `CLI/advanced_lbm_solver.py`, `CLI/lbm_utils.py`, `CLI/cfd_simulator.py` | D3Q27, force coefficients against `ref_area`, Mach→lattice velocity |
| OpenFOAM route | `gd/gate_g7_*.py`, OpenFOAM 2406 in WSL | **reference is not grid-converged** — see §5 |
| Split | `data/split_train.npy`, `data/split_val.npy` | 743 families, 1,482 train / 831 val, family-disjoint |
| Geometry↔physics join | manifest `source_id` = voxel filename stem | **0 manifest rows lack a voxel**; 313 voxels lack a manifest row and must be excluded |

**313 voxels have no manifest row** (`design_11709`, …). They carry no performance data, so
they cannot be used in any conditioned experiment. Exclude them and say so in the dataset
section.

---

## 3. The four things that must be built

Scopes are disjoint. A worker touches only its own files.

### WP1 — `gd/regime.py` → `data/regime_targets.json`
**Owner of:** the definition of "flight regime", the regime score, **and the performance
predictor that makes the score applicable to new geometry.**

- Join manifest performance to voxel files by `source_id`; write the 2,000×16 table.
- Define the regime vector **from measured fields only**: normalised
  `(Hover_Time, Max_Speed, Mass, Power_MFD, Distance_MxSpd)`, each z-scored on the training
  split only, so no statistic leaks across the family split.
- Define a **scalar regime score** `S(design, target) ∈ [0,1]` with a written formula:
  `S = exp(-0.5 * mean_j ((z_j - t_j)^2))` over the 5 normalised fields. It is exactly 1.0
  at the target and monotone decreasing in distance. Write both the formula string and the
  Python in the JSON.
- **The predictor — this is the load-bearing part.** A generated shape has no measured
  performance, so `S` cannot be evaluated on it directly. There is no CFD substitute for a
  full mission analysis, so the honest instrument is a *geometry→performance* regressor
  trained on the 2,000 real airframes:
  - Features: the block-max-pooled 32³ occupancy (compressed by PCA to ≤64 components, fit
    on train only), plus structural descriptors already implemented in
    `gd/descriptors.py` (`describe()` returns `n_arms`, `solidity`, `flatness`, `n_comp3d`,
    …), plus axis extents.
  - Targets: the same 5 normalised performance fields.
  - Model: ridge regression, and (if it is cheap) a small gradient-boosted baseline.
    **Report the held-out R² per field on the family-disjoint val split.** A field with
    R² ≈ 0 has no usable predictor and must be named as such.
  - This predictor is the instrument by which conditioning is scored on synthetic shapes.
    Its held-out R² is the ceiling on what any conditioning claim can mean, and it must be
    printed in the paper next to every conditioned result.
- Pick **3 named regimes**: `endurance_hover` (high `Hover_Time`, low `Max_Speed`),
  `dash` (high `Max_Speed`, low `Hover_Time`), `long_range_cruise` (high `Distance_MxSpd`).
  Each target is the normalised centroid of the train airframes satisfying a stated rule, and
  each must be supported by ≥80 train airframes or it is an anecdote, not a regime.
- Emit `data/regime_targets.json`: `n_manifest`, `n_voxels`, `n_without_manifest`,
  `excluded_ids_sample`, `split_source`, `n_train_all`, `n_train_with_manifest`,
  `field_stats`, `regime_vector_fields`, `score_formula`, `ordering`, `regimes` (per name:
  `target_normalised`, `selection_rule`, `n_train_support`, `n_val_support`,
  `median_real_score_train`, `median_real_score_val`), `predictor` (per field: held-out
  `r2`, `rmse`, `n_train`, `n_val`; plus `ridge_alpha`, `pca_components`, `features`), and
  `provenance`.
- Expose a callable API so WP4 does not re-implement anything:
  `load_targets()`, `score(perf_matrix, regime) -> np.ndarray`, and
  `predict_geometry(vox_stack) -> perf_matrix`-style entry point. Put it in `gd/regime.py`
  with a module docstring naming the exact signatures.
- Emit `tests/test_regime.py` covering: score is 1 at the target; monotone under a
  controlled perturbation; in [0,1] for all real designs; every regime ≥80 train support;
  field statistics provably computed on train indices only; a **reconstruction sanity check**
  — the predictor's val R² is reported and the test fails if any *claimed* predictor field
  has R² below a stated floor without being listed as unusable.

**Acceptance:** `python gd/regime.py` writes the JSON; every regime reports its support;
the predictor's held-out R² per field is reported; `pytest tests/test_regime.py` green.

### WP2 — `gd/cond_model.py` → `runs_cond/`, `data/cond_samples.npz`, `data/cond_train.json`
**Owner of:** the conditioned generator. **GPU-serialised; nothing else may run on the card.**

- **Reuse the existing VAE. Do not retrain it.** Use `runs/res48_k16_s0/vae.pt`, a trained
  `VAE(res=48, base=12, latent=16)`. **Work at 48³, not 32³** — measured on
  `figs/res_check.png`, a multirotor at 32³ is ~9 voxels across and its arms merge into one
  blob; at 48³ it is ~14 cells across with arms, fuselage and rotor discs individually
  legible, and val reconstruction IoU is 0.660 against 0.465 at 32³. The claim is "a real
  aircraft-looking thing", so the resolution has to carry it.
- Conditioning lives in the **diffusion** stage only: an unconditional VAE plus a
  regime-conditional latent DDPM is a standard, defensible architecture and it saves the whole
  VAE training budget. The VAE is **frozen and shared across all arms** — using different
  VAEs for conditioned and control arms would make them differ by more than the conditioning.
- The existing `Denoiser` conditions via `nn.Embedding(n_cond, 64)` — a *discrete* class
  label, which was always fed a constant zero. A regime vector is continuous, so write a new
  `CondDenoiser` in `gd/cond_model.py`: same `hidden`/`depth`/time-embedding, but the class
  embedding replaced by a 5→64 MLP over the regime vector. **Leave `gd/model.py` untouched**
  — 18 checkpoints depend on it.
- Train at **k=16, three seeds**, on the family-disjoint training split, ≥6,000 iterations.
- Also train a **capacity-matched unconditional control**: the identical `CondDenoiser`, with
  the regime vector replaced by a constant zero input of the same dimension, trained for the
  same number of iterations with the same seed. Report both parameter counts. This control is
  what the conditioning claim is measured against; without it the result is not identifiable.
- Emit `data/cond_samples.npz` with, for each arm and each of the 3 regimes, 256 decoded
  samples as `uint8` 32³ arrays, keyed `<arm>/<regime>`, plus a `keys` list. This file is the
  input to WP3 phase B and WP4 — so its schema must be exactly as stated.
- Emit `data/cond_train.json` with per arm: `{kind: cond|control, seed, k, iters, wall_sec,
  n_params, final_loss, ckpt}`.

**Acceptance:** 3 conditioned + 3 control checkpoints; parameter counts within 1% and
reported; wall time per arm reported; `cond_samples.npz` loadable with the stated schema;
a figure-ready grid of samples exists.

### WP3 — `gd/aero_score.py` → `data/aero_score.json`
**Owner of:** the independent aerodynamic evaluation.

- Run the D3Q27 lattice-Boltzmann solver on a **fixed** grid (32³ and 48³ only — two points,
  not a sweep) over a bounded set: N=24 real airframes and N=24 generated (12 conditioned,
  12 unconditional), 3 solver seeds each.
- Report `C_d` **as a relative ranking within one fixed grid**, plus the 32→48 change as the
  uncertainty band. **Do not report an absolute drag coefficient as a physical truth** — the
  reference is not converged and §5 explains why.
- Hard resource discipline: ≤6 GB VRAM, ≤4 GB host, per-case timeout 300 s, total wall
  cap 90 min. Log every case; a killed run leaves a result of `null`, never a guess.
- Emit per-case records `{id, source(real|cond|uncond), grid, seed, cd, cl, steps,
  converged_flag, wall_sec}`.

**Acceptance:** all cases either have a number or an explicit `null` + reason; the 32→48
delta is reported; the real-airframe ranking is correlated with something independent
(the corpus `Power_MFD`, as a sanity anchor) — if that correlation is absent, say so, because
it means the solver proxy is not measuring aerodynamics.

### WP4 — `gd/regime_eval.py` → `data/regime_eval.json`, `tables/tab_regime.tex`
**Owner of:** the claim. This is where the paper lives or dies.

- **Matched-budget comparison**, per regime R: sample N=256 conditioned-on-R and N=256 from
  the unconditional control, same seed budget, same decoder.
- Metrics on both populations: mean `S(·, R)` with bootstrap CI (cluster-bootstrap over the
  training families, 2,000 resamples); fraction meeting a stated threshold `S ≥ 0.5`;
  nearest-neighbour IoU to held-out real airframes (the "does it look like an aircraft"
  number); component census (single largest component fraction, occupancy).
- **Exact permutation test** on the mean-score difference (all label permutations or 10,000
  Monte-Carlo permutations with the floor reported); report `p` inclusive of the floor, not
  the anti-conservative strict count we used before.
- Tie the aero check to it: does the conditioned population's `C_d` ranking also move in the
  predicted direction? Report the sign and the interval; a null is a finding.

**Acceptance:** a table with, per regime, `mean S`, CI, threshold fraction, NN-IoU,
`p`, and the aero direction. The claim in the paper must be exactly the row of this table —
no rounding up in prose.

---

## 4. The manuscript

Rewritten, not patched. Target structure:

1. Introduction — the design problem, what conditioning on a flight regime would buy an
   engineer, and the three contributions stated as testable claims.
2. Related work — generative design, voxel diffusion, surrogate/CFD-in-the-loop. Keep this
   short and honest about what is already published.
3. Corpus — AircraftVerse provenance (**multirotor UAVs, not fixed-wing**), 2,000 airframes,
   geometry↔measured-performance join, the 313 exclusions, the units closure.
4. Method — VAE, diffusion, conditioning vector, regime score, LBM evaluation, split, and
   one paragraph on why voxel accuracy is the wrong objective, citing our own blindness
   measurement as the reason (not as the paper).
5. Results — (a) the pipeline reconstructs and generates aircraft-like geometry;
   (b) conditioning moves the population toward the target regime, against a matched
   control, with intervals; (c) the aerodynamic evaluation agrees, with its uncertainty;
   (d) where it fails — the regimes it cannot reach, the shapes that are not aircraft.
6. Discussion, limitations, conclusion, reproducibility appendix.

**Readability bar (aerospace engineer, not ML reviewer):** define every symbol at first use;
state units for every number that has them; every figure must answer a question a stress or
aerodynamics engineer would ask; no paragraph may consist of a metric name and an apology.

---

## 5. Honesty constraints that bind the results

These are not style preferences. Violating one makes the paper unpublishable.

1. **The OpenFOAM reference is not grid-converged.** Measured: `C_d` moves
   −9.95% / −15.20% / −20.77% across grids 16→24→32→48, last step −20.8%. The shipped
   "2 of 8 within 5%" gate was therefore unachievable, and the correct statement is that the
   comparison had no resolved reference value. So **no absolute `C_d` is quoted as truth**;
   only fixed-grid relative rankings, with the grid delta as the band.
2. **AircraftVerse is multirotor UAVs.** Every "aircraft" claim is a multirotor-UAV claim.
   Wording must say so; the winged subset is 149 airframes (7.5%), too small to generalise.
3. **No conditioning result without the unconditional control.** A better-looking sample set
   is not evidence until it beats an equal-capacity unconditional model at equal budget.
4. **Negative results stay in.** If a regime is unreachable, or the aero ranking disagrees
   with the score, that is a paragraph in Results, not an omission.
5. **Every number in the paper is produced by a committed script.** If it is in prose, it is
   in the verifier. No hand-typed values.

---

## 6. Execution order and ownership

```
WP1 (regime)  ──┐
                ├─→ WP2 (conditioned model, GPU serial)  ──┐
WP3 (aero)    ──┘                                          ├─→ WP4 (evaluation) ─→ figures ─→ manuscript
                                                           ┘
```

- **WP1 and WP3 have no dependency and run first, concurrently.**
- **WP2 blocks on WP1** (it needs the regime vector). It owns the GPU; nothing else runs on
  the card while it trains.
- **WP4 blocks on WP2 and WP3.**
- **Manuscript is written last, by the lead only**, against the finished tables.

Write scopes are disjoint by construction: `gd/regime.py` + `data/regime_targets.json`;
`gd/cond_model.py` + `runs_cond/` + `data/cond_train.json`; `gd/aero_score.py` +
`data/aero_score.json`; `gd/regime_eval.py` + `data/regime_eval.json` + `tables/tab_regime.tex`;
`manuscript/main.tex`. No two workers write the same file.

---

## 7. Definition of done

The paper may be submitted when all of these hold:

- [ ] A figure shows conditioned samples beside real held-out airframes and a human can tell
      they are the same kind of object.
- [ ] A table shows, per regime, that the conditioned population's mean regime score exceeds
      the matched unconditional control's, with a cluster-bootstrap CI excluding 0 and an
      exact test `p` reported inclusively.
- [ ] Nearest-neighbour IoU to real held-out airframes for the conditioned population is
      reported and is not worse than the control's.
- [ ] The LBM evaluation is reported with its grid band, and its verdict for or against the
      claim is stated in one sentence.
- [ ] Every number in the manuscript is pinned by the verifier and the test suite is green.
- [ ] A limitations section names the unconverged reference, the multirotor-only corpus,
      the 313 excluded voxels, and any regime that did not move.

If a row above cannot be made true, the honest paper reports that it could not, and says
which one. That is still a submission; a fabricated green is not.
