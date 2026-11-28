# Claims → Evidence Matrix

Every claim in `manuscript/main.tex` is listed with the experiment that produced it, the
committed artefact holding the raw numbers, the script that regenerates them, and the
figure/table that displays them. A claim with a missing link is marked as such and is not
made in the paper.

Conventions: `data/` and `manuscript/` are relative to `research_programme/`. All scripts are
in `gd/`. "Seed scope" states how many independent training runs back the number — this is
the honest sample size, not the number of generated samples.

---

## C1 — The corpus is a valid connectivity reference (100% single-component)

| field | value |
|---|---|
| Statement | Held-out corpus shapes are single 26-connected components at both 96³ and 32³. |
| Evidence | 96³: 60-file random sample seed 0 → frac_single 0.983 (59/60), ncomp_max 2, largest_frac 0.9967. Independent 200-file sample → frac_single 1.000, ncomp_max 1. |
| Raw artefact | `data/robustness.json` → `B_raw96`; `data/descriptor_summary.json` (`n_comp3d` mean 1.0026); `data/connectivity.json` → `reference.corpus_val` (frac_single_component 1.0, n=831) |
| Regenerate | `python gd/robust.py --res 32 --nsamp 64 --seed 0` |
| Displayed | §5 Dataset; §6.1; Table `tab_topo_census` reference row |
| Threat tested | Rasteriser could dilate and manufacture connectivity. **Tested and refuted**: `CLI/build_aircraftverse_corpus.py:335 voxelize_mesh` applies translate → scale(0.80/max-extent) → `voxelized(pitch=1/grid)` → centre-embed, with **no** dilation/closing/fill. |
| Seed scope | corpus-deterministic (no training) |
| Status | VERIFIED |

## C2 — Reconstruction destroys topological integrity

| field | value |
|---|---|
| Statement | Encode→decode of held-out inputs yields single-component geometry in only 33–90% of cases, while per-voxel accuracy is 0.977–0.990. |
| Evidence | Table `tab_topo_census`: recon frac_single_component 0.895 (k2), 0.337 (k4), 0.446 (k8), 0.495 (k16), 0.812 (k32), 0.728 (k64); recon_acc 0.977–0.990. |
| Raw artefact | `data/connectivity.json` → `rows[*].recon_val` |
| Regenerate | `python gd/connectivity.py --res 32 --nsamp 128 --seed 0 --widths 2 4 8 16 32 64` |
| Displayed | Figure `fig_topo_census`; Table `tab_topo_census` |
| Seed scope | **1 seed (seed 0)** for the headline census. Seeds 1–2 partial only — see L3. |
| Status | VERIFIED at seed 0; REPLICATION INCOMPLETE |

## C3 — The Gaussian oracle is fair (not sampling outside the decoder's envelope)

| field | value |
|---|---|
| Statement | Oracle samples match real latent Mahalanobis radii; zero eigenvalues are clamped by the covariance floor; latent is near-isotropic (σ_max/σ_min 1.17–4.49). |
| Evidence | k4 real med/p99/max 1.824/3.710/4.271 vs gauss 1.870/3.652, frac beyond real max 0.0000. k16 0.0000. k32 0.0020. k64 0.0000. `n_clamped = 0` at every k. |
| Raw artefact | `data/robustness.json` → `C_oracle_fairness` |
| Regenerate | `python gd/robust.py --res 32 --nsamp 64 --seed 0` |
| Displayed | §6.2 |
| Threat tested | Oracle unfairness via the `1e-4·σ_max` clamp. **Tested and refuted.** |
| Seed scope | 1 seed |
| Status | VERIFIED |

## C4 — The oracle never approaches the corpus, at any width (representational claim)

| field | value |
|---|---|
| Statement | The oracle reaches at most 0.67 single-component in any of 11 configurations measured (6 census widths + 11 capacity cells, overlapping); the failure is in the latent/decoder representation, not the learned score model. |
| Evidence | Census gauss frac_single 0.59/0.53/0.58/0.55/0.48/0.49 at k=2/4/8/16/32/64 — **flat in k**. Capacity grid `gauss_single` spans 0.396–0.635 (mean 0.540) across 11 (width, budget) cells. Largest oracle value anywhere (0.664 at matched occupancy, k=16) is below the worst census recon width. |
| Raw artefact | `data/connectivity.json` → `rows[*].gen.gauss`; `data/capacity.json` → `cells[*].gauss_conn`; `data/repair.json` → `Q1_matched_occ` |
| Regenerate | `gd/connectivity.py`, `gd/capacity.py`, `gd/repair.py` |
| Displayed | Figure `fig_topo_census` (flat green line); Table `tab_capacity`; Table `tab_matched` |
| Seed scope | 1 seed per cell; 11 independent trainings in the capacity grid |
| Status | VERIFIED; interpretation bounded in §6.2/§6.7 and L4 |

## C5 — The defect survives a matched-occupancy control

| field | value |
|---|---|
| Statement | At the threshold where each arm's occupancy equals the corpus's 0.0300, corpus = 1.000, recon ≤ 0.820, oracle ≤ 0.664. The deficit is not a volume confound. |
| Evidence | `Q1_matched_occ`: recon 0.406/0.617/0.617/0.820/0.820 at k=4/8/16/32/64; gauss 0.648/0.641/0.664/0.625/0.617. |
| Raw artefact | `data/repair.json` → `Q1_matched_occ` (threshold grid −1.0…1.0 step 0.05) |
| Regenerate | `python gd/repair.py --res 32 --nsamp 128 --seed 0 --widths 4 8 16 32 64` |
| Displayed | Table `tab_matched` |
| Threat tested | Lowering the logit threshold simply fills the box. **Tested and largely refuted**, but threshold is selected on the same samples it scores — see L2. |
| Seed scope | 1 seed |
| Status | VERIFIED with a disclosed selection-bias caveat |

## C6 — Standard metrics are structurally blind to topological failure

| field | value |
|---|---|
| Statement | A one-voxel slit takes frac_single 1.000 → 0.000 at accuracy 0.99958 (cost 4.2×10⁻⁴) and IoU 0.9869; the reason is that accuracy is volume-weighted, so sensitivity is O(m/N). |
| Evidence | Slit widths 1…10 → frac_single 0.000 at every width; accuracy 0.999580 (w=1) … 0.982511 (w=10); volume_ratio 0.986 → 0.419. Debris 1…8 blobs → frac_single 0.365 … 0.042, accuracy 0.9767 … 0.8542. Population diversity *increases* under slitting (distinct_frac 0.40 at w=1). |
| Raw artefact | `data/blindness.json` |
| Regenerate | `python gd/blindness.py --res 32 --n 96 --seed 0` |
| Displayed | Figure `fig_blindness`; Table `tab_blindness` |
| Independent check | `gd/topo_stats.py --selftest` asserts the arithmetic identity: accuracy loss equals removed-voxel fraction exactly (1−acc = 0.001953 vs removed/total = 0.001953), and that the same removal inside a dense block would cost far more accuracy. 25/25 selftests pass. |
| Threat to the claim | Slit placement at the object's narrowest cross-section is a heuristic — see L1. |
| Seed scope | 96 held-out shapes, deterministic corruption, no training |
| Status | VERIFIED (as a demonstration of *possible* blindness; see L1 for scope) |

## C7 — The corruption is cheaply repairable (the claim-limiting result)

| field | value |
|---|---|
| Statement | Largest-connected-component projection raises frac_single 0.51–0.59 → 0.95–1.00, retains 97.6–99.3% of voxels, identity IoU 0.914–0.975, and leaves diversity unchanged. |
| Evidence | k4 0.5391→0.9453 vol 0.993 iou 0.975; k8 0.5938→1.0000 vol 0.987 iou 0.971; k16 0.5859→1.0000 vol 0.989 iou 0.948; k32 0.5078→0.9922 vol 0.976 iou 0.914; k64 0.5156→0.9922 vol 0.981 iou 0.956. mean_pair_iou moves <0.03; distinct_frac and frac_pairs_gt_098 unchanged. Morphological closing is worse (0.66–0.88 at +10–20% volume). |
| Raw artefact | `data/repair.json` → `Q2_repair`, `Q3_closing` |
| Regenerate | `python gd/repair.py --res 32 --nsamp 128 --seed 0 --widths 4 8 16 32 64` |
| Displayed | Figure `fig_topo_repair` |
| Status | VERIFIED. **This is the finding that caps the paper's claim; it is stated in the abstract and §6.5 and is not buried.** |

## C8 — The historical collapse narrative does not reproduce at this scale

| field | value |
|---|---|
| Statement | Distinct-array fractions are 0.875–1.000 for legitimate samplers; the constant emitter is rejected (distinct≈0.008, mean_pair_iou 1.000); the pre-registered collapse criterion saturates so F1–F4 are **not adjudicable**. |
| Evidence | `analysis_results.json`: max C = 0.016 across all legitimate arms vs floor sampler C = 1.00; spread sd 0.0025; F1–F4 status `NOT ADJUDICABLE` / `NOT INTERPRETABLE`; RIG 78% of clusters take an extreme value; RIG variance decomposition between-k 0.6888, within-k 0.0538; leave-one-seed-out ρ = −0.602/−0.491/−0.665. Occupancy 0.0215–0.0374 vs corpus 0.0303 (up to 3.1× at small k). |
| Raw artefact | `data/stage_a_full.jsonl` (114 records), `data/analysis_results.json` |
| Regenerate | `python gd/stage_a.py --res 32 --widths 2 4 8 16 32 64 --seeds 0 1 2 --epochs 25 --nsamp 128 --diff_iters 3000 --trunc_on 64 --trunc_list 4 8 16 32 --out stage_a_full.jsonl`, then `python gd/analyze.py` |
| Displayed | §6.6; `fig_collapse_vs_k` |
| Seed scope | **3 seeds × 6 widths = 18 independent configurations** |
| Status | VERIFIED negative result. Reported as primary content, not suppressed. |

## C9 — Metric blindness on marginal distance (methodological sub-claim)

| field | value |
|---|---|
| Statement | Ranking populations by median marginal Wasserstein distance puts a constant emitter above both diffusion samplers (0.98 < 3.86 < 4.88 in normalised units); a spread ratio of 0.00 exposes it. |
| Raw artefact | `data/dist_fidelity.json` |
| Regenerate | `python gd/dist_fidelity.py --pops data/populations_test.npz` |
| Displayed | §4.3 |
| Status | VERIFIED. This is why the paper's own battery reports spread alongside distance. |

## C10 — Participation ratio is measurable at this sample size (supporting negative)

| field | value |
|---|---|
| Statement | PR is not materially biased at n=2313 (1.4% low against a known-truth synthetic spectrum), so latent-dimension statements do not carry the small-sample caveat. |
| Raw artefact | `data/pr_bias.json` |
| Regenerate | `python gd/pr_bias.py` |
| Displayed | §4.2 |
| Status | VERIFIED |

---

## Claims deliberately NOT made

| not claimed | why |
|---|---|
| Any aerodynamic property of any generated shape | No CFD was run. §8 L7. |
| That reconstruction and generation are equally bad | False in the data: generation is *worse* than reconstruction at every width. |
| That the model suffers severe free-running collapse | Contradicted by C8. |
| That a constrained/feasible-by-construction generator would beat this pipeline | Not tested; C7 makes the case harder, not easier, and we say so. |
| That the identifiability gap Γ predicts collapse | The criterion saturated; F1–F4 not adjudicable. |
| That whitening, truncation, or `gain_i = σ_i j_i` are novel | All published; `literature/NOVELTY_VERDICT.md`. |
| That fragmentation is unrecoverable | Refuted by C7. |
| That the defect is purely architectural | Partly an optimisation deficit (C4/§6.7). |
| Fixed-wing, high-resolution, or multi-corpus generality | Untested. §8 L5. |

---

## Limitations register

**L1 — Slit is worst-case, not typical.** Placement at the narrowest cross-section is a
heuristic. It demonstrates that the metric *can* be blind and models the observed failure
mode, but it is not a random corruption sample. A typical corruption moves accuracy more.

**L2 — Threshold selection is optimistic.** Matched-occupancy thresholds are selected on the
same samples they score. Direction of bias favours our claim; magnitude unquantified.

**L3 — Headline census is single-seed.** Seed 0 only for `connectivity.json`. Seeds 1–2 ran
partially (`data/conn_s12.log`: k2 recon 0.450/0.904, gauss 0.61/0.66; k4 0.899/0.474,
0.68/0.56; k8 0.477/0.626, 0.55/0.58) and the run was interrupted before writing
`connectivity_s12.json`. Reported as partial and not presented as a completed replication.

**L4 — Capacity grid incomplete and non-monotone.** 11 of 12 cells. Reconstruction
connectivity is non-monotone in width (0.594 at width 20/75 epochs vs 0.865 at width
12/75), unexplained beyond seed-0 variance.

**L5 — One resolution, one corpus family.** 32³, multirotor UAVs only. Fixed-wing geometry
would plausibly fail worse, but that is a prediction, not a measurement.

**L6 — Corpus licence and representation.** AircraftVerse licensing is inconsistent between
its own artifacts (paper: CC BY-SA; Zenodo 6525446: CC BY 4.0). It ships STEP/STL/point
clouds, not voxels; our corpus is matched in provenance, not representation.

**L7 — No physics.** No CFD. No aerodynamic claim. Corpus is multirotor UAV geometry, not
fixed-wing aircraft.

**L8 — Novelty exposure.** Connectivity as a validity criterion is standard in mesh
processing and scientific shape modelling. Our claim rests on the matched-sampler oracle
localisation plus the quantified blindness calibration on engineering voxel geometry.