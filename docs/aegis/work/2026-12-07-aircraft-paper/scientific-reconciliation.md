# Scientific reconciliation: pipeline evidence before manuscript integration

This is the lead's source audit, **not** one of the ten independent reviews. It preserves the original generative-design question and narrows unsupported claims; it does not turn limitations into a topology/metric-blindness paper. No training, inference or CFD was run for this audit.

## Evidence identities

- Main snapshot: [manifest](<evidence-v2/manifest.json>), SHA256 `b8a5ba2e5f091b9f3d31a0a169d17d82698862ee1ea86e365bc0016c2674ae52`.
- CFD/provenance source addendum: [manifest](<evidence-addendum-v1/manifest.json>), SHA256 `22179355d3861ba312c9d49b0ab617ebb4fac3c4075ccfc244f70d2366009046`; 12 copied files, every copy hash verified.
- [Lineage metadata audit](<lineage-metadata-audit.json>): streaming hashes, ZIP headers and pickle opcode inspection only, no unpickling, Torch import or tensor loading.
- [Manifest label census](<manifest-label-census.json>): streamed 2,000 JSONL rows against the frozen source digest.
- [Independent-unit CFD arithmetic](<cfd-independent-unit-audit.json>): grouped raw cases and diagnostics by geometry/grid, no solver execution.

## 1. What the spatial model currently establishes

The VAE checkpoint digest `cd81db42ec3d2f6ca75c857fe0d180b670e686468fd0232cee3f6c79ff32c973` matches its initial pin. Its scalar metadata records ch=96, base=160, hi=16, latent side=6, resolution=48, epoch=85, n_params=7,029,473 and IoU=0.9579294545506194. These agree with the best-IoU and parameter count in [the VAE record](<evidence-v2/research_programme/data/ldm_vae.json>), not STATUS's 5.32M-parameter description. The validation set was inspected throughout training and selected this checkpoint. This is development reconstruction evidence, not fresh unseen-test or free-generation evidence.

The current prior checkpoint digest `ffe3c33b9502647481938dafa0ddfcd53bc7653c39e60d05947d05ae16fea4cc` has scalar metadata ch=96, latent side=6, 500 diffusion steps, 8,681,669 parameters, epochs=200 and prediction parameterization `v`. The saved epsilon-v1 checkpoint digest `3646f040861ff419ae83ad1da91831d134c7e431b586dc4feac6622f283da745` records epochs=600 and no explicit `pred` scalar in the inspected metadata. The 600-epoch JSON cannot simply be assigned to the current 200-epoch checkpoint because their filenames share s0. The opcode scan also sees nested history keys; its `epoch` entry for a diffusion archive is not a trustworthy top-level training-epoch field. Use the unique plural `epochs` field and retain this limitation.

The sample archive digest `457c9c62aa7b20abe6ddfbab58d68300018bebb69b78d16f334a011d3460d1ad` matches its initial pin. Its six geometry stacks each contain 192 uint8 volumes at 48^3 under guidance weights 1 and 3 and three regimes. Each corresponding stored latent-mean header is **32 x 12 x 12 x 12**, not 96 x 6 x 6 x 6. The recorded [sampling path](<evidence-v2/research_programme/gd/ldm_train.py#L411-L431>) writes latent means directly from the same sampled latent it decodes. Without an explicit parent-checkpoint receipt or documented transform, this archive cannot be attributed to the current checkpoint. Its existence is not evidence that the new spatial model generates or steers airframes.

## 2. Conditioning evidence must not mix incompatible records

The [conditioning record](<evidence-v2/research_programme/data/cond_eval.json>) reports three global-vector conditional/control seeds and 256 draws per seed/regime. Its surrogate-score means differ materially from [the later rescaling comparison](<evidence-v2/research_programme/data/headline.json>): for example endurance conditional mean 0.6892830415534276 versus 0.6141845967886869. Those numbers are not two estimates of one frozen population until sample and model lineage are reconciled. Do not average them or select the favorable one.

The later record says development-selected simple rescaling outperforms conditioning on two regimes and is not separable on the third, but alpha was selected from controls in the analyzed population and the sample archive lacks a complete run receipt here. This is an important **exploratory counter-control**, not a confirmatory result or a reason to abandon the pipeline topic. Confirm the comparison under a development-selected/frozen alpha and correctly separated training-seed uncertainty.

The [regime surrogate](<evidence-v2/research_programme/data/regime_targets.json#L1050-L1099>) reports per-field R-squared 0.28045 (hover time), 0.12112 (max speed), 0.30268 (mass), 0.11897 (power at maximum flight distance), and 0.31348 (distance at maximum speed), on 675 old-validation labeled rows. These are weak/modest historical predictive results, not physical verification. The same proxy supplies spatial conditioning and scores geometry. A score increase against this instrument does not independently establish mission benefit.

The pinned [split calculation](<baseline-reconciliation.json>) establishes index overlap across old and spatial splits, while [the old-split audit](<evidence-v2/research_programme/data/split_audit.json>) records 51 straddling shape clusters. The [split implementation](<evidence-v2/research_programme/gd/stage_a.py#L80-L127>) uses normalized coarse-grid signatures, cosine similarity and moving centroids. It is not an exact aircraft-ancestry family partition or a guarantee that all near-duplicate pairs are separated. Report the actual split definition; do not silently upgrade design/shape-cluster separation to semantic family-disjointness.

## 3. CFD evidence belongs to the older conditional population

The [CFD record](<evidence-v2/research_programme/data/aero_score.json#L6429-L6518>) identifies its generated source as `cond_samples.npz`, digest `049a287456a2ccc8c22afb5fa976b9b4b32ef75721ce11d2a3b66d7074d72373`, with `cond_s0/s1/s2` and `control_s0/s1/s2` geometry IDs. It does **not** identify the spatial sample archive described above. These results cannot be presented as independent physics validation of the current spatial model.

Independent regrouping of 216 raw rows yields 24 real geometries at two grids and 24 generated geometries at grid 48. Each geometry/grid has three identical Cd values. Each generated arm/regime contains **four geometries**, not twelve independent samples. Three solver seeds are deterministic repeats. Preserve rows for reproducibility but use the geometry and parent-training-seed hierarchy for uncertainty.

| Regime | Unique geometries per arm | Median Cd: conditioned / control | Relative Cd change | Relative change of median Cd * frontal-area-cells |
|---|---:|---:|---:|---:|
| Dash | 4 / 4 | 0.197151 / 0.229728 | -14.18% | -10.92% |
| Endurance hover | 4 / 4 | 0.178449 / 0.200760 | -11.11% | -14.50% |
| Long-range cruise | 4 / 4 | 0.199512 / 0.205809 | -3.06% | +57.00% |
| Pooled | 12 / 12 | 0.196518 / 0.219195 | -10.35% | -2.98% |

All table values are recalculated from the raw case/diagnostic rows in [the independent-unit audit](<cfd-independent-unit-audit.json>). Cd uses each geometry's own projected area; multiplying by frontal-area cells is a **same-grid diagnostic**, not dimensional drag, and unresolved physical scaling prevents a newton-level or mission-level interpretation. The long-range row reverses direction under this different normalization. Do not replace the old unsupported "better aerodynamics" claim with an equally unsupported claim that drag necessarily worsened. The supported conclusion is that the claimed benefit is endpoint/normalization dependent and not yet physically validated.

A control endurance case has projected_area_lattice=1, the solver's area floor. Do not silently exclude it; determine empty/degenerate geometry status from the source sample before any planned exclusion.

The diagnostics report realized turbulent Reynolds ranges **269.46–272.48 at grid32** and **407.53–411.24 at grid48**, despite requested Re=100,000. Refinement changes both geometry discretization and realized physics under the relaxation floor. The 32-to-48 coefficient delta is therefore sensitivity, not an isolated discretization-error bound or calibrated uncertainty interval. Rank correlation across two grids is internal numerical consistency, not independent physical validation.

The record's Cd-versus-corpus-Power_MFD correlation is rho=-0.2739, p=0.1953, n=24. Its weak evidence does not prove the solver measures no aerodynamics: mission power is not a direct drag measurement and depends on propulsion and operating point. It does fail to supply the intended independent mission-performance corroboration.

## 4. The reference ladder is a limited sensitivity study

[The OpenFOAM ladder](<evidence-addendum-v1/research_programme/data/gate_g7_resolution.json>) records a substitute biplane geometry, not the missing geometry of the historical sweep. Recalculated successive Cd changes are -9.9483%, -15.2017%, -20.7696%; all four meshes have mesh_ok=false with concave-cell failures. The finest value is not a trusted physical reference; this study shows unresolved sensitivity in that implementation, not impossibility of CFD validation in principle or a certified bias bound for generated multirotors.

[The solver flag](<evidence-addendum-v1/CLI/advanced_lbm_solver.py#L1886-L1898>) requires no NaNs, bounded last force, >50 force samples and last-versus-mean stability <0.1. It is not mesh/domain independence or a case-specific time-window uncertainty test. [The transit check](<evidence-addendum-v1/research_programme/data/gate_g7_convergence.json>) uses a substitute wing-like slab. Its behavior cannot certify convergence for every generated airframe. The existing timeout wrapper also trims planned steps and reports overruns rather than providing a hard external process deadline; it must not be reused as a true hard-cap launcher without an owned bounded process wrapper.

## 5. Data-label provenance correction

The [old provenance document](<evidence-addendum-v1/research_programme/DATASET_PROVENANCE.md#L68-L71>) says all performance fields were admitted as null. A streamed census of the current pinned source manifest instead found 2,000 unique IDs and **2,000 numeric entries in every one of 16 performance fields**. Current manifest SHA256 is `4a81921837bef4b7c9934b493d32848ea1b9c3000e7b2e7c917599080f7e1b8f`. Preserve the old statement as history, not a current fact. The numeric census does not alone establish correct units or extraction ancestry.

Primary upstream evidence is explicit that these are evaluations from physics models, not observed flight measurements: [AircraftVerse paper](https://arxiv.org/abs/2306.05562), [dataset record](https://zenodo.org/records/6525446), and [repository README](https://raw.githubusercontent.com/SRI-CSL/AircraftVerse/main/README.md). The README confirms units for mass (kg), hover time (s), maximum speed (m/s) and maximum distance (m); it does not close every local field's semantics. Dataset/paper licensing texts disagree (Zenodo CC BY4.0 versus paper CC BY-SA); retain the unresolved redistribution boundary and do not upload.

## Manuscript consequence

A defensible current sentence is: "The implementation provides a latent generative pipeline and CFD-informed evaluation path, but reconstruction fidelity, surrogate-score response and deterministic coarse-grid drag rankings do not yet demonstrate physically validated target-conditioned airframe design." This remains a paper about the requested pipeline. Positive empirical claims require the lineage, split, control and physical-validation gates in [the prospective protocol](<confirmation-protocol-v1.md>), or explicitly narrower development-only wording.
