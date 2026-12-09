# Prospective confirmation protocol v1

Status: internally registered **before any new confirmation experiment by this session**. This document does not preregister old results retrospectively. Existing reconstruction, conditioning, shrinkage and CFD records are development/exploratory evidence. Independent expert review of this protocol is pending the required worker route. No experiment is launched by this document.

## Design question and claim ladder

For civilian multirotor-like airframes, can a designer specify a five-field performance target and obtain diverse, non-memorized geometry with a target-specific response that survives simple controls and an independent aerodynamic check?

Distinguish these claims:

1. **Implementation:** the declared encoder, latent prior, conditioning and decoder execute with reproducible artifact lineage.
2. **Geometric generation:** free samples, not reconstructions, resemble the corpus and retain interpretable airframe features with diversity and novelty.
3. **Computational steering:** interventions on conditioning change target scores beyond a capacity-matched unconditional model and simple controls, under the declared proxy.
4. **Physical usefulness:** independent, appropriately scaled physics agrees with a relevant performance improvement. A learned proxy used to train and score a generator cannot establish this fourth claim.

Each higher claim requires the lower claims and its own evidence. A failure results in a narrower claim or an explicit negative result, not a new topology-centered topic.

## G0 — Freeze lineage and data semantics before confirmation

Record SHA256 and source commit/diff for architecture, training code, data ordering, geometry transforms, split IDs/family IDs, scaling, condition labels and normalization, environment, checkpoint, EMA choice, prediction parameterization, sampler, guidance, clipping, threshold, sample noise seeds and output arrays. Record observed and requested resource limits. Use immutable run directories; no filename-only lineage or in-place record merging. Reject a sample archive whose latent/header configuration does not match the checkpoint recorded as its parent.

The current development corpus has been exposed through training, validation, checkpoint selection or analysis. Neither reshuffling those rows nor reserving the intersection of two already-inspected validation sets makes an untouched test. **A confirmatory generalization claim is blocked until an actually unexposed evaluation population is identified and its exposure ledger frozen.** If no such data can be obtained within authorized resources, retain a development-only result and say so.

Family-disjoint means independently defined source-design/topology ancestry plus geometry near-duplicate checks, not merely disjoint row numbers or moving-centroid clusters relabeled as aircraft families. Freeze a common train/development/test assignment across the geometry autoencoder, performance predictor and diffusion prior. All fitted preprocessing and model selection use train/development only; no test-dependent choice. If semantic family metadata is unavailable, report shape-cluster-disjoint/design-disjoint exactly and withhold a stronger family claim.

Treat AircraftVerse performance entries as **upstream physics-model evaluation labels**, not wind-tunnel/flight measurements. Verify the local extraction against upstream examples and source IDs. Close units and scale for every field. Document the 313 geometry rows without manifest labels: exclude them from measured-label conditioning; any imputed-label experiment must be a separate declared arm with counts, training source and evaluation independence. Never quietly mix measured/simulated/imputed labels.

## G1 — Confirm free generation separately from reconstruction

Freeze a binary logit threshold of zero unless the architecture explicitly specifies another train-selected threshold. Do not use test occupancy to set thresholds. Compare free samples to held-out real data, real reconstructions, train-set retrieval, training-distribution random sampling, and a simple low-capacity unconditional baseline using the same representation and budgets where applicable.

For each available independent training seed and each regime, draw 256 samples using predeclared noise seeds and identical noise across within-model conditioning interventions. List all training seeds separately from sampling seeds. Report occupancy, empty-output fraction, component census, interpretable arm/rotor structure, pairwise sample similarity, exact duplicates and train/test nearest-neighbor similarity. Nearest-neighbor similarity alone cannot certify realism or novelty; report its tradeoff with diversity and provide blinded visual grids with a fixed deterministic selection rule, including failures.

Do not introduce a post hoc numerical threshold for "looks like aircraft." The blinded assessment rubric must be fixed before reviewers view confirmation samples: visible central body, interpretable support/rotor arrangement, and absence of nonsensical disconnected fragments at the working resolution; report each item rather than collapsing it to voxel accuracy. Human or expert-model assessment must be labeled by assessor type. No structural airworthiness or manufacturability claim follows from a visual pass.

## G2 — Computational steering endpoint and controls

Use the train-normalized vector ordered as Hover_Time, Max_Speed, Mass, Power_MFD, Distance_MxSpd, with train-defined targets and the disclosed score

`S(z,t) = exp(-0.5 * mean_j((z_j - t_j)^2))`.

Report per-field prediction errors and calibration on genuinely held-out real designs. Historical R-squared values do not certify the predictor on generated or off-distribution geometry; R-squared is not a mathematical ceiling on a separate generator metric. If physical units or predictor validity are unresolved, state "surrogate-score response" only.

Primary comparison: same decoder and representation, conditioned model versus a separately trained zero-condition control with identical denoiser capacity, training updates, data and seed. Auxiliary controls: wrong/swapped conditioning, unconditional draws, train-only retrieval under the target, and simple latent rescaling chosen on development data only. Guidance-zero/null conditioning in a conditionally trained network is a useful within-model intervention but **not** a separately trained unconditional ablation. No best-of-N budget imbalance.

For a training-population significance claim, require **six independent paired training seeds**. For each regime compute each seed pair's difference in mean S over 256 samples. Primary test: predeclared one-sided exact paired sign-flip test of no beneficial training-seed effect, enumerating all 64 assignments. Use inclusive extremeness; the all-positive extreme minimum is 1/64, not zero. Apply Holm correction across the three regime endpoints at familywise alpha 0.05. This test assumes symmetric/exchangeable paired differences under the null; if design or diagnostics do not support that assumption, report estimates without the significance claim. Three training seeds do not become sufficient by resampling thousands of draws.

Computational success additionally requires mean S improvement at least **0.05** and target-specific improvement against the wrong-target and development-selected simple controls without a material diversity collapse. The 0.05 margin is an explicitly chosen computational effect threshold, not an engineering tolerance or a physical performance benefit. Report all seed effects, Monte Carlo uncertainty within checkpoint, and between-training-seed dispersion separately. A seed-level interval with six pairs must not be portrayed as a precise population guarantee. If resources support fewer seeds, retain fixed-model/development estimates and do not claim the above confirmatory test passed.

Do not bootstrap generated samples by training-family labels they do not have. Family resampling applies to real held-out designs and predictor generalization; independent-model-seed resampling applies to generator training variability. Keep geometry draws and solver repeats nested under the model/geometry that produced them.

## G3 — CFD-informed, not automatically CFD-validated

Before comparison, freeze geometry scale/orientation, rotor treatment, flow speed or Mach, angle of attack, domain, turbulence model, boundary conditions, viscosity, Reynolds definition, reference length and reference area. Report realized values as well as requested values. Compute both Cd and drag area Cd*Aref (and dimensional force only when units close). A lower Cd across different Aref values does not alone imply lower drag or greater range/hover endurance.

Canonical verification must address both numerical error and physical model suitability. Predefine a civilian canonical case with a documented trustworthy reference in the solver's actual Reynolds/Mach regime and matching force/area conventions. Reference identification and engineering tolerances are **not yet resolved**; no absolute aerodynamic confirmation may run or pass until those are frozen. This is a real readiness gate, not a license to choose the easiest reference after results.

Use at least three systematically refined valid meshes/grids for a discretization-error estimate at matched realized physics; report actual cell count, surface fidelity, domain independence, force integration patches, time convergence and applicable observed-order assumptions. If memory permits only two unmatched grids, label the result **resolution/physics sensitivity**, not a certified uncertainty band. A tau floor that changes realized Reynolds number under refinement prevents treating the coefficient delta as isolated grid error.

Temporal criteria must be case-specific: retain force traces, evaluate final-window mean/standard deviation/drift, and repeat a bounded increased-duration check on representative canonical/real/generated geometries. Set acceptance of normalized force SD <=2% and final-window drift <=2% of the mean for steady cases before running; if the regime is intrinsically unsteady, replace a steady-state claim with an explicitly registered averaging/stationarity protocol rather than forcing a false pass. Solver internal flags, last-versus-average differences and a slab's transit count are not sufficient proof for every generated airframe.

Independent geometry is the CFD sampling unit. Three deterministic seeds with identical initialization are reproducibility repeats, not new geometries or an uncertainty ensemble. Existing generated CFD has four unique geometries per arm per regime and is exploratory. Freeze a new geometry selection rule before any expanded evaluation, including invalid/empty cases and explicit null reasons. Never drop the area-floor case merely because it weakens a result.

Even passing a stationary-body drag comparison would not validate rotor thrust, hover endurance, battery/payload sizing, structural integrity or full mission optimization. Those require corresponding independent models or experiments and are outside any drag-only claim.

## Execution admission, amendments and release

No new training/inference/CFD until existing trainer/solver ownership is reconciled and the global resource gate permits it. Every proposed run needs per-case and total wall limits, maximum grid/cell/triangle/sample counts, RAM/VRAM caps, serial GPU ownership and a background receipt. Recheck free RAM/vmmemWSL before and after. A killed run is missing/null with a reason, not a numerical result. Do not rerun old work just to fill a ledger.

The current protocol is sealed by a separate SHA256 receipt. Changes create v2, retain v1 and explain whether confirmation outcomes were already observed. New findings cannot silently alter thresholds or exclusions. Ten insulated reviews and re-review after remedies remain required before final internal release. No actual venue acceptance, submission, publication or data upload is authorized.
