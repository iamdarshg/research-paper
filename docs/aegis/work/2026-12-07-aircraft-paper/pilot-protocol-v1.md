# Prospective technical sampling pilot v1

This is a bounded **exploratory capability check**, not the sealed confirmatory protocol and not evidence of useful mission-conditioned design. It is registered before this session attempts sampling. No pilot is launched by this document. The overall paper goal remains active because this concrete independent task is still feasible without the unavailable reviewer route.

## Question and interpretation

Can the exact pinned current spatial prior, selected decoder and recorded whitening statistics execute a fresh CPU-only sampling path and produce attributable occupancy outputs? Existing saved samples have a different latent configuration, so reusing their figure cannot answer this question. Three illustrative outputs cannot establish distribution quality, conditioning efficacy, novelty, generalization or physical performance.

This is not training, an existing-run restart, a new training seed, CFD or an attempt to certify an untouched evaluation split. It must not compete for the GPU while live training ownership remains uncertain. No worker-model fallback or substitute checkpoint is allowed.

## Fixed sources

- Frozen model source: evidence-v2/research_programme/gd/ldm.py, verified against its manifest before import.
- Decoder: live external runs_ldm/vae.pt only if it still matches SHA256 cd81db42ec3d2f6ca75c857fe0d180b670e686468fd0232cee3f6c79ff32c973; record metadata ch96/base160/hi16/down8/latent-side6/res48.
- Prior: live external runs_ldm/diff_s0.pt only if it still matches SHA256 ffe3c33b9502647481938dafa0ddfcd53bc7653c39e60d05947d05ae16fea4cc; ch96/latent-side6/steps500/embedding192/prediction=v. Require compatible state tensors and the declared EMA rather than silently falling back.
- Whitening source: external runs_ldm/latents.npz. Its content was previously metadata-only, so hash it now with an explicit enlarged streaming-I/O budget; read only the small mu/sd entries, not training/validation latent arrays. Record source identity, shapes and hash before/after access. Abort if mutable, incompatible or nonfinite. Do not silently recompute whitening.
- Conditions: frozen regime_targets.json, exactly the three recorded target vectors. Their historical surrogate/split provenance remains disclosed and does not become independent physical truth.

Sources may be copied read-only into a new task-owned pilot directory after stable hashes are verified. Do not write to the live tree, replace a checkpoint or acquire a sharing lock that disturbs another writer. If acquisition fails or a hash changed, stop and record missing/unstable; do not choose another artifact.

## Fixed sampling choices and outputs

- CPU only; hide CUDA devices in this child process before importing Torch. Set Torch/OMP/MKL/OpenBLAS threads to one. No CUDA allocation, training or optimizer.
- One sample for each of endurance_hover, dash and long_range_cruise; three cases total. Use the same predeclared noise seed 17 for each within-model intervention. This is one trained checkpoint, not three independent training seeds.
- Existing sampler: DDIM, 20 sampling steps, guidance weight 1.0, existing s_max 6.0, EMA enabled, v prediction as recorded. Freeze these before viewing any output. No post hoc sampler/threshold/model retuning to obtain a favorable picture.
- Decode with the exact selected decoder and logit threshold zero. Record voxel shape/dtype, occupied count/fraction, finite checks and elapsed time; empty or nonsensical shapes remain outputs and are reported, not silently resampled.
- Store raw occupancy, condition/noise/config metadata, source hashes, per-case status and error, output hashes and a fixed-selection projection sheet of all three cases. Axis labels are voxel axes unless a physical frame is independently established. A projection sheet is not a manufacturability or flightworthiness verdict.

## Resource and failure envelope

Fresh global resource gate immediately before execution; no new heavy run. Admit only as one small CPU child if current global budget and measured import/model footprint permit. Otherwise queue it. Check Win32 free memory and vmmemWSL before and after. Do not restart, kill arbitrary processes, stop existing goals or disturb the live trainer/solver.

Hard limits for the owned child: one CPU thread, working-set cap 1,536 MiB, total wall cap 120 seconds, three cases, output volume data under 2 MiB. Streaming source I/O cap 1 GiB total, bounded metadata reads and per-artifact size checks; no decompression of full latent stacks. Avoid duplicating the large latent archive. A parent-owned process watchdog must enforce time/working-set limits and terminate only its recorded child PID if exceeded. Persist completed case records incrementally; a killed or uncompleted case is null with a reason, never a guessed result. No automatic retry after timeout or OOM.

## Implementation and readiness gates

Before maintained implementation changes, use user-required strict red/green tests. Cover CPU-only operation, fixed protocol parameters, source hash/shape mismatch refusal, no live/output overwrite, no silent EMA/checkpoint/whitening fallback, and explicit partial/failure records. Confirm the pinned sampler's CPU/parameterization/shape contract before execution. If Torch or a required capability is missing, report that; do not install or silently change dependencies/model.

Passing this pilot would close only the technical sample-attribution/execution slice for the new outputs. A negative result is retained. The full confirmatory generation/conditioning/CFD claims, independent investigations, ten specialist reviews and author/venue decisions remain open either way.
