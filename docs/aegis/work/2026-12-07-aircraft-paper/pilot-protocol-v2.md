# Prospective epoch-3000 technical sampling pilot v2

## Intent and standing

Parent: [approved handoff](<C:/Users/Darsh%20Gupta/PCB-Workflow/Research-Paper-Approved-Handoff-Dec07.md>) and the existing [confirmatory protocol](<confirmation-protocol-v1.md>). This document replaces v1's epoch-200 input selection for a new, explicitly exploratory technical pilot. Preserve v1 and its seal. No pilot is launched by writing or sealing this document.

Question: can the now-pinned epoch-3000 spatial prior, recorded decoder and whitening statistics produce fresh attributable occupancy outputs through the existing sampler? Three illustrative cases cannot establish aircraft likeness across a distribution, useful steering, novelty, generalization or independent physical benefit. No new training, checkpoint substitution, GPU allocation or CFD is authorized by this pilot.

## Source lock before inference

1. Prior: external `D:/CodeProjects/research-paper/research_programme/runs_ldm/diff_s0.pt`, SHA256 `7c4ada716b43441299e0c77f944774e4d5147a23dc976f8c2cea324b7d18835b`. Expected configuration: epochs3000, ch96, latent side6, steps500, embedding192, condition dimension5, v-prediction; metadata observations in [recovery receipt](<recovery-training-lineage-v1.json>). Require actual loaded state compatibility; metadata alone is not validation.
2. Decoder: external `D:/CodeProjects/research-paper/research_programme/runs_ldm/vae.pt`, SHA256 `cd81db42ec3d2f6ca75c857fe0d180b670e686468fd0232cee3f6c79ff32c973`; ch96/base160/hi16/down8/latent side6, output48 cubed. Require strict state loading. Do not silently use another decoder.
3. Frozen model implementation: [ldm.py](<evidence-v2/research_programme/gd/ldm.py>), SHA256 `131c502d04232e40b9b2decb2d248c3b2f6781a16d8a856e3d9b2793a3dcb472`. Import isolation must prevent resolving a different gd module or executing unrelated training/report routines. Record transitive imports. If CPU compatibility requires a mathematical/model change, stop rather than patch within this pilot.
4. Conditions: [regime_targets.json](<evidence-v2/research_programme/data/regime_targets.json>), SHA256 `649b9d5a361fe87ac13fef1291b37c62f83299fd78e73a581338e6663e33a10c`. For each named regime use exactly its recorded five `target_normalised` entries converted to float32. Record their actual values and ordering in the pre-inference receipt. Their upstream labels are simulation-derived; surrogate/split limitations remain.
5. Whitening: external `D:/CodeProjects/research-paper/research_programme/runs_ldm/latents.npz`, observed359,221,666 bytes. Before any inference, content-pin the entire compressed file by streaming SHA256, with explicit512 MiB per-file and1 GiB total source-I/O cap for this acquisition phase. This is a narrowly scoped I/O authorization, NOT a change to the analyzer's existing96 MiB default. Read only `mu` and `sd`, each expected shape `(1,96,1,1,1)`, floating, finite, strictly positive sd. Cap each decompressed entry at64 KiB. Never materialize train/val arrays. Persist the normalization hash and source metadata before viewing any outputs; abort if any required source changes between acquisition and sampling. Do not recompute normalization or fall back.
6. Record source size/mtime and hash before/after access. Hash mismatch or sharing failure stops the pilot. Never write to live sources, checkpoints, the old sample archive or existing result directories. The original backup remains preserved, not used as a fallback.

## Frozen sampling choices

- CPU only, `CUDA_VISIBLE_DEVICES` hidden before imports, one Torch/OMP/MKL/OpenBLAS thread, inference/no-grad only.
- Exactly one sample for each regime, in fixed order: endurance_hover, dash, long_range_cruise. Reset a CPU generator to seed17 for each case. This is a shared-noise within-checkpoint intervention, not independent training replication. Persist noise/config identity.
- EMA enabled with complete expected key/shape coverage; reject missing/nonfinite/incompatible EMA rather than reverting to raw weights.
- Existing DDIM sampler,20 steps, guidance weight1.0, s_max6.0, t_start=None, a_floor0.01, prediction v. Record the actual selected timestep sequence. These settings are inherited technical-pilot choices, not claimed optimal or unbiased confirmation hyperparameters. At w=1 the pinned sampler uses its conditional prediction; there is no unconditional comparison in this pilot.
- Undo whitening as `z = z_standardized * sd + mu`. Decode one latent at a time. Threshold logits strictly greater than0 into uint8 occupancy48x48x48. Record latent/logit finite checks, latent shape, occupied voxel count/fraction and elapsed time.
- Retain empty, disconnected or otherwise poor outputs. No selection, resampling, threshold tuning, guidance sweep, topology repair or favorable-image replacement. Failure of one case stays a null with a reason.

## Immutable outputs and audit trail

Create exactly one new exclusive output directory under task-owned `research_programme/release_dec07/pilot_epoch3000_v2/`; refuse if it already exists. Source hashes/config/preflight status must be durably written before inference. Use per-case exclusive files and incremental status records, with final output SHA256 manifest. Keep all three cases, including failure records; any projection sheet must include every completed case in fixed order, voxel-axis labels and no claim of physical orientation. Occupancy data cap2 MiB, total artifacts cap10 MiB. Do not import unverified historical figures.

## Admission, limits and failure behavior

Run the global resource gate immediately before any job. This pilot needs at least4 GiB free, no competing task-owned model job, and no GPU use; although CPU-only, treat Torch/model loading as a heavy allocation until its footprint is measured. If not admitted, queue without importing Torch. Check free memory, top working sets and vmmemWSL before/after. Never terminate unrelated work.

Owned child hard caps: one CPU thread, working set1536 MiB, total wall120 seconds, three cases. A parent watchdog must enforce time and memory, with task-owned PID recorded before execution; terminate only that PID and any proven task-owned descendants on a violation. No automatic retry after timeout/OOM. Ensure a parent terminal receipt distinguishes exit0, nonzero, killed, partial and timeout; the child must not turn exceptions into exit0. Persist completed cases before further work. A killed/uncompleted case is null, never a result. Record package/environment versions without installation or environment mutation.

## Implementation readiness and verification

No maintained runner implementation is included here. Before implementation, reconcile the user's requirements-grill instruction and approved spec; preserve explicit strict test-first obligations where applicable. Tests must cover source/whitening/EMA incompatibility refusal, fixed protocol parameters, CPU isolation, no live or output overwrite, partial/failure receipts, watchdog-owned-PID boundaries and timeout/working-set termination. Independently verify watchdog behavior using a tiny dummy child before a model load. Passing a runner test is not successful sampling; successful sampling is not successful scientific confirmation.

## Acceptance and next stage

Technical pilot acceptance: input-lock receipt precedes inference; each case has an attributable output or explicit failure; no source/output overwrite; resource and exit receipts exist; no hidden fallback. All three successful outputs would establish only technical execution and attribution at this sampler configuration.

Afterward inspect every output, report negative results, and separately decide whether a properly powered, matched-control, independent-seed conditioning study and independently validated CFD are feasible. Do not label development data as untouched evaluation. Full paper remains incomplete regardless of this pilot's outcome.
