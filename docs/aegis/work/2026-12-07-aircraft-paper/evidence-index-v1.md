# Evidence index — every result record, its seed block, and what it supports

Built 2026-12-09 from the records in `research_programme/release_dec07/fastrun-arm/`. The point of this file is that **seed blocks must be disjoint between a development result and the confirmation of that result**, and that every number in the paper traces to one of these records.

| record | seeds | setting | what it supports | status |
|---|---|---|---|---|
| `temperature-sweep-*` | 50000-50019 | w=1.5, T in {1.0,0.7,0.5,0.3} | connectivity is governed by sampling temperature | development (T=0.7 chosen here) |
| `forward-band-*` | 30000-30019 | T=0.7, band frozen from decoded-real p10-p90 | density inside the decoded band | forward test of band |
| `temp07-n40-*` | 70000-70039 | T=0.7 | connectivity 32/40 = 80.0 % | development figure |
| `craft-confirmation-*` | **96500-96519** | T=0.7, w=1.5 frozen | craft 0.273 (CI 0.189-0.358) vs 0.395 self-test | **confirmation** |
| `confirmation-*` | **95000-95029** | T=0.7 frozen before sampling | connectivity 23/30 = 76.7 %; craft 0.352 | **confirmation** |
| `connectivity-n40-*` | 20000-20039 | T=1.0 | unit-temperature baseline 11/40 = 27.5 % | development |
| `steering-test` | 10001-10005 | w=1.5, T=1.5-era | arm-count round-trip 16/20 = 80.0 % | development, caveated |
| `aircraft-likeness-*` | 80000+ | T=0.7 | **withdrawn** - centring transform corrupted volumes | superseded |
| `aircraft-likeness-aligned-*` | 89000+ | T=0.7 | craft 0.241 vs self-test 0.395 | superseded by v3 gating |
| `perturbation-control-v3-*` | 89000+, 92000+ | T=0.7, translation-searched | perturbed real design 0.424 vs generated 0.241 | current |
| `distinctness-*` | 96000+ | T=0.7 | two sampling modes: near-copy 0.938 vs novel 0.262 | current |
| `guidance-copying-*` | 97000+ | w in {1,2,3,5}, T=0.7 | near-copy rate rises 20 % -> 40 % with guidance | current |
| `cfd-generated/cfd-first-*` | 97000+, real 500-505 | D3Q27 LBM 32^3, 200 steps | first fluid run on generated geometry; three metrics disagree in sign; non-claim-bearing | current |
| `temperature-craft-control-*` | 99500+ | T in {0.7,0.85,1.0} | no temperature recovers craft; both degrade | current |
| `class-separation.json` | corpus labels | cosine within vs between arm classes | steering is class-dependent, explains copying | current |
| `steering-separable-*` | 97000-97015 | w=1.5, T=0.7, classes 4 and 6 | 15/16 = 94 % each on separable classes | current (seed block overlaps the guidance sweep) |
| `steering-separable-replication-*` | **110000-110031** | w=1.5, T=0.7, classes 4 and 6 | six arms 15/16 replicates; four arms 13/16 | **replication** |
| `real-occupancy-distribution-*` | corpus, N=200 | decoded occupancy spread | density band covers bulk, not population | current |
| `planform-metrics-*` | 120000+ gen, 100 real | flatness and occupancy | generated flatter, half occupancy | current |
| `recall-blend-*` | 130000+ | latent blend alpha 0-0.75 | blending does not repair occupancy | current |
| `decoder-linearity-*` | corpus pairs | decode(mid) vs mean logits | decoder convex; dip is latent-side | current |
| `interp-distance-*` | 20 random real pairs | midpoint occupancy vs distance | dip local, not global | current |
| portfolio figure | 99000+, 99100+, 99200+ | three guidance rows | 12/18 connected, rows independent | current |

## Disjointness audit

- The confirmation block (95000-95029) is disjoint from every development block used to choose T=0.7 (50000, 30000, 70000).
- The portfolio blocks (99000, 99100, 99200) are disjoint from each other - the earlier version reused one block across rows, which produced a spurious 18/18 and is withdrawn.
- The guidance sweep (97000) and the distinctness check (96000) are disjoint from the confirmation block.

## Claim-to-record trace (verified 2026-12-10)

Each go/no-go Gate 1 figure traced to its record and confirmed present by string:

| gate row | quoted | record | value in record |
|---|---|---|---|
| Density | 0.95 % median, 12/20 in band | `forward-band-*` | `median_occupancy` 0.00949, `samples_in_band` 12, `median_in_band` true |
| Density (n=40) | 0.71 % | `temp07-n40-*` | `median_occupancy` 0.00706 |
| Connectivity | 76.7 % (57.7-90.1 %) | `confirmation-*` | `fraction` 0.7667, `ci95` [0.5773, 0.9007] |
| Connectivity pooled | 78.6 % (55/70) | `claim-audit.json` | computed from `temp07-n40` + `confirmation` |
| Steering six arms | 93.8 % (30/32) | `steering-separable-*` + replication | 15/16 and 15/16 |
| Steering four arms | 87.5 % (28/32) | same | 15/16 and 13/16 |
| Aircraft-likeness | 0.273 (0.189-0.358) | `craft-confirmation-*` | `mean` 0.2733, `ci95_mean` [0.1890, 0.3576], `selftest` 0.3946 |
| Fluid evaluation | 0.621 vs 0.450, Reynolds 277 | `cfd-generated/cfd-first-*` | `raw_projected_drag_coefficient`, `effective_reynolds` 277.13, `claim_bearing_cfd` 0.0 |

Every record above appears in the table at the top of this file, so each quoted number has a named provenance and a pinned hash.

## What is in git and what is hash-only

Two classes of file, stated so reproduction is not overstated:

**Committed** - every script, every result JSON, `claim-audit.json`, `class-separation.json`, the small arrays that a number depends on (`arm_labels.npy` 4 KB: the arm-count class assignment every steering figure is computed against; `cond_rows.npy`), the manifest, the PDFs and this file.

**Hash-only** - model checkpoints (`*.pt`, about 99 MB each) and one 6.3 MB voxel sample. These are identified by SHA-256 in `generator-manifest.json` and are excluded from git by `research_programme/release_dec07/.gitignore`. Their hashes are checked by the build gate, so a local copy cannot drift unnoticed, but a fresh clone does **not** contain the weights and cannot regenerate a sample without them.

**This was tested, not asserted.** A fresh clone of the repository was made and `claim-audit.py` run from it alone; it reproduced the pooled figures exactly - connectivity 0.7857 (55/70), six-arm steering 0.9375 (30/32), four-arm steering 0.875 (28/32), identical to the working tree. A reader therefore can: re-run every analysis over the committed result records, and verify every claim against them. A reader cannot, from the repository alone: retrain, resample, or rerun the fluid evaluation, because those need the checkpoints.

## Two hashes that are correctly different

`fastrun-arm/fast_prior.pt` is pinned two ways, and they do not match - by design:

| what | value | what it proves |
|---|---|---|
| file SHA-256 | `7f5682e2…5cbee75af` | the exact bytes on disk; this is the manifest entry and the build gate checks it |
| state-dict SHA-256 | `7957936e…7ca8bc0` | the tensor contents: 72 tensors, 8,238,367 parameters, epoch 4,840 |

The file hash covers the torch container (pickle framing, key order, metadata), the state-dict hash covers only the numbers. Neither is a substitute for the other, and a reviewer who computes the second and finds it differs from the first has found the container, not an error.

## Recorded flags a reader should not have to discover

Two fields in the result records contradict a casual reading of the tables above:

| record | field | value | meaning |
|---|---|---|---|
| `cfd-generated/cfd-first-*` | `lbm_converged` | **0.0** | the fluid run is a fixed-200-step state, not a converged solution |
| `craft-confirmation-*` | `median` | **0.211** (mean 0.273) | left-skewed; the typical sample is well below the mean |
| `forward-band-*` | `values` | 8 of 20 below the band, **0 above** | the density misses are one-sided (too sparse, never too dense) - the run is marginal, not established |

Both are now stated in the manuscript, the claim table and the go/no-go. They are repeated here because anyone reading the index alone would otherwise see only the summary statistics.

## Known gaps in this index

- `steering-test.json` is a single overwritten record; the intermediate checkpoints (858 and 2,001 epochs) that once "passed" were trained over in place and cannot be re-measured. Their figures are withdrawn in the manuscript.
- Craft now has a dedicated confirmation: `craft-confirmation-*` on seeds 96500-96519 gives 0.273 (95 % CI 0.189-0.358) against a 0.3946 self-test, with 85 % of samples below the reference. The whole interval lies under the reference.
- A fluid evaluation of generated geometry now exists (`cfd-generated/cfd-first-*`) but is **non-claim-bearing**: effective Reynolds 277 against 10^6 requested, solver flag 0.0. It establishes feasibility, not physical validity.