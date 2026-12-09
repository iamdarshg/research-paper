# Pilot protocol v2 — amendment 1/2: reported memory cap and launch threshold

Protocol v2 was sealed at "at least 4 GiB free, one heavy job admitted". The pilot never ran. Every attempt from round 19 (2026-12-08) to round 26 was refused at admission, with the gate reporting `pressure` and free memory measuring between 1.84 and 4.02 GiB. The runner, its watchdog and its tests were built and code-reviewed in that window, but no trained-weight inference occurred. Therefore no sample exists, and no outcome has been observed.

## The problem with the old threshold

4 GiB of free RAM does not cover a 1.5 GiB child plus the memory the host needs at the moment the child is admitted. The threshold was self-defeating: on this machine the gate and the measured free memory rarely both cleared 4 GiB.

The 1,536 MiB watchdog was also a unit error. It was written as `memory_bytes=1536*1024**2`, which is fine for an integer that the child enforces, but the protocol prose described the cap as "4 GiB". The child actually enforced 1.5 GiB, not 4 GiB. This is recorded, not hidden.

## Amendment 1 (2026-12-08, before any sample existed)

The user's first instruction was that 75% of the reported memory cap is the usable true cap. Applied with a 6 GiB reported cap, that means a usable cap of 4.5 GiB and a 5 GiB launch threshold. Taken alone, this would have made the pilot harder to start, because it raises the launch threshold from 4 GiB to 5 GiB.

The user then revised the instruction: "let the cap be 4gb, then you can run it now!" This is the authoritative final setting and is what the runner now implements.

- Reported cap: 4 GiB.
- Launch threshold: 4 GiB free measured by the OS, plus the global gate allowing at least one heavy job.
- Child watchdog cap: 4 GiB, in place of the old 1,536 MiB.
- 75% rule: the 4 GiB reported cap times 0.75 gives a 3 GiB usable share. That is *below* the 4 GiB the user asked to run at, so the requested setting is the one that takes precedence. The runner therefore enforces 4 GiB. The 4 GiB watchdog cap is fire-then-measure: it is sampled every 25 ms and does not prevent a brief allocation spike.
- The unit bug in the old code is fixed: `TotalVisibleMemorySize` is in kilobytes, and the helper now converts kB to bytes explicitly. The effective threshold no longer depends on that conversion.

## What this amendment does not do

It does not relax the scientific standard. A run that completes under this cap is three illustrative samples with full provenance, not validation. A run that fails records the failure, and the failure stays visible. There is no automatic retry, and no tuning of sampler parameters to obtain a preferred geometry.

## Outcome — 2026-12-08, round 31: RUN COMPLETED

Admission cleared at 4.46 GiB with a heavy job allowed. The pilot ran once and terminated `complete` (returncode 0, 34.5 s total, 1 process launch, peak sampled child RSS 717 MiB of the 4 GiB cap, ~4.0–4.4 s per case). Output is `research_programme/release_dec07/pilot_epoch3000_v2/` with 11 files, all manifest hashes re-verified in one pass.

| case | occupied voxels | fraction | bbox min | bbox max |
|---|---|---|---|---|
| endurance_hover | 74 | 0.00067 | (5,7,20) | (41,34,28) |
| dash | 209 | 0.00189 | (10,14,19) | (42,41,29) |
| long_range_cruise | 80 | 0.00072 | (4,14,20) | (41,36,29) |

The fraction of occupied voxels is roughly 0.07–0.19%, far below the ~1.7–2.1% occupancy the corpus is described as having. The boxes are large and diffuse, not compact rotor-bearing bodies. **Interpretation, stated bluntly: this is a negative result.** Three samples from the epoch-3000 prior, at fixed shared noise and the frozen DDIM20/v/w=1 settings, do not produce aircraft-like multirotor silhouettes at the stored decode threshold. A single run cannot separate a threshold/thresholding mismatch from a prior-quality failure from an epoch-3000 overfit or a v-prediction sampling mismatch; it does show that the three illustrative samples cannot be presented as evidence of realistic free generation.

The timestep receipt is a reference reimplementation, not the sampler's own schedule: `[466,441,…,25,0]`, 20 steps, `ab>=0.01` cutoff. It is not independently proven to equal the DDIM selection inside `sample()`. That remains an unresolved provenance gap.

Nothing in the manuscript may now cite this pilot as a positive generation result. It may cite it, with the table above, only as resolved evidence that the protocol can run end to end, and as negative untuned results. Whether the run should be re-evaluated at a looser decode threshold is a **new, separate, preregistered** question. It must not be folded into this amendment after the fact.

## Earlier outcome — 2026-12-08, rounds 28–30

No sample yet. Two distinct obstacles were hit after the 4 GiB setting was accepted, both recorded here so that nothing is presented as a successful run:

1. **Code defect in the admission probe.** The first attempt with the new thresholds crashed with `NameError: _free_memory`. The fix assigns to `free_memory.last_total`, which is the enclosing function object. A Windows-only regression test now calls the live probe. Full scoped suite is green at 54 tests.
2. **Free memory fell below the launch threshold during verification.** Immediately after the suite finished, the gate measured 2.79 GiB free (`pressure`, no heavy jobs), and the admission check refused properly with a receipt: `status denied, free_bytes 3,025,649,664 < 4,294,967,296`. No output directory was reserved, no model was imported, no weights were read.

The 4 GiB setting is in force. Admission is host memory, not a protocol limit, so the pilot stays queued and will run on the first check where the gate admits a heavy job and at least 4 GiB is free. It will not be retried after a timeout, it will not run below 4 GiB, and it will not be relaxed further to obtain a sample.