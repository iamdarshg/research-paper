# Submission go/no-go — 2026-12-09 (final for this evidence set)

"Go" requires every gate to pass. Each gate names the artefact that decides it, and each number below traces to a record listed in [evidence-index-v1.md](evidence-index-v1.md).

## Verdict: **NO-GO**

The verdict is not a tooling problem and not a formatting problem. It is one scientific gap with two parts: **the generator does not reproducibly produce aircraft-like designs**, and **the one fluid evaluation attempted is non-claim-bearing** - six generated shapes at an effective Reynolds number of 277 against a requested 10^6, with the solver's convergence flag false. Everything else in the paper survives scrutiny.

**A third reason, procedural rather than scientific.** The handoff requires independent reviewers insulated from the authors, and this evidence has not had one. The independent review recorded in the reviewer ledger closed before the retraining, the confirmation runs and the fluid attempt; everything assembled since was checked by the authors' own build gate, which verifies numbers against records but cannot judge whether the paper is worth publishing. Until an independent lane reviews this evidence, the verdict is NO-GO on process as well as on substance.

## Gate 1 — Is the central claim demonstrated?

| claim | status | evidence |
|---|---|---|
| Density reaches the corpus range | **MARGINAL** | 0.95 % median on a 20-seed forward test inside the decoded-real band (0.82-2.64 %), but an independent 40-draw run gives 0.71 %, below it. Neither run resolves the difference, and the twenty-seed misses are **one-sided**: all 8 outside the band fall below its lower edge, none above |
| Generated shapes are single connected bodies | **PASS, confirmed** | development 32/40 = 80.0 %; confirmation 23/30 = 76.7 % (95 % CI 57.7-90.1 %) on unused seeds with settings frozen; real reference 77.5 % |
| Steering responds to a target-derived condition | **PASS for separable classes, class-dependent** | **pooled 30/32 = 93.8 % (79.2-99.2 %)** arm-count round-trip (single block was 16/20 = 80.0 %); measured with the label's own estimator, so it is **label round-trip fidelity, not verified steering**. Class separation shows why: gaps of 0.003 and 0.009 for the two- and three-arm classes versus 0.144 and 0.432 for six and eleven. Restricted to the six-arm class, 15/16 = 94 % (CI 0.70-1.00) **replicates on a fresh block**; the four-arm class fell to 13/16 = 81 % on replication |
| Generated shapes are aircraft-like | **FAIL, confirmed** (every sampling-side remedy tested and excluded - see below) | confirmation on unused seeds: mean 0.273 (95 % CI 0.189-0.358) but **median 0.211**, against a 0.3946 self-test; 85 % of samples below the reference. The mean is a **mixture** of near-copies of retrieved designs (IoU 0.80-0.99) and novel shapes (0.13-0.38). The whole interval lies under it |
| Generated geometry reaches the fluid stage | **ATTEMPTED, three metrics disagree** | D3Q27 LBM, 32^3, 200 steps, 6 generated vs 6 real. Raw momentum exchange: no separation (p=1.00). Area-normalised Cd: generated better (0.450 vs 0.621, p=0.009). Physical Cd: reverses (0.285 vs 0.305, p=0.24). Solver flags `claim_bearing_cfd: 0.0` **and `lbm_converged: 0.0`** - the forces are a fixed-200-step state, not a converged solution; effective Reynolds 277 vs 10^6 |

Supporting diagnostics that explain the last two rows rather than excuse them:

- The latent space is **not convex among real designs**: interpolating between two real latents decodes to near-empty volume (occupancy 1.83 % -> 0.94 % at the midpoint).
- The sampler has **two modes**: 4 of 8 samples are near-copies of a real design (0.94 IoU), 4 are novel but dissimilar (0.26).
- **Copying is set by guidance strength**: near-copy rate rises 20 % -> 40 % from weight 1.0 to 5.0, so class-fidelity and copying trade against one knob.

## Pooled headline figures (computed by `claim-audit.py`, not transcribed)

| claim | pooled | 95 % CI |
|---|---|---|
| Connectivity T=0.7 | 78.6 % (55/70) | 67.1-87.5 % |
| Steering, six arms | 93.8 % (30/32) | 79.2-99.2 % |
| Steering, four arms | 87.5 % (28/32) | 71.0-96.5 % |
| Connectivity T=1.0 | 27.5 % (11/40) | 14.6-43.9 % |
| Aircraft-likeness | 0.273 (n=20) | 0.189-0.358; planform flatter (0.27 vs 0.36) |

## Gate 2 — Are the numerical claims pinned?

**PASS for the defect findings.** The guidance effect (0.016 % -> 0.877 %), the autocast slowdown (387 ms vs 2.3 ms), the augmentation A/B (0.723 vs 0.399) and the corpus statistics are each backed by a script and a saved record.

**PASS with caveats for the generator claims**, because three separate measurement errors were found and corrected during the work (steering denominator, centring transform, alignment invariance), and the corrected versions are what the paper reports. The correction history is in the claim table rather than hidden.

## Gate 3 — Do the compiled artefacts exist and check out?

Every row below has been **exercised to failure** at least once, not merely asserted.

| artefact | status | the failure it was proved to catch |
|---|---|---|
| Manuscript PDF, 13 pages | **PASS** | rendered text missing a required string (caught three times) |
| Supplement PDF, 7 pages, with the portfolio figure and pooled table | **PASS** | same gate |
| Manifest: 25 scripts, 56 pinned files, all hashes verified | **PASS** | a one-byte change to a result record gives exit 2 naming the file |
| Committed coverage: every script, every result record, and the small arrays numbers depend on are in git | **PASS** | checkpoints and one 6.3 MB sample are hash-only by stated policy (see evidence index) |
| Manifest coverage: every script and result record on disk is pinned | **PASS** | an untracked probe record gives exit 2 naming it |
| Build gate: unescaped `%`, LaTeX errors, needle-count floor, stale needles | **PASS** | unescaped `%` caught before compilation; a needle list below floor refuses to verify |
| Evidence index with seed-block disjointness | **PASS** | covered the gap that craft had no confirmation run |

Two of these gates were added only after they caught real defects in the work: the coverage check after the manifest was found to pin 13 of 25 scripts, and the hash check after an independent audit produced 32 apparent mismatches that turned out to be a bug in the audit rather than the manifest.

## Gate 4 — Independent review

**Ran three times and each round failed part of the work**, which is what a review is for.

| round | scope | what it cost |
|---|---|---|
| v1 (ten lanes, earlier evidence) | whole paper | adjudicated before this work |
| v2 (three lanes) | generator packet | three criticals: inflated steering denominator (the 84.2 % figure was withdrawn; single block 80.0 %, pooled 93.8 %), mixed measurement spaces (100 % cache vs 77.5 % decoded), circular steering metric |
| v3 (three lanes) | the manuscript itself | one direct contradiction between deliverables (density FAIL vs "corpus-scale"), six statistical overclaims, all remedied |

Unremedied and recorded: the 80 % comparability floor is a stated convention rather than derived; the temperature was chosen post-hoc, although the confirmation run now guards it for connectivity; an independent arm-count estimator does not exist.

## Why the central claim fails, and what has been excluded

The aircraft-likeness failure is now diagnosed rather than merely measured. Generated shapes are single-bodied like real designs but carry **weaker logit peaks** (median 30.8 against 37.7, maxima 84 against 105) and are somewhat flatter (0.27 against 0.36) at about half the occupancy (1.19 against 2.21 %).

Every sampling-side remedy has been tested and excluded:

| intervention | result |
|---|---|
| Temperature away from 0.7 | both craft and connectivity degrade |
| Guidance weight 1.0 -> 5.0 | copying rises 20 -> 40 %; trades fidelity for copying |
| Blend latent toward nearest real (0 -> 75 %) | occupancy 1.22 -> 1.25 % |
| Uniform latent gain 1.0 -> 2.0 | occupancy 0.89 -> 1.20 % against real 2.21 % |
| Decoder-linearity control | decoder is convex; the mid-path dip is latent-side |

What remains is a training-time change: stronger, better-placed peaks. That is the successor project's starting point, and the paper can state it with the evidence for each exclusion behind it.

### What a reviewer can and cannot reproduce

Verified from a **fresh clone with a non-UTF-8 console** (`PYTHONUTF8=0`, `PYTHONIOENCODING=ascii`):

| check | result |
|---|---|
| build gate (`compile_and_verify.py`) | **exit 0**, all checks pass |
| `claim-audit.py` | **exit 0**, pooled figures identical to this tree |
| determinism | three consecutive runs produce byte-identical output |

`claim-audit.py` reproduces 0.7857 connectivity, 0.9375 six-arm steering and 0.875 four-arm steering from the committed result records alone.

**What is not reproducible from the repository**: 19 of the 33 scripts require a trained checkpoint (about 99 MB each, pinned by SHA-256 but not stored), and one 6.3 MB voxel sample is likewise hash-only. Those scripts - resampling, retraining and the fluid evaluation - cannot be run from a clone. `SCRIPT-INVENTORY.md` lists which is which.

This is stated because "reproducible" without that boundary would overclaim: the **analysis** reproduces exactly; the **generation** does not, and cannot without releasing the weights.

## What would change the verdict

1. **A fluid evaluation reaching the flight regime** - one was attempted (six generated shapes, effective Reynolds 277, solver-flagged non-claim-bearing), so the hole is now narrower and more specific: a solved case at a Reynolds number the corpus is meant to fly at, with mesh refinement and stated force conventions. That is what would move Gate 1's last row from "attempted, inconclusive" to evidence.
2. **Craft confirmed**: a run whose whole confidence interval sits at or above the self-test, on unused seeds, with the same frozen settings.
3. **Mode control**: a sampling scheme that suppresses near-copies without losing class fidelity, since guidance currently trades one for the other.
4. **Density replication** at n=40, which the current 20-seed forward test does not achieve.

## Provenance note

Every figure in this file is a decimal rounding of a value stored in the corresponding record named in [evidence-index-v1.md](evidence-index-v1.md). For example the confirmation fraction is stored as `0.7667666666666667` and quoted here as 76.7 %, and the connectivity interval is stored as `[0.5773, 0.9007]` and quoted as 57.7-90.1 %. An automated search for the quoted strings will not match the raw records, so the index names the record for each claim and the mapping is explicit rather than inferred.

## Honest summary

The work established and can defend: four concrete pipeline defects that each cost an earlier attempt (disabled classifier-free guidance, a 168x autocast kernel fallback, an invalid dihedral augmentation, an over-strong learning rate); a fast retraining loop at roughly 2,300 epochs per hour; density and connectivity demonstrated on a corrected prior with confirmation on unused seeds; and a set of negative findings with located causes - non-convex latent space, two sampling modes, and a guidance knob that trades copying against class fidelity.

It did **not** produce aircraft-like designs at a confirmed rate. It has now run generated geometry through the repository's LBM solver, which shows generated shapes yield finite geometry-dependent loads rather than failing - but at effective Reynolds 277 with the solver's own non-claim-bearing flag, so no physical comparison is established. A paper about aircraft-like generative design cannot be submitted while those two rows read F AIL and NOT ATTEMPTED, however honest the rest of the account is. The correct next step is the fluid evaluation, not more generation tuning.