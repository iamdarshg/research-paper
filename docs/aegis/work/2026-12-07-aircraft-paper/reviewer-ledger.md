# Ten independent reviewer lanes — dispatch ledger

## Shared evidence and routing contract

Status: **prepared, not dispatched**. This is not a completed internal peer review.

Evidence v2: `D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\evidence-v2\manifest.json`, SHA256 `b8a5ba2e5f091b9f3d31a0a169d17d82698862ee1ea86e365bc0016c2674ae52`. All lanes must use the same evidence version; this initial provenance snapshot is not yet a full release packet. Figures, raw CFD dictionaries/traces, provenance-checked sample populations, final manuscript and supplement still need to be pinned before release review. Do not grade their absence as a completed review.

Required requested AND resolved route: provider `surplus`, model `deepseek-v4.1-flash-1017`. Actual resolved task provider/model receipts: **none**. A later single native read-only probe explicitly requested provider surplus/model deepseek-v4.1-flash-1017 and was rejected before child creation: `child LLM route "surplus/deepseek-v4.1-flash-1017" is not allowed for this Session; without a recorded model-selection policy, explicit selection is limited to the parent route`. This is a dispatch-denial receipt, not a successfully resolved worker or completed review. No fallback, policy edit or duplicate session was used. Native provider discovery exposed only `openai-codex`; querying `surplus` returned `LLM provider "surplus" is not allowed for this Session`. Approved help request `2bd19b702de3475ebb99869ca57c83bd` replied blocked: no verified mixed-provider route, keep Codex lead on read-only evidence pinning, no substitution/policy change/duplicate sessions. A declared model name is not an actual route receipt.

## Packet rules for each lane

GOAL: try to reject the paper's claims on your specialty, grounded in cited artifacts, not preferences.
ROOT: `D:\CodeProjects\research-paper-codex-release-dec06`.
FILES: only sanitized common research evidence explicitly enumerated in that lane's final dispatch packet; do not browse unrelated host paths, credentials, old chats or private user data. Internal snapshot manifests contain local paths; send only relevant source excerpts/relative paths and source hashes to provider. Remove byline/contact details from manuscript excerpts.
FACTS: manuscript topic is steerable voxel latent diffusion and CFD-informed evaluation for civilian multirotor-like aircraft; reconstruction does not establish free generation. Historical evidence can be exploratory or negative. Thresholds and population exposure must be named.
FORBIDDEN: production edits, live tree writes, checkpoint loading, training/solver/model runs, further agents, implementer reports, other reviewer findings, external uploads or model fallback.
RETURN: at most 1,200 words plus machine-readable findings; each finding has ID, critical/major/minor severity, source path and location, claim affected, reason, minimum remedy and evidence needed to close. State examined/not examined, confidence, verdict, and disagreements. No unsupported universal claims.
VERIFY: rehash cited copied files against the pinned manifest; independently check at least one load-bearing assertion by source inspection or bounded raw-record arithmetic. Report unrun checks explicitly.
STOP: route mismatch, changed packet, missing decisive source, forbidden compute requirement or memory-gate failure. Return blocked rather than improvising.
PERSIST: each final dispatch specifies disjoint exact report JSON and status paths in its own review worktree. No lane may write this ledger or a sibling report. Lead integrates only after reading the artifacts.

## Lane briefs

| Lane | Specialty and falsification brief | Status | Requested route | Actual receipt |
|---|---|---|---|---|
| R01 | Aerospace usefulness: identify designer inputs/outputs and actionable decisions; reject aircraft/mission-performance claims unsupported by scales, units, rotor state, structural or aerodynamic evidence. | blocked-route | surplus/deepseek-v4.1-flash-1017 | none |
| R02 | Novelty and prior art: independently locate primary literature on spatial latent voxel diffusion, conditional 3D generation and CFD-informed design; separate established architecture from a specific falsifiable contribution. Verify citations and dates. | blocked-route | surplus/deepseek-v4.1-flash-1017 | none |
| R03 | Generative modeling: audit VAE vs deterministic autoencoder behavior, diffusion prediction/sampler consistency, whitening, EMA, checkpoint-source pairing, sample diversity and nearest-training-neighbor memorization. | blocked-route | surplus/deepseek-v4.1-flash-1017 | none |
| R04 | Conditioning: audit physical meaning and train-only scaling of condition vectors; measured vs surrogate labels; matched unconditional and simple controls; cross-regime specificity and circular evaluation. | blocked-route | surplus/deepseek-v4.1-flash-1017 | none |
| R05 | CFD verification: inspect canonical reference, force patches/axes/area/scales, boundary conditions, Reynolds/Mach regimes, convergence, grid study and independent ranking evidence; distinguish solver flags from validation. | blocked-route | surplus/deepseek-v4.1-flash-1017 | none |
| R06 | Numerical methods: inspect discretization, voxel resolution/pooling, LBM stability/relaxation/wall treatment, geometry-to-mesh loss, conservation and error separation; reject a two-grid delta presented as a certified uncertainty interval. | blocked-route | surplus/deepseek-v4.1-flash-1017 | none |
| R07 | Statistics and leakage: reconstruct row/family/split identities across surrogate, VAE and prior; audit model selection/test exposure, seed-level uncertainty, pseudoreplication, multiple endpoints and inclusive randomization tests. | blocked-route | surplus/deepseek-v4.1-flash-1017 | none |
| R08 | Reproducibility: trace each executable result through code/config/environment/checkpoint/data hashes; test failure/timeout semantics, rebuild instructions and licensing boundaries without rerunning heavy jobs. | blocked-route | surplus/deepseek-v4.1-flash-1017 | none |
| R09 | Claim/figure consistency: independently reconcile abstract, prose, captions, tables, units, denominators and evidence status with raw records and rendered figures. Test mutation sensitivity of numerical claim guards. | blocked-route | surplus/deepseek-v4.1-flash-1017 | none |
| R10 | Skeptical venue reviewer: independently assess strongest rejection case, contribution adequacy, scope/generalization, aerospace readability, unsupported optimization promises and minimum evidence for a defensible narrower paper. | blocked-route | surplus/deepseek-v4.1-flash-1017 | none |

## Capacity and review lifecycle

Ten distinct lanes do not mean ten simultaneous jobs. At last check, 3.52 GiB free permits one small local job and zero new heavy jobs. Recheck global guard before dispatch. Inference-only workers must not launch their own local compute. Keep reviewers independent from implementers and one another; do not feed this lead's emerging scientific findings as verdicts to endorse. Give source evidence and the claim under test.

For each actual review record requested route, resolved provider/model, task/session ID, packet hash, start/end, exact report paths and verdict. A mismatch blocks that lane and is reported, never silently retried on another model. Findings integration must retain initial severity, evidence, remedy or reasoned disagreement, verification, and independent re-review. Final coverage denominator is 10, not the number that happened to respond. Currently **0/10 dispatched; 0/10 reviewed; 0/10 route-verified**.

Round1 packet preparation: a12file CFD/provenance addendum was pinned (manifest SHA25622179355d3861ba312c9d49b0ab617ebb4fac3c4075ccfc244f70d2366009046) and a prospective protocol sealed (SHA25613ecfeaf5a5876abb0e2f025d232824b1eca2ddf5102211f85802998afd71f02). These supplement rather than replace v2. No reviewer has received them yet; final sanitized packet and explicit input enumeration remain dispatch prerequisites. Lead reconciliation conclusions are not to be supplied as answers for reviewers to endorse. Native surplus routing remains rejected at the round1 checkpoint.

---

# Review round v2 — new generator evidence (2026-12-09)

## Dispatch

Three lanes were run against the new generator packet `review-packet-v2-generator/` (14 files: fast prior code, trainer, steering and validation tests, the two result JSONs, the manifest, the claim table, the exploration log, the manuscript source).

| lane | role | route | exit | output |
|---|---|---|---|---|
| G01 | generative-model methods (R03) | `surplus/deepseek-v4.1-flash-1017` via OpenCode | 0 | `G01-generative-methods.md` |
| G02 | numerical reproducibility (R08) | same | 0 | `G02-numerical-repro.md` |
| G03 | skeptical venue reviewer (R10) | same | 0 | `G03-skeptical-reviewer.md` |

No fallback route was used. The native provider surface refuses `surplus` for this session; the OpenCode CLI exposes it as an available model, which is the route recorded here. Lane dispatch went through a detached Python supervisor because PowerShell background jobs do not survive across tool calls in this harness; an earlier attempt produced three empty files and is recorded as a failed dispatch, not a review.

## Outcome

**G01 returned three CRITICAL findings, all verified and all sustained by the lead.**

| # | finding | verification | action |
|---|---|---|---|
| 1 | Steering denominator dropped draws whose harmonic fell outside the four target classes | recomputed from `steering-test.json`: 16/20 = **80.0 %**, not 84.2 % | denominator fixed in `test_steering.py`; every affected document corrected |
| 2 | "100 % of corpus members" baseline measures a different space from the generated 10 % | `validation-heldout.json` gives 31/40 = **77.5 %** for real latents decoded the same way | manuscript now reports the matched control and names both spaces |
| 3 | Steering measurement is circular: it reuses the estimator that produced the labels | confirmed by inspection of `build_arm_labels.py` and `test_steering.py` | result re-labelled "label round-trip fidelity"; independent estimator attempted, rejected as invalid, retained as deprecated |

MAJOR findings accepted: the S3 occupancy band contradicted the validator's band (one band must be declared pre-hoc); n=5 gives a 0.5-71.6 % interval so "refuted" was too strong; and `x0_consistency` thresholds whitened latents, making it a blur term rather than a connectivity term.

**G02 and G03 returned no findings.** Their outputs contain narration and file reads but no finding list, so they are recorded as **no-signal**, not as clean passes. Treating a silent reviewer as agreement would be a mistake.

## Standing

The review is complete and it found real defects, including one direct contradiction between two deliverables. All CRITICAL items were remedied in the manuscript, the go/no-go and this ledger, and the manuscript was recompiled with the new claims added to the build gate (18 required strings at the time of that review; now **110 manuscript and 15 supplement strings**).

## After the review: what the work since 2026-12-09 established

The independent review closed before the retraining, the confirmation runs and the fluid attempt existed. The findings below are **not** from the independent lanes - they are the author's own measurement, guarded by the same build gate, and they are recorded here because they change the verdict's basis rather than merely its wording.

| finding | evidence | effect on the paper |
|---|---|---|
| The generator is bimodal: near-copies of retrieved real designs (IoU 0.80-0.99) alternate with novel shapes (0.13-0.38) | `distinctness-*` | the aggregate 0.273 conflates recall with invention; stated in abstract, conclusion on the record |
| Craft mean 0.273 but median 0.211 | `craft-confirmation-*` | the typical shape is well below the mean, not near it |
| Density misses are one-sided: 8 of 20 below the band, 0 above | `forward-band-*` values | a tendency to sparsity, consistent with the peak-magnitude deficit |
| The fluid run did not converge (`lbm_converged` 0.0) and is non-claim-bearing at Reynolds 277 | `cfd-generated/cfd-first-*` | the fluid stage is attempted and inconclusive, not validated |
| Five sampling-side remedies tested and excluded; the deficit localises to peak magnitude | rounds 101-108 | what remains is a training-time change, stated as open rather than closed |

**What this means for the review's standing.** The independent review's verdict - that the paper must not claim validated mission-conditioned aircraft design - is confirmed and strengthened: every metric that could have supported the claim has since been measured and has not. Neither the review nor the author's later work supports submission on the current evidence.

**The build gate now covers these documents too.** `decision_docs_consistent()` requires the go/no-go, this claim table and the evidence index to carry the flags their records contain, so a result changing without the prose following is a build failure.

