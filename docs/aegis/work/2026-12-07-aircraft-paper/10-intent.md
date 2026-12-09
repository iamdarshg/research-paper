# Aircraft diffusion paper: approved release workstream

## Goal and authority

Finish **Toward Generative Design of Aircraft-Like Structures with Diffusion Models and CFD-Informed Evaluation** for civilian aerospace engineers. Authority: `C:\Users\Darsh Gupta\PCB-Workflow\Research-Paper-Approved-Handoff-Dec07.md`, read before execution. The older `Research-Paper-Original-Goal.md` supplies historical context only; its expired deadline and subsequent topology/identifiability pivots do not define this release.

Durable DSH goal: `goal-29b852cd-f6bf-4ca0-8c47-8a657f665d26`, created active and armed. Session: Aircraft Diffusion Paper Review and Validation, `session-2f527254-485d-4f4c-9621-1bbb044e2dc1`. Lead is GPT-6.1 Sol, not a Surplus lead. Worker route must be `surplus/deepseek-v4.1-flash-1017`, verified in actual task receipts; no fallback.

## Intent lock and boundaries

The subject is the steerable latent-diffusion voxel pipeline, CFD-informed scoring, and its validation framework. Lead with what a designer specifies, what geometry the system returns, and which design decisions it cannot yet support. Reconstruction is not generation; a learned mission proxy is not independent aerodynamic validation. Topology and metric blindness may motivate validation, not replace the topic. Retain failures, negative results, and reviewer disagreements.

Write only in `D:\CodeProjects\research-paper-codex-release-dec06`, branch `codex/research-release-dec06`, starting HEAD `dbb9ed19ca873c3e5d90508d241f5b1b955dd327`. Read the live `D:\CodeProjects\research-paper` tree only. Its HEAD was `5b5e8be781fdd9aa1bd87c91ca398315cbbe0bc8` with extensive dirty spatial-latent work. Never reset, stash, clean, stop, duplicate, or overwrite live research. No push, publication, submission, dataset upload, profile-policy change, new spending, or credential handling.

## Baseline and architecture

Read-set: approved handoff; original mandate opening/context; live `agents.md`, `research_programme/GOAL.md`, `STATUS.md`, `RELEASE_CANDIDATE.md`; spatial model/trainer/evaluator and regime model; pinned split arrays and result records. Isolated `paper/main.tex` retains the original pipeline topic; isolated `research_programme/manuscript/main.tex` is the obsolete topology-centered draft. The release candidate document is historical and not authority for new claims.

Prefer reuse and audit before retraining. Preserve historical global-vector and newer spatial-latent architectures as distinct experimental arms. Do not silently replace source, checkpoints, preprocessing, or split definitions. All evidence cited in a lane must use the common snapshot manifest. A newer snapshot requires a recorded amendment and all affected reviewers must receive the same version.

Change necessity: initially documentation/evidence acquisition only. No production model or solver edits are authorized by a mere failed claim. A necessary scientific repair must identify its canonical owner and the smallest testable boundary. TDD Route: **strict**, by the user's current red/green instruction; observed failing test before implementation edits, observed passing test after. The snapshot sharing-lock repair has this record in `90-evidence.md`.

## Execution plan and owners

1. **Lead: reconcile and pin.** Inventory current live evidence, jobs and resource budget; stream-hash bounded files without loading model weights. Mark missing, busy and metadata-only records honestly. Select a source only after provenance reconciliation.
2. **Routing prerequisite.** Resolve the supported mixed-provider worker route without changing policy or spawning duplicate sessions. Require requested and actual provider/model receipts. No lane runs while this is unresolved.
3. **Independent investigation wave.** Assign separate read-only workers for model/checkpoint/split provenance, conditioning/statistical protocol, and CFD/canonical-reference provenance. Each gets exact pinned inputs, disjoint report output, compact source-tied findings, and no child parallelism. At current memory pressure admit at most one small job; reassess before any dispatch. Insulate later reviewers from investigators' conclusions.
4. **Lead: register confirmation.** Establish split exposure history, units and geometry/physics join; preregister endpoints, baselines, seeds, sample counts, exclusions, thresholds, multiplicity and stop rules before confirmation. Historical reused validation is exploratory. Do not label a newly reshuffled exposed corpus an untouched test set. Audit before claiming a new independent test exists.
5. **Bounded evidence closure.** Reuse checkpoints where justified. Any new local experiment requires fresh resource gate, no competing GPU/solver owner, explicit RAM/grid/sample/time caps, background execution, per-case records and failure reasons. Do not run training or CFD merely because a stale log appears stopped. Independent training seeds and draws from one checkpoint remain separate units.
6. **Lead manuscript integration.** Revise the paper around the design question, method and verified results; include surrogate calibration limits, independent CFD status, generation quality, conditioning against simple matched controls, diversity, novelty and leakage. Every claim maps source/split/raw data/script to a table or figure. Preserve original source drafts rather than destroying historical evidence.
7. **Ten insulated reviewer lanes.** Use `reviewer-ledger.md`. Each reviews the same pinned release evidence, not other reviews or implementer verdicts. Findings must identify severity, location, reason, remedy and falsification. Lead verifies findings, records disagreements, remedies through experiments or narrower claims, and re-requests affected reviews.
8. **Final verification and delivery.** Compile manuscript and supplement; run code, provenance and mutation tests; inspect rendered pages and numerical/body consistency; record final hashes/bytes/pages. Deliver reproducible code/data manifests, claim-to-evidence table, complete reviewer ledger, and candid submission go/no-go. Internal review is not venue acceptance. Venue/authorship/licensing decisions remain explicitly unresolved if not supplied.

## Verification and stop conditions

Snapshot: copies match SHA256; busy/changing files never marked stable; inaccessible files do not terminate the whole inventory if they are sharing-locked. Scientific claims: raw runs and scripts reproduce the stated populations, with an independent calculation of key numbers. Confirmation thresholds cannot be retrofitted. Absolute aerodynamic validation requires an independently defensible reference and numerical verification, not merely a solver flag or two-grid difference.

A route failure blocks independent dispatch, not all safe read-only analysis. Resource pressure queues compute. Missing unexposed data or canonical reference withholds the corresponding claim. `needs-verification` is not `done`. Finish only with the requested deliverables and explicit disposition of every scientific gate.

Self-review: plan preserves original topic, old/live work and model boundaries; no fallback or duplicate compute; final-delivery step included. Current route and scientific gaps prevent claiming release readiness.
