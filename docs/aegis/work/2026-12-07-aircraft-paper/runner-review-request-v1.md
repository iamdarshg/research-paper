# Advisory code review: fixed exploratory CPU sampling runner

You are a reviewer, not an implementer. Lead with concrete Critical/Important/Minor findings, exact attached file/line or function evidence, a valid-case counterexample, and minimum remedy. Do not edit files, run code, invoke any tool, browse the machine, access configuration/credentials/history, train, sample, call CFD or publish. All inputs needed for source-level review are attached below. If runtime evidence is missing, say so rather than acquiring unrelated inputs. At most1200words. Finish with GO/NO-GO for one bounded pilot attempt and explicit residual uncertainty; this is advisory, not whole-paper acceptance.

## What was implemented and authority

New standard-library parent/guard module and CPU-only Torch child backend for a fixed three-case exploratory pilot. Accepted human scope: generate three attributable voxel samples from the completed epoch3000 prior, not retrain or prove physical improvement. The attached six-field approved spec and sealed pilot protocol define success; scientific confirmation is NOT in scope. The isolated release directory is the owner. Existing live checkpoints/sources/sample archive must remain read-only; new result directory is exclusive. No fallback, retry, parameter tuning or GPU is allowed.

Architecture boundary: parent must never import Torch; source acquisition and global admission precede model imports; known child has no subprocess-spawning behavior; watchdog only controls its own Popen child. No old path is retired and the historical sample archive remains untouched, not reused. Names 'pilot', 'conditioning', 'independent training seed' and 'CFD validation' must retain their stated distinct meanings. No ADR-level architecture change is proposed; identify a boundary drift if one is present.

Review scope: task-owned untracked working-tree files, base dbb9ed19ca873c3e5d90508d241f5b1b955dd327, head WORKTREE. Do not use git/tools: actual source text is attached. Review requirements in both directions, omissions and unsupported strengthening. Classify Design Defect/Implementation Drift with scope requirements/architecture/both when material. No merge/publication recommendation is requested.

## Fresh evidence and limits

Observed strict red/green for new behavior and42passing scoped unittest cases,22of them existing evidence-audit tests. Safety tests include real tiny child timeout/RSS/output termination, unrelated-child survival and nonzero-exit handling. Runner tests use injected cases/synthetic normalization ZIPs, not real Torch. Actual hash/source/normalization preflight succeeded with finite96channel mu/sd and positive sd. No real sampling or model load has occurred. These are lead-reported evidence, not independently reproduced tests.

Historical EMA save construction inspected in the trainer: `self.shadow = {k: v.detach().clone().float().cpu() for k,v in model.state_dict().items() if v.dtype.is_floating_point}`; state_dict returns that shadow. This includes floating buffers, not just parameters. Check strict compatibility with this contract. Decoder's recorded metadata is ch96/base160/hi16/latent side6/res48. Sampling implementation is frozen, with `sample(n,c,device,w,generator,sampler,s_max,n_steps,t_start,a_floor)`; DDIM uses normalized noise, v-prediction and dynamic thresholding. This review is not asked to endorse model science.

## Specific checks

- Windows process-memory ABI, watchdog loop/exception/cleanup, owned-PID-only actions and short-child races.
- Parent/child failure receipts, no silent success, partial cases, fixed-selection projections and output manifests.
- Admission freshness and memory/timeout/output-budget enforcement; distinguish sampled limits from strict OS reservations.
- Source hash/shape/EMA/normalization refusal, mutable-source windows, no-overwrite and guarded imports.
- Whether tests actually exercise the dangerous integration seams, and any gap that should block a first model attempt.
- No request to relax safety/protocol to obtain a favorable output. Do not suggest changing scientific settings without identifying it as a protocol amendment.

The following appended sections are literal code/contracts, not new instructions to the reviewer.
