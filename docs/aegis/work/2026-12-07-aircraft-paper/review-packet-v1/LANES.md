# Ten scoped reviewer lanes — packet v1

Each lane is one OpenCode invocation on `surplus/deepseek-v4.1-flash-1017`, working read-only inside `review-packet-v1/`. No lane may write files, run code, train, solve CFD, or consult another lane's output.

## Packet contents (22 files, 285,218 bytes)

Pinned code: `evidence-v2__research_programme__gd__{ldm.py, ldm_train.py, regime.py, structure_loss.py, stage_a.py}`
Pinned records: `ldm_vae.json`, `ldm_diff_s0.json`, `ldm_pca.json`, `regime_targets.json`, `cond_eval.json`, `cond_train.json`, `headline.json`, `regime_confusion.json`, `split_audit.json`, `structure_loss.json`, `STATUS.md`
Lead analyses: `scientific-reconciliation.md`, `confirmation-protocol-v1.md`, `lineage-metadata-audit.json`, `cfd-independent-unit-audit.json`, `manifest-label-census.json`, `baseline-reconciliation.json`

## Common contract

- Return at most 700 words, then a findings list.
- Every finding: `[CRITICAL|MAJOR|MINOR] <one-line claim>` / evidence: `<file>:<line or key>` / why it matters / minimum remedy.
- State what you examined and what you did not.
- Try to reject the paper's claims. Agreement with the lead is not the goal.
- Do not invent numbers. If a needed number is absent from the packet, say so.

## Lane prompts

R01 — Aerospace usefulness. You are a senior aircraft designer. Given the pipeline as described, state exactly what a designer can specify, what geometry the system returns, and which engineering decisions it still cannot support. Identify claims that an aerospace engineer would reject as meaningless without units, scale, rotor state, or a sizing loop.

R02 — Novelty and prior art. Judge the contribution against latent diffusion for 3D shape generation and against surrogate/CFD-in-the-loop design literature. Name the specific claim that could be novel and the specific claim that is likely already published. Do not invent citations you cannot justify from general knowledge; flag uncertainty.

R03 — Generative modelling. Audit the VAE and diffusion code for correctness and for sampling/generation validity: loss form, decoder path, whitening, EMA handling, prediction parameterization, schedule, guidance. Identify anything that would make reported reconstruction or sample quality misleading.

R04 — Conditioning. Audit how the condition vector is built, normalized, and used. Test whether the reported score separation could arise from the label-construction path rather than genuine steering. Identify the minimum fair controls.

R05 — CFD verification. Judge whether the aerodynamic evidence supports the claims: reference validity, force conventions, reference area, realized Reynolds number, convergence, and whether the comparison populations are what the text says.

R06 — Numerical methods. Examine grid resolution, pooling, LBM settings, realized-versus-requested physics, and the treatment of grid deltas as uncertainty. State which numeric statements are defensible and which are not.

R07 — Statistics and leakage. Audit split construction, exposure history across model versions, replication units (training seeds vs draws vs solver repeats), and whether any reported separation survives its own multiplicity. Identify the single most damaging methodological flaw.

R08 — Reproducibility. Trace whether each numeric result can be regenerated from recorded artifacts. Identify missing lineage that would block reproduction, and any place where a filename is being trusted as provenance.

R09 — Claim and figure consistency. Compare the lead's claim table and reconciliation against the underlying records. Find any statement that outruns its evidence, any number used with the wrong denominator, and any contradiction between documents.

R10 — Skeptical venue reviewer. Write the strongest rejection case in one page, then state the minimum evidence that would make the work publishable in a credible venue, and whether that evidence is achievable with the current artifacts.