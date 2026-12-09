# Reviewer ledger — v1 results (all ten lanes returned)

Route for every lane: OpenCode `opencode run --model surplus/deepseek-v4.1-flash-1017`, verified by a prior ROUTE_OK call with OpenCode's own attribution footer. Receipt: [route-receipt-opencode-surplus-1017.md](<route-receipt-opencode-surplus-1017.md>).

Packet: [review-packet-v1](<review-packet-v1/>) — historically reported as 22 files, 285,218 bytes; sanitization and immutable hash auditing have not been independently established. Outputs: [review-output-v1](<review-output-v1/>). Each lane was instructed to work read-only, try to reject the claim, and grade findings with file:key evidence and a minimum remedy.

**Recovery qualification:** this was an internal evidence-packet critique, not a demonstrated insulated review of the actual manuscript. The packet omitted manuscript/supplement/figures and raw CFD records, and included lead conclusions and all lane briefs. Independence of reasoning and complete process-success receipts are not established. C/M/m counts and historical interpretations below are provisional reviewer/lead summaries, not adjudicated defects. The [actual-manuscript alignment readback](<manuscript-review-adjudication-v1.md>) separates already-qualified claims from missing experiments. The [R09 pooling allegation](<r09-pooling-adjudication.md>) is not supported by raw-data recomputation. Original transcripts remain unchanged.

| Lane | Verdict | Findings (C/M/m) | One-line summary |
|---|---|---|---|
| R01 aerospace usefulness | reject | 5/4/4 | Conditioning evidence belongs to the abandoned 16-dim global-latent arm; no units, scale, rotor state or sizing loop; targets are empirical centroids relabelled as intents. |
| R02 novelty/prior art | reject | 1/8/0 | Architecture self-declared non-novel; nearest-retrieval beats the conditioned arm on the authors' own metric; no score-in-the-loop, so "improves toward" is not the mechanism tested. |
| R03 generative modelling | reject | 3/7/6 | Sample artifact is not attributable to the checkpoint; the run JSON was not emitted by the pinned trainer; two incompatible IoU definitions; prior fit in 20,736 coordinates at participation ratio 42.92. |
| R04 conditioning | reject | 4/5/3 | Labels and score are the same surrogate; targets are out-of-support; generated mean S exceeds the real population's median S in all three regimes. |
| R05 CFD verification | reject | 7/5/3 | No valid reference; realized Reynolds differs 1.53× across grids; four geometries per arm; a case reaches the solver's area floor; drag-only cannot underwrite a flight-regime claim. |
| R06 numerical methods | reject | 4/7/2 | Grid delta relabelled as a band despite confounded physics; 243–371× Reynolds shortfall; cruise direction reverses under area normalization. |
| R07 statistics/leakage | reject | 4/5/2 | n=768 is 3 checkpoints × 256 draws with effective df 2; no multiplicity control across ≥30 tests; the winning arm's own weak cell fails the packet's stated 0.65 criterion. |
| R08 reproducibility | reject | 3/6/2 | Corpus is unreconstructable from shipped artifacts; the 600-epoch record cannot be bound to one checkpoint; several cited sources are absent from the packet. |
| R09 claim consistency | reject | 5/5/2 (reviewer-reported; not adjudicated counts) | Historical rejection retained. Primary-data adjudication does not support the pooled-denominator allegation; other findings remain provisional. See [pooling adjudication](<r09-pooling-adjudication.md>). |
| R10 skeptical venue | reject | 4/7/2 | No attributable sample artifact; control not capacity-matched; populations disagree across records; minimum publishable evidence exceeds what the current artifacts can supply. |

**10/10 lanes returned a rejection. No lane failed, no model was substituted.** R03's first attempt hit an OpenCode transport error (`Error: OpenAI Chat received content after the finish reason`) and was retried once on the same model.

## Historical convergences (shared-packet agreement; independence not established)

1. **Conditioning evidence is from the wrong model.** R01, R05, R07, R08 and R10 independently found that the steering numbers come from the 16-dim global-latent arm (`cond_train.json`: latent 16, VAE base 12, recon_iou_mean_val 0.525), not the 96×6³ spatial model. This matches the lead's own lineage finding that the saved sample archive is dimensionally incompatible with the current checkpoint.
2. **The score is circular.** R01, R02, R04, R07, R08 and R10 independently identified that `build_conditioning` uses the same surrogate that later scores geometry, so a score rise measures surrogate inversion.
3. **The one fair control defeats the claim.** R01, R02, R04, R05, R06 and R08 all cite `headline.json`: 0 regimes where conditioning wins, 2 where a single scalar rescaling wins, 1 tie.
4. **Generated geometry is not a single airframe.** R01, R10 and the packet's own `structure_loss.json` agree: 3.79–6.78 components versus 1.00 real, plan-IoU 0.44–0.64, lobes 1.18–1.60 versus 3.91.
5. **The split is not family-disjoint.** R01, R04, R06, R07, R08, R10 — `split_audit.json` says `family_disjoint: false`, 1169 straddling rows, contradicting the "family-disjoint" wording elsewhere.
6. **CFD cannot carry a physical claim.** R05, R06, R09, R10: invalid meshes, confounded Reynolds, four geometries, sign-flipping normalization.
7. **Uncertainty is overstated.** R07 is sharpest: effective df is 2, not 766; several others note ±0.01 CIs that assume 768 independent units.

## Reviewers who found different things (preserved disagreements)

- **R03 alone** established that `ldm_diff_s0.json` lacks the `pred`/`aug` keys the pinned trainer always writes, and that `EMA.n` is never checkpointed, so on resume the ramp restarts near d≈0.18. Both are code-level defects invisible to the other lanes.
- **R09 alone** alleged that a duplicated dash denominator invalidated the pooled percentage. **Not supported on primary-data recomputation:** pooled control Cd is 0.21919507481873057 versus dash 0.22972847413295183. Only the CdA medians coincide; all twelve pooled geometries were aggregated. The existing -10.35% Cd and -2.98% CdA changes reproduce. See [adjudication](<r09-pooling-adjudication.md>).
- **R06 alone** computed the 243–371× Reynolds shortfall and the participation-ratio incoherence.
- **R04 alone** found that conditioning uses `adaptive_max_pool3d` on 48³ while the predictor was fitted on a 3×3×3 block-max of 96³ — a pooling mismatch that changes the meaning of every conditioned score.
- **R10 alone** supplied an explicit no-information baseline estimate (S(z=0)≈0.75 above every arm mean) and flagged it as its own arithmetic rather than a recorded number.
- **R03 explicitly cleared the sampler**: v-prediction, DDIM/DDPM algebra and the guidance path are correct. The rejection is about provenance, latent sizing and conditioning design, not a numerical bug.

## Defects in the reviewers' own coverage

- No lane had access to `aero_score.json` raw rows, `evidence-v2/manifest.json`, the `.npy` split arrays, the `.pt` checkpoints or any figure. Their CFD and lineage statements therefore rest on the lead's reconciliation, not on primary data. R08 and R10 both said so explicitly.
- R05 and R09 checked reported table arithmetic without the raw rows. The lead's subsequent direct primary-data recomputation reproduces the table and does not support R09's pooling allegation. This does not resolve physical-validity or model-lineage objections.
- One lane (R10) offered a derived number that is its own arithmetic, not a recorded value; it labelled it as such.

## Standing

These are internal AI-assisted reviews on a verified provider route. They are not venue peer review and no acceptance is implied. All ten are retained verbatim; none was edited to soften a finding.