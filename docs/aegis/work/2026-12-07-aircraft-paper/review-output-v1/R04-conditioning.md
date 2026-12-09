[0m
> dsh ┬╖ deepseek-v4.1-flash-1017
I'll start by examining the packet contents and the specified files.
[0mΓ£▒ [0mGlob "**/*" [90m23 matches[0m
[0m$ [0mls -la
Get-ChildItem : A parameter cannot be found that matches parameter name 'la'.
At line:1 char:4
+ ls -la
+    ~~~
    + CategoryInfo          : InvalidArgument: (:) [Get-ChildItem], ParameterBindingException
    + FullyQualifiedErrorId : NamedParameterNotFound,Microsoft.PowerShell.Commands.GetChildItemCommand
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead evidence-v2__research_programme__gd__regime.py 
[0mΓåÆ [0mRead evidence-v2__research_programme__gd__ldm_train.py 
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead evidence-v2__research_programme__data__cond_train.json 
[0mΓåÆ [0mRead evidence-v2__research_programme__data__cond_eval.json 
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead evidence-v2__research_programme__data__headline.json 
[0mΓåÆ [0mRead confirmation-protocol-v1.md 
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead evidence-v2__research_programme__data__ldm_diff_s0.json 
[0mΓ£▒ [0mGrep "def (load_split|load_volumes|sample|loss)|RES|LAT|p_drop|cond_dim|class Spatial" [90min evidence-v2__research_programme__gd__ldm.py ┬╖ 19 matches[0m
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead evidence-v2__research_programme__gd__ldm.py [90m[offset=290, limit=120][0m
[0mΓåÆ [0mRead evidence-v2__research_programme__gd__ldm.py [90m[offset=500, limit=60][0m
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0m$p='evidence-v2__research_programme__data__regime_targets.json'; $j=Get-Content $p -Raw | ConvertFrom-Json; $j.PSObject.Properties.Name; "---"; $j.n_manifest; $j.n_voxels; $j.n_without_manifest; $j.n_train_with_manifest; $j.n_val_with_manifest; "--- regimes"; foreach($r in $j.regimes.PSObject.Properties){ $n=$r.Name; "$n n_train=$($r.Value.n_train_support) n_val=$($r.Value.n_val_support) medTr=$($r.Value.median_real_score_train) medVal=$($r.Value.median_real_score_val) tgt=$($r.Value.target_normalised -join ',')" }; "--- fields"; foreach($f in $j.predictor.fields.PSObject.Properties){ "$($f.Name) r2=$($f.Value.r2_heldout) usable=$($f.Value.usable)" }; "--- leakage"; $j.predictor.leakage_checks | ConvertTo-Json -Depth 3
n_manifest
n_voxels
n_without_manifest
excluded_ids_sample
excluded_ids_policy
split_source
n_train_all
n_train_with_manifest
n_val_all
n_val_with_manifest
split_counts
field_stats
regime_vector_fields
regime_vector_definition
score_formula
score_formula_python
score_range_note
min_train_support_requirement
regimes
predictor
ordering
provenance
---
2000
2313
313
1325
675
--- regimes
endurance_hover n_train=114 n_val=45 medTr=0.33630573655508755 medVal=0.34495721406112245 tgt=1.7928912172159848,-0.6946376178500415,0.6540758540386589,-0.03857579805441182,1.2280171547225105
dash n_train=109 n_val=92 medTr=0.6275060913229537 medVal=0.7272783771957829 tgt=-0.696782930422873,1.3665115125007803,-0.30585366256861696,0.13336512691673638,-0.6191403923372237
long_range_cruise n_train=133 n_val=46 medTr=0.1399954984535807 medVal=0.16647409416070322 tgt=2.209090962416219,0.5629996986150566,1.146255029049403,0.6521269331689173,2.4448931868901744
--- fields
Hover_Time r2=0.2804525944143411 usable=True
Max_Speed r2=0.12111648202182013 usable=True
Mass r2=0.302682329281566 usable=True
Power_MFD r2=0.11897108314841076 usable=True
Distance_MxSpd r2=0.3134801737717917 usable=True
--- leakage
{
    "n_constant_features":  2,
    "n_nonconstant_features":  85,
    "train_feature_mean_abs_max":  2.503565489092271E-14,
    "train_feature_sd_min_nonconstant":  0.9999999999999956,
    "train_feature_sd_max_nonconstant":  1.0000000000000218,
    "val_feature_mean_abs_max":  1.226811702076992,
    "val_feature_sd_max":  1.216991489449011,
    "note":  "standardisation uses train-only mean/sd, so train features have mean 0 and sd 1 by construction while the val block does not. Train R^2 exceeds val R^2 on every field and a label-permutation control drives val R^2 negative, so the held-out numbers are not inflated by leakage."
}
> dsh ┬╖ deepseek-v4.1-flash-1017
## What I examined

All eight named files, plus `gd/ldm.py` (sampler/CFG/`load_split`/`load_volumes`) and `ldm_diff_s0.json`, because the conditioning path is defined across them. Read-only; no training, no CFD. I did not read the other reviewers' material, `scientific-reconciliation.md`, `LANES.md`, or the census/split-audit files.

## The conditioning path, and why it cannot support the claim

**Labels and score are the same function.** `ldm_train.py:109` builds the condition vector as `predict_performance(_pool32(X))` ΓÇö each row's *own predicted* 5-vector. `regime.py:586-598` scores generated geometry with `predict_performance` again. So training minimises "make geometry whose `g(x)` equals `c`", and evaluation measures `S = exp(-┬╜┬╖mean((g(x╠é) ΓêÆ t)┬▓))` with the same `g`. An ideal model reaches `S = 1` with no constraint that `x╠é` be flyable. The reported separation (T2 deltas 0.116ΓÇô0.342, `cond_eval.json`) is therefore the arithmetic consequence of asking a surrogate-inverter for a value and then reading that value back. This alone rejects claim 3; claim 4 ("physical usefulness") is not addressed by any artifact in the packet.

**The requested target is outside the label distribution.** Targets (`regime_targets.json ΓåÆ regimes[*].target_normalised`) are means of *measured* z-vectors (`regime.py:699`), and those exact five numbers are used as the sample-time condition (`ldm_train.py:85`, identical to `cond_train.json ΓåÆ regimes`). Labels, however, are ridge outputs whose spread is shrunk: with held-out R┬▓ 0.119ΓÇô0.313, a least-squares fit implies `sd(pred)/sd(measured) Γëê ΓêÜR┬▓ Γëê 0.35ΓÇô0.56`. `long_range_cruise`'s target sits at +2.44 measured-sd on `Distance_MxSpd` ΓÇö roughly 4ΓÇô6 predicted-sd. The model is asked to extrapolate its `c ΓåÆ x` map. **The predicted-space centroid and spread of each support set are absent from the packet**, so reachability cannot be checked at all.

**Generated shapes beat the entire real population.** `cond_eval.json` cond means are 0.689 / 0.749 / 0.678; `regime_targets.json` real medians are 0.336 / 0.628 / 0.140 (`median_real_score_train`). For `long_range_cruise` the generated mean is ~4.8├ù the median real design. A surrogate explaining Γëñ31% of variance cannot license "better than every real airframe"; extrapolation on off-distribution geometry is the parsimonious reading. Max real S is absent, so the tail claim can't be settled ΓÇö but the burden is not met.

**The two paths don't even pool alike.** `_pool32` (line 118) is `adaptive_max_pool3d` 48ΓåÆ32; the predictor was fitted on `cache32.npy`, a 3├ù3├ù3 block-max of 96┬│ (`regime.py:287`). Adaptive 48ΓåÆ32 uses overlapping width-2 windows, i.e. max over ~4 source cells, not 3. `regime.py:260-316` provides an element-wise verification for the 96┬│ path; `ldm_train.py` has no equivalent check. Labels and scores are shifted together, so the loop is self-consistent but not comparable to the real-airframe medians (computed on `cache32`).

**Label hygiene.** `build_conditioning` runs over all 2,313 rows with no manifest filter, and `cond_rows = Zall[idx_train]` uses 1,966 train rows, ~218 of which have no manifest row (`cond_train.json:134-135`). `confirmation-protocol-v1.md` ┬ºG0 line 26 requires those to be excluded or declared as a separate imputed-label arm. The LDM arm silently mixes them.

**The packet already refutes the claim, twice.** `headline.json` verdict: conditioning wins 0/3 regimes against a scalar latent rescale, losing by 0.008ΓÇô0.056. And `cond_eval` vs `headline` disagree by 0.356 for the same arm/regime/n=768 (`long_range_cruise`: 0.678 vs 0.322), with no key reconciling the difference. T3 also rests on a cell below the protocol's own 0.05 margin (endurance self-vs-LRC: ╬ö0.0395, AUC 0.589).

## Minimum fair controls

1. **Cross-fitted scorer**: label with `g_A`, score with `g_B` (disjoint folds). Absent ΓÇö this is the one control that breaks the circularity.
2. **Permuted-label arm**: identical capacity/updates, condition = shuffled 5-vectors (or a random 5-D vector with matched marginal). Absent; `cond_eval`'s control is zero-condition, not permuted-label.
3. **Predicted-space target**: condition on each regime's predicted centroid; report both. Absent.
4. **Distribution matching**: `latent_norm` 3.07 vs 4.30 and diversity 0.31ΓÇô0.35 vs 0.17ΓÇô0.19 ΓÇö the arms are not matched, so the delta is confounded. Report S conditional on occupancy.
5. **Independent score**: one measured or CFD quantity not used to build labels, even on 4 geometries.

## Findings

- **[CRITICAL]** Training labels and evaluation score are the same surrogate, so separation is circular. / evidence: `ldm_train.py:109`; `regime.py:586-598`; `cond_eval.json ΓåÆ T2_level` / `S` measures how well the generator inverts a ridge, not whether geometry improves; `S=1` is achievable by any shape `g` maps to `t`. / minimum remedy: cross-fitted scorer (label `g_A`, score `g_B`) plus one independent physics score; retract claim 3 otherwise.
- **[CRITICAL]** Sample-time targets are measured-space centroids while labels are shrunk predictions; targets sit outside the label support. / evidence: `regime_targets.json ΓåÆ regimes[*].target_normalised` (via `regime.py:699`) used as `c` at `ldm_train.py:85,414`; R┬▓ 0.119ΓÇô0.313 / requested `c` is a 4ΓÇô6╧â extrapolation; nothing reports predicted-space centroids, so the requested point may be unreachable and "steering" becomes uncontrolled extrapolation. / minimum remedy: report predicted centroid + quantiles per support set, condition on the predicted centroid, and declare which is used.
- **[CRITICAL]** Generated mean S exceeds the real population's median S in all three regimes. / evidence: `cond_eval.json ΓåÆ T2_level` (0.689/0.749/0.678) vs `regime_targets.json ΓåÆ median_real_score_train` (0.336/0.628/0.140) / a Γëñ31%-R┬▓ surrogate cannot show generated shapes beating every typical real design; this is the signature of extrapolation. Max real S is absent from the packet. / minimum remedy: publish S for all 2,000 real designs and per-sample distance-to-train; treat S above real p99 as extrapolation, not improvement.
- **[CRITICAL]** Conditioning and scoring pool 48┬│ΓåÆ32┬│ with a different operator than the one the predictor was fitted on. / evidence: `ldm_train.py:115-119` (`adaptive_max_pool3d`) vs `regime.py:287` (3├ù3├ù3 block max of 96┬│); no verification check, unlike `regime.py:260-316` / occupancy, extents and solidity all shift, so labels/scores are off-distribution and generated-vs-real comparisons are invalid in both directions. / minimum remedy: reuse the verified 96┬│ recipe or add the element-wise agreement assertion against `cache32.npy`.
- **[MAJOR]** The LDM arm trains on imputed labels for ~218 manifest-less rows without declaring the arm. / evidence: `ldm_train.py:104-112` (all 2,313 rows, no filter) vs `cond_train.json:134-135`; protocol ┬ºG0 line 26 / silently mixes measured and imputed labels; the LDM and cond arms are not the same experiment and cannot be pooled. / minimum remedy: restrict `cond_rows` to manifest-present rows, or add an explicit mixed arm with counts.
- **[MAJOR]** Two packet files report incompatible S for the same arm/regime/n. / evidence: `cond_eval.json ΓåÆ T2_level.long_range_cruise.cond_mean` 0.6777 vs `headline.json ΓåÆ cond_native_mean` 0.3221, both n=768 / the score is not stable under an undeclared change, and the file carrying the negative verdict cannot be reproduced from the packet. / minimum remedy: name the differing step (threshold, occupancy filter, sample set) and regenerate both from one frozen array.
- **[MAJOR]** The only conditioned-vs-control artifact comes from code absent from the packet, and `headline.json` has no armΓåÆcheckpoint map. / evidence: `cond_train.json:186` (`provenance: gd/cond_model.py --train`), file not in packet; no `ldm_samples.npz` or LDM evaluation JSON exists / the LDM steering claim has zero evaluation artifact, and the headline verdict cannot be assigned to either model. / minimum remedy: include the trainer and an armΓåÆckptΓåÆsamples map, or delete the claim.
- **[MAJOR]** T3 "specificity" includes cells below the declared 0.05 margin and near chance. / evidence: `cond_eval.json ΓåÆ T3_specificity.endurance_hover.vs_requested_long_range_cruise` ╬ö0.0395, AUC 0.589; `long_range_cruise.vs_requested_endurance_hover` ╬ö0.096, AUC 0.647; verdict still `T3_conditioning_is_regime_specific: true` / 2 of 6 cells fail the protocol's own threshold, so the arm is largely regime-agnostic. / minimum remedy: report per-cell margins against the 0.05 rule and mark those cells failed.
- **[MAJOR]** Compared arms are not distribution-matched. / evidence: `cond_eval.json ΓåÆ latent_norm` 3.07/3.09/3.01 vs 4.30/4.29/4.35 and `diversity` 0.31ΓÇô0.35 vs 0.17ΓÇô0.19 / the score delta is confounded with an output-distribution shift; nothing conditions S on occupancy or norm. / minimum remedy: report S and diversity conditional on matched occupancy/latent norm.
- **[MINOR]** The headline control is oracle-selected on the evaluation samples. / evidence: `headline.json ΓåÆ best_alpha_from_controls` = 0.4 (grid minimum) for 2 of 3 regimes, chosen by maximising the control mean over the same 768 samples; protocol ┬ºG2 line 44 requires dev-only selection / biases *against* the claim, so it does not rescue it, but it is not the registered test. / minimum remedy: fix alpha on a development split and re-report.
- **[MINOR]** S is an unweighted mean over 5 fields, only 1ΓÇô2 of which define regime membership. / evidence: `regime.py:141-151` vs `REGIME_SPECS` `regime.py:159-188` / specificity can be carried by a field the regime does not define; per-field contributions to S are not reported. / minimum remedy: decompose ╬öS per field for diagonal and off-diagonal cells.
- **[MINOR]** Sample-level verification is impossible from the packet. / evidence: n=256/arm/regime claimed (`cond_eval.json ΓåÆ n_scored`), but no sample array; only 3 training seeds (`cond_train.json`), below the 6 paired seeds protocol ┬ºG2 line 46 requires / thresholds, occupancy and duplicate rates cannot be audited, and no seed-level significance claim is available. / minimum remedy: ship the sample arrays and their hashes; state seed-level estimates without a significance claim.

Verified by reading the seven named files plus `ldm.py`/`ldm_diff_s0.json`: the conditioning vector is built from the same surrogate that scores it, targets are out-of-support measured centroids, and the packet's own `headline.json` shows 0/3 regimes surviving a scalar-rescale control. Claim rejected on the conditioning lane; numbers I could not obtain (predicted-space support spread, max real S, sample arrays) are flagged as absent rather than inferred.
