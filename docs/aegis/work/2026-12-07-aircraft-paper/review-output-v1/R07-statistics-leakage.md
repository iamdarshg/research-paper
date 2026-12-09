[0m
> dsh ┬╖ deepseek-v4.1-flash-1017
I'll start by inventorying the review packet directory.
[0m$ [0mGet-ChildItem -Recurse -File | Select-Object FullName, Length | Sort-Object FullName | Format-Table -AutoSize
FullName                                                                                                               
--------                                                                                                               
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\baseli...
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\cfd-in...
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\confir...
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\eviden...
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\eviden...
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\eviden...
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\eviden...
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\eviden...
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\eviden...
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\eviden...
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\eviden...
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\eviden...
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\eviden...
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\eviden...
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\eviden...
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\eviden...
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\eviden...
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\eviden...
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\eviden...
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\LANES.md 
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\lineag...
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\manife...
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\scient...
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0mGet-ChildItem -Recurse -File | ForEach-Object { "{0,9}  {1}" -f $_.Length, $_.FullName.Substring((Get-Location).Path.Length+1) } | Sort-Object
492  evidence-v2__research_programme__data__split_audit.json
     1006  evidence-v2__research_programme__data__ldm_pca.json
     1056  evidence-v2__research_programme__data__regime_confusion.json
     1601  manifest-label-census.json
     2372  evidence-v2__research_programme__data__headline.json
     2728  baseline-reconciliation.json
     3961  cfd-independent-unit-audit.json
     3985  LANES.md
     4270  evidence-v2__research_programme__data__structure_loss.json
     4296  evidence-v2__research_programme__STATUS.md
     4327  evidence-v2__research_programme__data__cond_eval.json
     5835  evidence-v2__research_programme__data__cond_train.json
     5945  lineage-metadata-audit.json
    11682  scientific-reconciliation.md
    12098  confirmation-protocol-v1.md
    13312  evidence-v2__research_programme__gd__structure_loss.py
    21673  evidence-v2__research_programme__data__ldm_vae.json
    22132  evidence-v2__research_programme__gd__ldm_train.py
    22617  evidence-v2__research_programme__gd__ldm.py
    25069  evidence-v2__research_programme__gd__stage_a.py
    34294  evidence-v2__research_programme__data__regime_targets.json
    38191  evidence-v2__research_programme__gd__regime.py
    46261  evidence-v2__research_programme__data__ldm_diff_s0.json
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead evidence-v2__research_programme__data__split_audit.json 
[0mΓåÆ [0mRead evidence-v2__research_programme__data__headline.json 
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead baseline-reconciliation.json 
[0mΓåÆ [0mRead evidence-v2__research_programme__data__cond_eval.json 
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead evidence-v2__research_programme__data__cond_train.json 
[0mΓåÆ [0mRead evidence-v2__research_programme__STATUS.md 
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead confirmation-protocol-v1.md 
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead evidence-v2__research_programme__gd__stage_a.py 
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead evidence-v2__research_programme__data__regime_targets.json [90m[limit=80][0m
[0mΓåÆ [0mRead manifest-label-census.json 
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead cfd-independent-unit-audit.json 
[0m$ [0m$p="evidence-v2__research_programme__data__regime_targets.json"; Select-String -Path $p -Pattern '"(regime|target|targets|support|n_support|source|note|verdict|invariant|consistency|status)"' | Select-Object -First 60 | ForEach-Object { "$($_.LineNumber): $($_.Line.Trim())" }
1133: "note": "standardisation uses train-only mean/sd, so train features have mean 0 and sd 1 by construction while the val block does not. Train R^2 exceeds val R^2 on every field and a label-permutation control drives val R^2 negative, so the held-out numbers are not inflated by leakage."
1135: "targets": "the same 5 normalised regime_vector_fields, fit on the train split only",
1186: "verdict": "confirmed: every sampled design reproduces its cache32 row element-for-element"
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead evidence-v2__research_programme__data__regime_targets.json [90m[offset=1090, limit=120][0m
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead scientific-reconciliation.md 
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0m$p="evidence-v2__research_programme__data__ldm_vae.json"; Select-String -Path $p -Pattern 'iou|IoU|base|"ch"|latent|n_params|epoch|tag|res' | Select-Object -First 45 | ForEach-Object { "$($_.LineNumber): $($_.Line.Trim())" }
2: "stage": "vae",
3: "best_val_iou": 0.9579294545506194,
4: "n_params": 7029473,
5: "epochs": 120,
12: "epoch": 1,
15: "val_iou": 0.20716017639259096,
20: "epoch": 2,
23: "val_iou": 0.3843721660224436,
28: "epoch": 3,
31: "val_iou": 0.5068996464484706,
36: "epoch": 4,
39: "val_iou": 0.5813894873909029,
44: "epoch": 5,
47: "val_iou": 0.5130980493613554,
52: "epoch": 6,
55: "val_iou": 0.6351172119293158,
60: "epoch": 7,
63: "val_iou": 0.5956612762697149,
68: "epoch": 8,
71: "val_iou": 0.7090696602286798,
76: "epoch": 9,
79: "val_iou": 0.7059856678979197,
84: "epoch": 10,
87: "val_iou": 0.758501132901876,
92: "epoch": 11,
95: "val_iou": 0.7428705507637101,
100: "epoch": 12,
103: "val_iou": 0.7694317115315099,
108: "epoch": 13,
111: "val_iou": 0.768328360161108,
116: "epoch": 14,
119: "val_iou": 0.8059284371841882,
124: "epoch": 15,
127: "val_iou": 0.8514976056577149,
132: "epoch": 16,
135: "val_iou": 0.8402347631688076,
140: "epoch": 17,
143: "val_iou": 0.8461995399650991,
148: "epoch": 18,
151: "val_iou": 0.8673532287394279,
156: "epoch": 19,
159: "val_iou": 0.8998347338750657,
164: "epoch": 20,
167: "val_iou": 0.8894097585155916,
172: "epoch": 21,
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0m$j = Get-Content "evidence-v2__research_programme__data__ldm_vae.json" -Raw | ConvertFrom-Json
$j.PSObject.Properties.Name
"---"
$h = $j.history
"n_hist: " + $h.Count
$h | Select-Object -Last 8 | ForEach-Object { "ep=$($_.epoch) val_iou=$($_.val_iou)" }
"---"
$v = $h | ForEach-Object { [double]$_.val_iou }
"max: " + ($v | Measure-Object -Maximum).Maximum
"argmax_ep: " + $h[($v.IndexOf(($v | Measure-Object -Maximum).Maximum))].epoch
"last20_mean: " + (($v[-20..-1]) | Measure-Object -Average).Average
"last20_sd: " + [math]::Round((($v[-20..-1]) | Measure-Object -StandardDeviation).StandardDeviation,5)
stage
best_val_iou
n_params
epochs
bs
lr
beta
pos_weight
history
---
n_hist: 120
ep=113 val_iou=0.9555157938333341
ep=114 val_iou=0.955474903844619
ep=115 val_iou=0.9554970960108622
ep=116 val_iou=0.9554593437686777
ep=117 val_iou=0.9554504695474586
ep=118 val_iou=0.9554588659008917
ep=119 val_iou=0.955448304026546
ep=120 val_iou=0.9554365187969263
---
max: 0.957929454550619
argmax_ep: 85
last20_mean: 0.955712011009884
Measure-Object : A parameter cannot be found that matches parameter name 'StandardDeviation'.
At line:12 char:63
+ ... th]::Round((($v[-20..-1]) | Measure-Object -StandardDeviation).Standa ...
+                                                ~~~~~~~~~~~~~~~~~~
    + CategoryInfo          : InvalidArgument: (:) [Measure-Object], ParameterBindingException
    + FullyQualifiedErrorId : NamedParameterNotFound,Microsoft.PowerShell.Commands.MeasureObjectCommand
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0m$files = Get-ChildItem -Filter *.json
foreach ($f in $files) { $t = Get-Content $f.FullName -Raw; $m = ([regex]::Matches($t,'(?i)"[^"]*(seed|per_arm|by_arm|paired|holm|bonferroni|p_value|pvalue|df|icc|var)[^"]*"')) | ForEach-Object { $_.Value } | Sort-Object -Unique; if ($m) { "== $($f.Name)"; $m -join '  ' } }
== cfd-independent-unit-audit.json
"Three identical solver seeds are repeated measurements, not three independent geometries or training seeds."
== evidence-v2__research_programme__data__cond_train.json
"seed"  "whiten_seed"
== evidence-v2__research_programme__data__headline.json
"n_per_arm"  "seeds"
== evidence-v2__research_programme__data__ldm_pca.json
"frac_var_kept"
== evidence-v2__research_programme__data__regime_targets.json
"held-out R^2 is the ceiling on what any conditioning result can mean. Fields marked weak explain under 10% of held-out variance and must not be presented as if the predictor determined them. No field reaches 0.5; 'strong' is unused."
== lineage-metadata-audit.json
"457c9c62aa7b20abe6ddfbab58d68300018bebb69b78d16f334a011d3460d1ad"  "ffe3c33b9502647481938dafa0ddfcd53bc7653c39e60d05947d05ae16fea4cc"
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead evidence-v2__research_programme__data__regime_confusion.json 
> dsh ┬╖ deepseek-v4.1-flash-1017
## Verdict

**Reject the claim as stated.** Three independent failures, any one sufficient.

**1. The scored population is not the paper's model.** `cond_train.json` records the conditioning arms at `latent: 16`, `vae.k: 16`, `base: 12` with `vae_check.recon_iou_mean_val: 0.5250` (band 0.5205ΓÇô0.6362). That is the global-16-number latent `STATUS.md:9-13` declares structurally incapable of placing rotor discs, and `STATUS.md:89` states the regime-specificity test "has not been run." The paper's VAE headline is `best_val_iou: 0.9579` on the 7,029,473-parameter `base:160` model. Every S, AUC and CFD number therefore describes geometry from a decoder the packet itself rejects ΓÇö at 0.525 IoU.

**2. Two records of one experiment disagree beyond sampling error.** At identical `n=768`, conditional means differ by 0.075 (hover), 0.093 (dash), **0.356 (cruise)** between `cond_eval.json` (0.6777) and `headline.json` (0.3221). With per-arm sd Γëê0.11 that is ~63╧â. Verdicts flip: `cond_eval` reports cruise conditioning at AUC 0.893; `headline` says rescaling wins with a CI excluding zero. Neither file carries a sample-archive digest or index, so no separation is attributable to a fixed instrument.

**3. The "family-disjoint" hold-out is not family-disjoint.** `regime_targets.json:28,1136` calls the 1482/831 split "family-disjoint over 743 families"; `split_audit.json:11` reports `family_disjoint: false`, 51 straddling families holding **1169 of 2313 rows (50.5%)**. That split produced the surrogate's 0.12ΓÇô0.31 R┬▓, which is the ceiling on everything S can mean.

**Uncertainty accounting does not rescue the positive results.** CIs treat 1536 draws as iid; they are 3 checkpoints ├ù 256. Back-solving `headline`'s dash CI (half-width 0.0110 at n=768) gives per-arm sd Γëê0.11; a seed-level paired CI has half-width 2.48┬╖s_d, so dash survives only if between-seed sd of the pair difference < **0.0120**, cruise < **0.0226**, hover < **0.0032** (already failed). No per-seed mean exists anywhere in the packet ΓÇö I grepped all JSON ΓÇö so this is unverifiable, and `confirmation-protocol-v1.md:46` already requires six seeds and forbids exactly this substitution. The one record that can be checked per-seed (`cfd-independent-unit-audit.json`) rests on **4 geometries**, 12 deterministic repeats, medians, no interval.

**A competing explanation fits the data better.** S = exp(ΓêÆ┬╜┬╖MSE) is monotone in MSE, so any variance-reducing shrinkage raises mean S mechanically. Dash's ╬öS = 0.0298 at S = 0.63 implies ╬öMSE Γëê 0.095 ΓÇö about 12% of the surrogate's own residual mspe (0.69ΓÇô0.88 per field), and generated geometry is farther off-distribution than the rows that produced those residuals. The largest "rescaling wins" margin is in the most extreme-target regime (+2.4╧â), the opposite of what shrinkage toward the population mean should do if it were steering. Both arms are being ranked inside the instrument's noise.

**Examined:** all eight named files, plus `STATUS.md`, `scientific-reconciliation.md`, `cfd-independent-unit-audit.json`, `regime_confusion.json`, `manifest-label-census.json`, `ldm_vae.json` history, `ldm_pca.json`. **Not examined:** `ldm.py`, `ldm_train.py`, `regime.py`, `structure_loss.py` bodies; `ldm_diff_s0.json`; no metric rerun; no checkpoint or sample-archive access (`latents.npz` metadata-only, `corpus96_packed.npy` missing).

## Findings

**[CRITICAL]** Conditioning/CFD arms run on the superseded 16-latent model, not the spatial model. / `cond_train.json` `vae_check.recon_iou_mean_val: 0.5250`, `latent: 16`, `vae.base: 12` vs `baseline-reconciliation.json` `vae_record.best_val_iou: 0.9579`; `STATUS.md:9-13,89` / The claim concerns airframes; these are 0.525-IoU reconstructions from the architecture the packet rejects / Rebuild cond_eval, headline and CFD on the pinned 96├ù6├ù6├ù6 checkpoint, or delete the steering claim.

**[CRITICAL]** Same arms, same n, irreconcilable scores and opposite verdicts. / `cond_eval.json` `T2_level.*.cond_mean` 0.6893/0.7486/0.6777 vs `headline.json` `cond_native_mean` 0.6142/0.6554/0.3221; control means differ 0.007ΓÇô0.017 at nominal ╬▒=1.0 / A 0.356 gap at n=768 is 63╧â; no fixed instrument exists / Publish one scored archive (digest, sample index, scoring script) and make both files read it.

**[CRITICAL]** "Family-disjoint" hold-out contradicted by the packet's own audit. / `regime_targets.json:28,1136` vs `split_audit.json:9-11` (51 families, 1169 rows straddling) / The 0.12ΓÇô0.31 R┬▓ capping S is an in-cluster estimate; true off-distribution error is larger / Relabel as shape-cluster-disjoint, or re-fit surrogate and targets on `split_train_48` (1748 rows) and audit that split.

**[CRITICAL]** Pseudo-replication in every CI: n=768 is 3 checkpoints ├ù 256 draws. / `cond_eval.json` `n_scored` 256/seed; `headline.json` `n: 768`; no per-seed key in any JSON / Effective df = 2; dash survives only if between-seed sd < 0.0120, cruise < 0.0226 / Report per-seed means and a paired seed-level interval; run the protocol's six seeds before any significance wording.

**[MAJOR]** No multiple-comparison control across ΓëÑ30 tests. / 3 (T2) + 6 (T3) + 3 headline + 21 alpha means + 20 R┬▓ + 6 CFD; zero p-values, zero Holm in the packet; `confirmation-protocol-v1.md:46` mandates Holm / Inflated familywise error; T3's boolean `correct` has no interval at all / Apply Holm across the three regime endpoints.

**[MAJOR]** The winner's own weak cell is below the packet's predeclared criterion. / `cond_eval.json:95` hover-vs-cruise AUC **0.5889**, `"correct": true`, vs `regime_confusion.json:38` "every off-diagonal AUC > 0.65" / One standard cannot be 0.65 in one file and pass at 0.589 in another / Report that cell as non-separable.

**[MAJOR]** ╬▒ chosen in-sample, at the grid boundary, on the same draws it is compared on. / `headline.json` `best_alpha_from_controls: 0.4` (= minimum of `alphas`) for 2/3 regimes; ╬▒=1.0 undocumented as identity and non-reproducing / Winner's curse inflates the winning arm; the true optimum lies outside the grid / Freeze ╬▒ on development data only and extend the grid below 0.4.

**[MAJOR]** Rescaled control's diversity and novelty are never reported, though it is the declared winner. / `cond_eval.json` `diversity` control 0.165ΓÇô0.185 vs cond 0.31ΓÇô0.35; no `diversity` block in `headline.json`; `confirmation-protocol-v1.md:48` requires "without a material diversity collapse" / A variance-reducing shrinkage can win on S while collapsing toward the degenerate mean emitter `stage_a.py:11` names / Report diversity, exact-duplicate fraction and train-NN IoU for the rescaled arm.

**[MAJOR]** Instrument is fit on rows the spatial arms hold out. / `baseline-reconciliation.json` `spatial_val_in_old_train: 180`; targets, `field_stats` and surrogate come from the legacy 1325-row train / 180 of the 347 spatial-val rows inform the normalisation, targets and scoring function / Refit instrument on `split_train_48` only and re-derive targets.

**[MINOR]** Between-arm training asymmetry and seed confounding unaddressed. / `cond_train.json` identical `n_params: 907728`, `iters: 20000`, yet control wall 377ΓÇô484 s vs cond 116ΓÇô210 s; batch size absent so passes are unknown; `stage_a.py:496` sets sample noise seed `seed*97+13`, a function of the training seed / "Identical updates" is unverified and model-seed variance is confounded with noise-seed variance / Report batch size, epochs, per-arm code path, and decouple sampling from training seeds.

Verified: all cited keys read directly from the named files; no number invented; no file modified and no run executed. Claim rejected on evidence present in the packet.
