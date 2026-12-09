[0m
> dsh ┬╖ deepseek-v4.1-flash-1017
I'll start by examining the current directory to see what's in the packet.
[0m$ [0mGet-ChildItem -Recurse -File | Select-Object FullName, Length | Format-Table -AutoSize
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
[0m$ [0mGet-ChildItem -Recurse -File | ForEach-Object { "$($_.FullName.Replace($PWD.Path + '\', ''))`t$($_.Length)" }
baseline-reconciliation.json	2728
cfd-independent-unit-audit.json	3961
confirmation-protocol-v1.md	12098
evidence-v2__research_programme__data__cond_eval.json	4327
evidence-v2__research_programme__data__cond_train.json	5835
evidence-v2__research_programme__data__headline.json	2372
evidence-v2__research_programme__data__ldm_diff_s0.json	46261
evidence-v2__research_programme__data__ldm_pca.json	1006
evidence-v2__research_programme__data__ldm_vae.json	21673
evidence-v2__research_programme__data__regime_confusion.json	1056
evidence-v2__research_programme__data__regime_targets.json	34294
evidence-v2__research_programme__data__split_audit.json	492
evidence-v2__research_programme__data__structure_loss.json	4270
evidence-v2__research_programme__gd__ldm.py	22617
evidence-v2__research_programme__gd__ldm_train.py	22132
evidence-v2__research_programme__gd__regime.py	38191
evidence-v2__research_programme__gd__stage_a.py	25069
evidence-v2__research_programme__gd__structure_loss.py	13312
evidence-v2__research_programme__STATUS.md	4296
LANES.md	3985
lineage-metadata-audit.json	5945
manifest-label-census.json	1601
scientific-reconciliation.md	11682
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead evidence-v2__research_programme__gd__ldm.py 
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead evidence-v2__research_programme__gd__ldm_train.py 
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead evidence-v2__research_programme__data__ldm_pca.json 
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0m$f='evidence-v2__research_programme__data__ldm_vae.json'; (Get-Content $f -Raw | ConvertFrom-Json) | Select-Object stage,best_val_iou,n_params,epochs,bs,lr,beta,pos_weight | Format-List; "---- channels/latent shape ----"; Select-String -Path $f -Pattern 'ch|base|hi|lat|4096|6912|params' -SimpleMatch | Select-Object -First 5
stage        : vae
best_val_iou : 0.9579294545506194
n_params     : 7029473
epochs       : 120
bs           : 24
lr           : 0.0006
beta         : 1E-05
pos_weight   : 20.0



---- channels/latent shape ----
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0m$j=Get-Content 'evidence-v2__research_programme__data__ldm_vae.json' -Raw | ConvertFrom-Json; "keys: " + ($j.PSObject.Properties.Name -join ','); "n_hist: " + $j.history.Count; $j.history | Select-Object -First 3 | Format-Table -AutoSize; $j.history | Select-Object -Last 5 | Format-Table -AutoSize; "argmax_iou epoch: " + (($j.history | Sort-Object val_iou -Descending)[0].epoch); "argmin_bce epoch: " + (($j.history | Sort-Object bce)[0].epoch)
keys: stage,best_val_iou,n_params,epochs,bs,lr,beta,pos_weight,history
n_hist: 120

epoch                bce                 kld             val_iou              val_occ  sec
-----                ---                 ---             -------              -------  ---
    1 1.6119977264869503 0.11677040064298524 0.20716017639259096  0.07674935559431711 54.9
    2 1.0320444157937678 0.10771570854434152  0.3843721660224436 0.041447127362092336 48.9
    3 0.6102165521644964 0.10424586885222574  0.5068996464484706  0.02987318846086661 49.1



epoch                   bce                kld            val_iou              val_occ  sec
-----                   ---                ---            -------              -------  ---
  116 0.0007406400091429354 1.9402830077380668 0.9554593437686777 0.017578150269885857 48.4
  117 0.0007365939658839347 1.9392672777175903 0.9554504695474586 0.017578727876146633 48.2
  118 0.0007346687936394407 1.9387845527835008 0.9554588659008917  0.01757915485650301 48.3
  119 0.0007334221981426064 1.9388796323683204  0.955448304026546 0.017577974125742912 48.3
  120 0.0007335958674425123   1.93900611051699 0.9554365187969263 0.017577698019643626 48.4


argmax_iou epoch: 85
argmin_bce epoch: 119
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0m$j=Get-Content 'evidence-v2__research_programme__data__ldm_vae.json' -Raw | ConvertFrom-Json; $j.history[84] | Format-List; "min_iou_after_ep40: " + (($j.history | Where-Object epoch -ge 40 | Measure-Object val_iou -Minimum).Minimum); "max_iou: " + (($j.history | Measure-Object val_iou -Maximum).Maximum)
epoch   : 85
bce     : 0.003281831830774048
kld     : 2.329415622280865
val_iou : 0.9579294545506194
val_occ : 0.01765830870717764
sec     : 53.0



min_iou_after_ep40: 0.92318986867278
max_iou: 0.957929454550619
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0m$j=Get-Content 'evidence-v2__research_programme__data__ldm_diff_s0.json' -Raw | ConvertFrom-Json; "keys: " + ($j.PSObject.Properties.Name -join ','); $j.PSObject.Properties | ForEach-Object { if($_.Value -isnot [array]){ "$($_.Name) = $($_.Value)" } else { "$($_.Name) : array[$($_.Value.Count)]" } }
keys: stage,n_params,t_steps,epochs,bs,lr,p_drop,ema,history,n_train_latents
stage = diff
n_params = 8681669
t_steps = 500
epochs = 600
bs = 32
lr = 0.0002
p_drop = 0.15
ema = 0.999
history : array[600]
n_train_latents = 1966
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0m$j=Get-Content 'evidence-v2__research_programme__data__ldm_diff_s0.json' -Raw | ConvertFrom-Json; $h=$j.history; "n=" + $h.Count; $h[0..2] | Format-Table -AutoSize; $h[297..299] | Format-Table -AutoSize; $h[597..599] | Format-Table -AutoSize; "min loss ep: " + (($h|Sort-Object loss)[0].epoch); "first loss: " + $h[0].loss; "last loss: " + $h[-1].loss; "mean sec: " + [math]::Round((($h|Measure-Object sec -Average).Average),1)
n=600

epoch               loss sec
-----               ---- ---
    1 1.0586980158282864 8.9
    2 1.0195537863239166 7.0
    3 1.0083441888132403 6.6



epoch                loss  sec
-----                ----  ---
  298 0.08807669369684111 10.9
  299 0.09323686908089346 14.3
  300  0.0925663681400399 12.5



epoch                loss  sec
-----                ----  ---
  598 0.06564358742006364 11.7
  599 0.06799787285947992 11.0
  600 0.06573830211475011 10.8


min loss ep: 551
first loss: 1.0586980158282864
last loss: 0.06573830211475011
mean sec: 8.6
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead evidence-v2__research_programme__data__structure_loss.json 
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0mGet-Content 'evidence-v2__research_programme__data__headline.json' -Raw; "===== SPLIT ====="; Get-Content 'evidence-v2__research_programme__data__split_audit.json' -Raw; "===== REGIME CONFUSION ====="; Get-Content 'evidence-v2__research_programme__data__regime_confusion.json' -Raw
{
 "alphas": [
  0.4,
  0.6,
  0.8,
  1.0,
  1.2,
  1.5,
  2.0
 ],
 "regimes": {
  "endurance_hover": {
   "best_alpha_from_controls": 0.4,
   "control_mean_by_alpha": {
    "0.4": 0.6221880291856968,
    "0.6": 0.6176342022256757,
    "0.8": 0.6049140163938079,
    "1.0": 0.5857835326598931,
    "1.2": 0.5626982162197612,
    "1.5": 0.5369727397945661,
    "2.0": 0.5016851339052502
   },
   "cond_native_mean": 0.6141845967886869,
   "control_rescaled_mean": 0.6221880291856968,
   "cond_beats_rescaled": {
    "delta": -0.008003432397009866,
    "ci": [
     -0.01778029043437507,
     0.001782332058831908
    ],
    "excludes_zero": false,
    "n": 768
   },
   "n_per_arm": 768
  },
  "dash": {
   "best_alpha_from_controls": 0.4,
   "control_mean_by_alpha": {
    "0.4": 0.6851980774406985,
    "0.6": 0.6630052203293196,
    "0.8": 0.6486169113102789,
    "1.0": 0.6394936382427006,
    "1.2": 0.6349505822545073,
    "1.5": 0.6285430393570187,
    "2.0": 0.6254420079215727
   },
   "cond_native_mean": 0.6553911202481544,
   "control_rescaled_mean": 0.6851980774406985,
   "cond_beats_rescaled": {
    "delta": -0.029806957192544142,
    "ci": [
     -0.04093430116226923,
     -0.01884044024806202
    ],
    "excludes_zero": true,
    "n": 768
   },
   "n_per_arm": 768
  },
  "long_range_cruise": {
   "best_alpha_from_controls": 0.6,
   "control_mean_by_alpha": {
    "0.4": 0.3773031881023279,
    "0.6": 0.3782423814473786,
    "0.8": 0.36474645612081186,
    "1.0": 0.35315656891980524,
    "1.2": 0.33418425529846824,
    "1.5": 0.3094346862687889,
    "2.0": 0.28375467072492094
   },
   "cond_native_mean": 0.3221060483161458,
   "control_rescaled_mean": 0.3782423814473786,
   "cond_beats_rescaled": {
    "delta": -0.056136333131232785,
    "ci": [
     -0.06865840094284843,
     -0.043106832809770186
    ],
    "excludes_zero": true,
    "n": 768
   },
   "n_per_arm": 768
  }
 },
 "seeds": [
  0,
  1,
  2
 ],
 "verdict": {
  "regimes_where_conditioning_wins": 0,
  "regimes_where_rescaling_wins": 2,
  "regimes_not_separable": 1,
  "reading": "conditioning's measured benefit is not separable from, or is smaller than, a single scalar rescaling of the unguided baseline, so the paper must not credit the conditioning signal for the score gain"
 }
}
===== SPLIT =====
{
 "n_rows": 2313,
 "n_families": 852,
 "saved": {
  "train": 1482,
  "val": 831,
  "val_fraction": 0.35927367055771725
 },
 "straddling_families": 51,
 "straddling_rows": 1169,
 "family_disjoint": false,
 "largest_family": 191,
 "family_size_percentiles": {
  "p50": 1,
  "p90": 3,
  "p99": 35,
  "max": 191
 },
 "fifteen_pct_of_families": {
  "n_families_held_out": 128,
  "val_rows": 493,
  "val_fraction": 0.21314310419368784,
  "matches_saved_balance": false
 }
}
===== REGIME CONFUSION =====
{
 "names": [
  "endurance_hover",
  "dash",
  "long_range_cruise"
 ],
 "auc_matrix_requested_vs_population": {
  "endurance_hover": {
   "dash": 0.9863190085305006,
   "long_range_cruise": 0.7102295211713494
  },
  "dash": {
   "endurance_hover": 0.9733623048446806,
   "long_range_cruise": 0.9804097399461957
  },
  "long_range_cruise": {
   "endurance_hover": 0.7930022424482258,
   "dash": 0.9792370835345244
  }
 },
 "support_sizes": {
  "endurance_hover": 114,
  "dash": 109,
  "long_range_cruise": 133
 },
 "support_jaccard": {
  "endurance_hover|dash": 0.0,
  "endurance_hover|long_range_cruise": 0.1875,
  "dash|long_range_cruise": 0.0
 },
 "mutually_separated": {
  "endurance_hover|dash": true,
  "endurance_hover|long_range_cruise": true,
  "dash|long_range_cruise": true
 },
 "min_offdiag_auc": 0.7102295211713494,
 "mean_offdiag_auc": 0.9037599834125793,
 "criterion": "every off-diagonal AUC > 0.65; diagonal excluded because it compares a set with itself and is 0.5 by construction",
 "passes": true
}
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead scientific-reconciliation.md 
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0m$j=Get-Content 'evidence-v2__research_programme__data__regime_targets.json' -Raw | ConvertFrom-Json; "top keys: " + ($j.PSObject.Properties.Name -join ','); if($j.regimes){ "regime names: " + ($j.regimes.PSObject.Properties.Name -join ','); foreach($r in $j.regimes.PSObject.Properties){ "--- $($r.Name) ---"; $r.Value.PSObject.Properties | ForEach-Object { if($_.Value -is [array]){ "$($_.Name) [array $($_.Value.Count)] = " + (($_.Value | Select-Object -First 5) -join ', ') } else { "$($_.Name) = $($_.Value)" } } } }
top keys: n_manifest,n_voxels,n_without_manifest,excluded_ids_sample,excluded_ids_policy,split_source,n_train_all,n_train_with_manifest,n_val_all,n_val_with_manifest,split_counts,field_stats,regime_vector_fields,regime_vector_definition,score_formula,score_formula_python,score_range_note,min_train_support_requirement,regimes,predictor,ordering,provenance
regime names: endurance_hover,dash,long_range_cruise
--- endurance_hover ---
target_normalised [array 5] = 1.7928912172159848, -0.6946376178500415, 0.6540758540386589, -0.03857579805441182, 1.2280171547225105
target_normalised_dict = @{Hover_Time=1.7928912172159848; Max_Speed=-0.6946376178500415; Mass=0.6540758540386589; Power_MFD=-0.03857579805441182; Distance_MxSpd=1.2280171547225105}
selection_rule = train designs whose normalised Hover_Time is at or above the 80th percentile of the train distribution AND whose normalised Max_Speed is at or below the 50th percentile; the target is the mean normalised vector of exactly those train designs (an empirical centroid, not a hand-picked point)
intent = stay up as long as possible while giving up top speed
quantile_cuts = @{Hover_Time=; Max_Speed=}
retuned_from = first tried Hover_Time >= p90 AND Max_Speed <= p50, which supports only 54 train airframes (< 80); relaxed both cuts to Hover_Time >= p80 AND Max_Speed <= p50
n_train_support = 114
n_val_support = 45
median_real_score_train = 0.33630573655508755
median_real_score_val = 0.34495721406112245
median_score_within_support_train = 0.7287311914083403
median_score_within_support_val = 0.7693966009739109
mean_score_within_support_val = 0.746336873909758
mean_score_outside_support_val = 0.40247652078203666
support_train_ids [array 114] = design_1000, design_10175, design_10320, design_10796, design_10797
support_val_ids [array 45] = design_10243, design_11054, design_12693, design_137, design_1467
--- dash ---
target_normalised [array 5] = -0.696782930422873, 1.3665115125007803, -0.30585366256861696, 0.13336512691673638, -0.6191403923372237
target_normalised_dict = @{Hover_Time=-0.696782930422873; Max_Speed=1.3665115125007803; Mass=-0.30585366256861696; Power_MFD=0.13336512691673638; Distance_MxSpd=-0.6191403923372237}
selection_rule = train designs whose normalised Max_Speed is at or above the 80th percentile AND whose normalised Hover_Time is at or below the 50th percentile; the target is the mean normalised vector of exactly those train designs
intent = fast, at the cost of endurance
quantile_cuts = @{Max_Speed=; Hover_Time=}
retuned_from = first tried Max_Speed >= p90 AND Hover_Time <= p50, which supports only 62 train airframes (< 80); relaxed the speed cut to p80, keeping Hover_Time <= p50, so that dash is the exact mirror of endurance_hover
n_train_support = 109
n_val_support = 92
median_real_score_train = 0.6275060913229537
median_real_score_val = 0.7272783771957829
median_score_within_support_train = 0.936336739721205
median_score_within_support_val = 0.9446020118596484
mean_score_within_support_val = 0.887293868725321
mean_score_outside_support_val = 0.6617803044080374
support_train_ids [array 109] = design_10297, design_10321, design_10502, design_11147, design_11253
support_val_ids [array 92] = design_10069, design_10828, design_12139, design_12394, design_12451
--- long_range_cruise ---
target_normalised [array 5] = 2.209090962416219, 0.5629996986150566, 1.146255029049403, 0.6521269331689173, 2.4448931868901744
target_normalised_dict = @{Hover_Time=2.209090962416219; Max_Speed=0.5629996986150566; Mass=1.146255029049403; Power_MFD=0.6521269331689173; Distance_MxSpd=2.4448931868901744}
selection_rule = train designs whose normalised Distance_MxSpd is at or above the 90th percentile; the target is the mean normalised vector of exactly those train designs
intent = maximise the distance flown at top speed
quantile_cuts = @{Distance_MxSpd=}
retuned_from = no change needed; Distance_MxSpd >= p90 already supports 133 train airframes
n_train_support = 133
n_val_support = 46
median_real_score_train = 0.1399954984535807
median_real_score_val = 0.16647409416070322
median_score_within_support_train = 0.7602571634014309
median_score_within_support_val = 0.7813050657533523
mean_score_within_support_val = 0.7316589397092911
mean_score_outside_support_val = 0.24590638428909536
support_train_ids [array 133] = design_1000, design_10249, design_10694, design_10701, design_11101
support_val_ids [array 46] = design_1109, design_11330, design_12768, design_13149, design_1345
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0m$j=Get-Content 'evidence-v2__research_programme__data__regime_targets.json' -Raw | ConvertFrom-Json; "--- predictor ---"; $j.predictor.PSObject.Properties | ForEach-Object { if($_.Value -is [array]){ "$($_.Name): " + (($_.Value|Select-Object -First 8) -join ', ') } elseif($_.Value -is [PSCustomObject]){ "$($_.Name):"; $_.Value.PSObject.Properties | ForEach-Object { "   $($_.Name) = $($_.Value)" } } else { "$($_.Name) = $($_.Value)" } }
--- predictor ---
features: pca_00, pca_01, pca_02, pca_03, pca_04, pca_05, pca_06, pca_07
feature_names: pca_00, pca_01, pca_02, pca_03, pca_04, pca_05, pca_06, pca_07
feature_blocks:
   pca = 64 principal components of the flattened 32^3 block-max-pooled occupancy, PCA fit on train rows only
   descriptors = gd/descriptors.py::describe(), 20 named descriptors
   extents = ext_x, ext_y, ext_z of the occupied bounding box (already inside describe(), repeated here as an explicit axis-extent block as the specification asks)
pca_components = 64
cv_folds = 5
ridge_alpha_grid: 1.0, 10.0, 100.0, 300.0, 1000.0, 3000.0
ridge_alpha:
   Hover_Time = 100.0
   Max_Speed = 300.0
   Mass = 100.0
   Power_MFD = 100.0
   Distance_MxSpd = 100.0
n_train = 1325
n_val = 675
r2_floor = 0.0
r2_floor_meaning = held-out R^2 strictly above this is required for usable=True; 0.0 means the field must at least beat predicting the train mean
fields:
   Hover_Time = @{r2_heldout=0.2804525944143411; rmse_heldout=0.7207070434830997; n_train=1325; n_val=675; cv_r2_train=0.37841544605603117; usable=True; strength=weak}
   Max_Speed = @{r2_heldout=0.12111648202182013; rmse_heldout=0.8603553990360006; n_train=1325; n_val=675; cv_r2_train=0.14486519251382923; usable=True; strength=weak}
   Mass = @{r2_heldout=0.302682329281566; rmse_heldout=0.691015968245393; n_train=1325; n_val=675; cv_r2_train=0.4751398359998341; usable=True; strength=modest}
   Power_MFD = @{r2_heldout=0.11897108314841076; rmse_heldout=0.8110762792688203; n_train=1325; n_val=675; cv_r2_train=0.319693089035177; usable=True; strength=weak}
   Distance_MxSpd = @{r2_heldout=0.3134801737717917; rmse_heldout=0.7316272837786835; n_train=1325; n_val=675; cv_r2_train=0.4076571603064889; usable=True; strength=modest}
feature_set_ablation_r2:
   pca_only = @{Hover_Time=0.2661; Max_Speed=-0.0082; Mass=0.3308; Power_MFD=0.1529; Distance_MxSpd=0.2866}
   desc_only = @{Hover_Time=0.005; Max_Speed=0.0221; Mass=0.0809; Power_MFD=0.0504; Distance_MxSpd=0.0202}
   pca_plus_desc_plus_ext = @{Hover_Time=0.2495; Max_Speed=0.087; Mass=0.3359; Power_MFD=0.1581; Distance_MxSpd=0.2753}
feature_set_note = the descriptor block and extents are included per the specification, but the ablation shows they are not uniformly helpful: pure PCA is better for Distance_MxSpd. The chosen set is reported as specified, not pointwise-optimal.
leakage_checks:
   n_constant_features = 2
   n_nonconstant_features = 85
   train_feature_mean_abs_max = 2.50356548909227E-14
   train_feature_sd_min_nonconstant = 0.9999999999999956
   train_feature_sd_max_nonconstant = 1.0000000000000218
   val_feature_mean_abs_max = 1.226811702076992
   val_feature_sd_max = 1.216991489449011
   note = standardisation uses train-only mean/sd, so train features have mean 0 and sd 1 by construction while the val block does not. Train R^2 exceeds val R^2 on every field and a label-permutation control drives val R^2 negative, so the held-out numbers are not inflated by leakage.
targets = the same 5 normalised regime_vector_fields, fit on the train split only
heldout_split = family-disjoint val split (675 airframes with a manifest row)
caveat = held-out R^2 is the ceiling on what any conditioning result can mean. Fields marked weak explain under 10% of held-out variance and must not be presented as if the predictor determined them. No field reaches 0.5; 'strong' is unused.
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0mSelect-String -Path 'evidence-v2__research_programme__gd__structure_loss.py' -Pattern '^\s*(def |    # )' | Select-Object -First 60 | ForEach-Object { "$($_.LineNumber): $($_.Line)" }
51: def plan_of(v):
55: def hull_fill(plan):
69: def lobes(plan, erode=2):
76:     # ignore crumbs: a surviving lobe must be at least 2% of the plan or 6 cells
81: def struct_block(vox, src=None):
105: def _iou2(a, b):
111: def main() -> int:
126:     # --- real corpus (ceiling)
130:     # --- reconstruction (what the bottleneck carries)
140:     # --- whitening basis, reproduced exactly as the sampler needs it
146:     # --- unconditional diffusion: same k, same VAE, same whitened space, NO conditioning
163:     # --- conditioned arms, one block per requested regime (seed 0), from the npz
173:     # controls: unguided samples from the same trained arms
181:     # --- the verdict, read off the ORDINAL ranking (real > recon > uncond > cond) that the
182:     # panel figure shows, NOT off hard-coded fractions. The first version of this block
183:     # tested `recon_retains >= 0.6` and printed "the VAE already loses rotor structure" --
184:     # while the figure plainly shows rows 1-3 of `recon` reproducing the four-lobed plan
185:     # including its central void. Absolute retain-fractions are the wrong instrument here
186:     # because 2 cells of erosion separate the lobes in a thin real airframe but not in the
187:     # blurrier reconstruction, so the metric is ordinal-safe and absolute-fragile. Both
188:     # facts are recorded so a later reader cannot mistake one for the other.
190:     def ratio(b, k):
215:     # What the numbers + the figure jointly support:
216:     #   recon keeps the planform (plan-IoU high, lobes well above every sampler)
217:     #   uncond is the first population that falls to blob level
218:     #   conditioned arms are below uncond
243: def _fmt(b):
249: def _figure(out, src, rec, vox_unc, npz, regimes):
267:                 # even rows: plan; odd rows: profile (max-projection along y)
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead evidence-v2__research_programme__gd__structure_loss.py [90m[offset=40, limit=70][0m
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead evidence-v2__research_programme__gd__structure_loss.py [90m[limit=80, offset=111][0m
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0mGet-Content 'LANES.md' -Raw; "===== STATUS ====="; Get-Content 'evidence-v2__research_programme__STATUS.md' -Raw
# Ten scoped reviewer lanes ∩┐╜?" packet v1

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

R01 ∩┐╜?" Aerospace usefulness. You are a senior aircraft designer. Given the pipeline as described, state exactly what a designer can specify, what geometry the system returns, and which engineering decisions it still cannot support. Identify claims that an aerospace engineer would reject as meaningless without units, scale, rotor state, or a sizing loop.

R02 ∩┐╜?" Novelty and prior art. Judge the contribution against latent diffusion for 3D shape generation and against surrogate/CFD-in-the-loop design literature. Name the specific claim that could be novel and the specific claim that is likely already published. Do not invent citations you cannot justify from general knowledge; flag uncertainty.

R03 ∩┐╜?" Generative modelling. Audit the VAE and diffusion code for correctness and for sampling/generation validity: loss form, decoder path, whitening, EMA handling, prediction parameterization, schedule, guidance. Identify anything that would make reported reconstruction or sample quality misleading.

R04 ∩┐╜?" Conditioning. Audit how the condition vector is built, normalized, and used. Test whether the reported score separation could arise from the label-construction path rather than genuine steering. Identify the minimum fair controls.

R05 ∩┐╜?" CFD verification. Judge whether the aerodynamic evidence supports the claims: reference validity, force conventions, reference area, realized Reynolds number, convergence, and whether the comparison populations are what the text says.

R06 ∩┐╜?" Numerical methods. Examine grid resolution, pooling, LBM settings, realized-versus-requested physics, and the treatment of grid deltas as uncertainty. State which numeric statements are defensible and which are not.

R07 ∩┐╜?" Statistics and leakage. Audit split construction, exposure history across model versions, replication units (training seeds vs draws vs solver repeats), and whether any reported separation survives its own multiplicity. Identify the single most damaging methodological flaw.

R08 ∩┐╜?" Reproducibility. Trace whether each numeric result can be regenerated from recorded artifacts. Identify missing lineage that would block reproduction, and any place where a filename is being trusted as provenance.

R09 ∩┐╜?" Claim and figure consistency. Compare the lead's claim table and reconciliation against the underlying records. Find any statement that outruns its evidence, any number used with the wrong denominator, and any contradiction between documents.

R10 ∩┐╜?" Skeptical venue reviewer. Write the strongest rejection case in one page, then state the minimum evidence that would make the work publishable in a credible venue, and whether that evidence is achievable with the current artifacts.
===== STATUS =====
# Status ∩┐╜?" spatial-latent aircraft LDM

Written 2026-12-07. This file records what is measured, what is provisional, and
what is blocked. It is deliberately separate from the manuscript so that the
paper's numbers can be checked against the artefacts named here.

## What changed and why

The earlier pipeline (global 16-number latent, `gd/model.py`) could not generate
airframes, and the reason is structural rather than a training accident: its
encoder ended in `nn.Linear(flat, latent*2)` and its decoder began with
`nn.Linear(latent, ch*sp**3)`, so a 48A3 airframe became 16 numbers with no
spatial index. A denoiser over 16 numbers cannot place four rotor discs.

Measured ladder of plan-lobes (real corpus 3.91): reconstruction 2.28,
unconditional diffusion 1.64, conditioned 1.18∩┐╜?"1.60. That is the signature of a
bottleneck, not a prior, and it is why the rebuild replaced the global latent
with a spatial one.

## Current architecture (`gd/ldm.py`)

- `SpatialVAE`: 48A3 -> `(96, 6, 6, 6)` = 20,736 values, i.e. **5.3:1**
  compression, 5.32M parameters. `down=8` with a channel ladder that is narrow at
  48A3 (`hi=16`) and wide at 6A3 (`base=160`).
- `SpatialDiffusion`: 3D UNet denoiser at `ch=96`, `emb=192`, 8.68M parameters,
  cosine `alpha_bar` over 500 steps, classifier-free guidance with a learned null
  conditioning plus `p_drop=0.15`, and EMA (decay 0.999).

Two bugs in my first attempt are worth recording because each produced a
confident, parseable, wrong answer:

1. The channel ladder kept `base` wide all the way up to 24A3. Cost of a 3A3 block
   is `C^2 * 27 * V` and `V` is 8A- larger at 24A3 than at 12A3, so a 6M-parameter
   decoder peaked above 8 GiB and spilled onto system RAM over WDDM. Fixed by
   making channels FALL as the grid grows, mirroring the encoder.
2. My width benchmarks called `v(x)`, which runs **only the encoder**, so the 48A3
   output stage was never timed. Every "fits in VRAM" number in that sweep was
   measured against a smaller graph than the real training step. Re-benchmarked
   through `vae_loss` + `backward`.

## Measured results so far

VAE, held-out (347 rows, family-disjoint at 48A3):

| metric | value |
|---|---|
| recon IoU (val) | **0.9579** |
| recon IoU (train) | 0.9966 |
| val occupancy | 0.0176 (real 0.0180) |
| peak VRAM | 4,777 MiB |
| epoch time | ~49 s |

Structural check on 128 held-out rows through the same decoder
(`figs/ldm_vae_pairs.png`):

| | real | reconstruction |
|---|---|---|
| occupancy | 0.0194 | 0.0194 |
| plan occupancy | 0.3539 | 0.3531 |
| hull fill | 0.8147 | 0.8129 |
| plan lobes | 3.2188 | 3.1328 |
| components | 1.00 | 1.48 |
| plan-IoU | ∩┐╜?" | **0.976** |

So the latent is lossless for aircraft structure: the rotor discs, arms and
fuselage hump all survive, and the figure shows real and reconstruction rows as
visually indistinguishable.

## Baselines the model must beat

Same 347 held-out rows, on the 48A3 volumes:

- all-empty: IoU 0.0000
- mean-shape thresholded, best threshold (0.20): IoU **0.2587**
- nearest training neighbour (memorisation ceiling): IoU **0.6776**

The 0.9579 reconstruction is far above all three, including the memorisation
ceiling.

## Blocked / open

- **Hugging Face upload is blocked on credentials.** No token exists on this
  machine (`~/.cache/huggingface/token` absent, `HF_TOKEN` unset,
  `~/.cache/huggingface/hub` has no `stored_tokens`). Pushing the corpus as a
  public dataset needs the user to either run `huggingface-cli login` or provide
  a token. Nothing has been uploaded.
- **Diffusion prior is training now** (600 epochs, 5.3 s/epoch). Sampling,
  structure eval and the regime-specificity test have not been run against this
  checkpoint yet, so no generation claim is currently supported.
- Deadline overrun: the original 24-hour target passed during this rebuild.

## Data handling

The source corpus zips (11.42 GB of `AircraftVerse_{1,2,3}.zip`) were deleted
after the 96A3 voxels were packed to bits: `data/corpus96_packed.npy` is 255.8 MB
(32A- smaller) and was verified **bit-exact on all 2,313 files** (0 mismatches),
sha256 `6b48c8d303d2e5b1e887c50c04ecb0651864c3e58e8589393f7b9b9f4ee45b8f`.
D: free went 4.7 GB -> 16.1 GB. The 7.62 GB `voxels/*.npy` float32 arrays are
still present and are what the loader uses.
> dsh ┬╖ deepseek-v4.1-flash-1017
## Verdict: reject as stated. The claim has no supporting artifact in this packet, and two records cannot have been produced by the pinned code.

**What is actually correct** (so the rejection is not overstated). The v-parameterisation is exact: `v = ΓêÜß╛▒┬╖╬╡ ΓêÆ ΓêÜ(1ΓêÆß╛▒)┬╖zΓéÇ`, and both inversions at `ldm.py:437-438` are algebraic inverses (I verified `ΓêÜß╛▒┬╖z_t ΓêÆ ΓêÜ(1ΓêÆß╛▒)┬╖v = zΓéÇ` and `ΓêÜ(1ΓêÆß╛▒)┬╖z_t + ΓêÜß╛▒┬╖v = ╬╡`). DDIM and DDPM updates (`ldm.py:449-455`) match the standard forms, including the posterior variance `(1ΓêÆaΓÇ▓)/(1ΓêÆa)┬╖(1ΓêÆa/aΓÇ▓)`. I specifically tested whether applying classifier-free guidance to the *v*-prediction (`ldm.py:428-431`) silently differs from the ╬╡-space formula its docstring states ΓÇö it does not: `z` is shared by both branches, so ╬╡ is affine in v and extrapolating v extrapolates ╬╡ and zΓéÇ with the same `w`. Whitening (`ldm_train.py:212-221`) uses train latents only and is inverted in the correct order (`ldm_train.py:419`). GroupNorm everywhere means train/eval mode cannot corrupt sample statistics. These are sound.

**What makes the reported quality misleading.** Four things.

First, the packet's own status file withdraws the claim: `STATUS.md` records that "Sampling, structure eval and the regime-specificity test have not been run against this checkpoint yet, so no generation claim is currently supported," and the artifacts that would support it (`ldm_samples.npz`, `ldm_structure.json`, written by `cmd_sample`/`cmd_report`) are absent. The only machine-readable structural table present, `structure_loss.json`, is the *rejected* 16-dim baseline (`ckpt: runs/res48_k16_s0`); the only conditioning table, `headline.json`, is likewise baseline-path and reports that conditioning beats a scalar rescaling in **0 of 3 regimes**.

Second, `ldm_diff_s0.json` lacks the `pred` and `aug` keys that `ldm_train.py:371-376` unconditionally writes, so the archived diffusion record was not produced by the archived trainer.

Third, the two reconstruction numbers advertised are different quantities: 0.9579 is a 3-D voxel IoU (`ldm.py:502-507`, reducing dims 1ΓÇô4), while 0.721/0.976 "plan-IoU" is a 2-D max-projection IoU (`structure_loss.py:51-52,105-107`). Placing them in one progression manufactures part of the improvement.

Fourth, the architecture's stated rationale is false for the model actually trained (ch=96 ΓçÆ 20,736 latent values ΓçÆ **5.33:1**, not the "16:1" argued at `ldm.py:99`), and that latent lives in a space whose participation ratio is 42.92 (`ldm_pca.json`) fitted from 1,966 shapes (`ldm_diff_s0.json`).

**Examined:** `ldm.py`, `ldm_train.py`, `structure_loss.py` (plan/lobe/component definitions and baseline arms), `ldm_vae.json` (all 120 history rows), `ldm_diff_s0.json` (all 600), `ldm_pca.json`, `structure_loss.json`, `headline.json`, `regime_targets.json`, `split_audit.json`, `regime_confusion.json`, `STATUS.md`, `scientific-reconciliation.md`. **Not examined:** `regime.py`, `stage_a.py`, `cond_eval.json`, `cond_train.json`, `confirmation-protocol-v1.md`, checkpoints or arrays (none in packet). I did not run anything.

---

### Findings

1. **[CRITICAL]** The packet's own status file disclaims the claim under test. / evidence: `STATUS.md` "Blocked / open"; no `ldm_samples.npz` or `ldm_structure.json` in the packet / the two artifacts `cmd_sample`/`cmd_report` would produce are the only ones that could support "receives airframes", and neither exists here / remedy: ship both, regenerated by the pinned commit.

2. **[CRITICAL]** `ldm_diff_s0.json` was not produced by the pinned trainer. / evidence: keys are `stage,n_params,t_steps,epochs,bs,lr,p_drop,ema,history,n_train_latents`; `ldm_train.py:371-376` always emits `pred` and `aug` / the diffusion numbers cannot be attributed to `ldm.py` as shipped / remedy: re-emit the JSON from the pinned commit, or pin the producer.

3. **[CRITICAL]** Reconstruction quality is reported with two incompatible IoU definitions. / evidence: 0.9579 via `ldm.py:502-507` (3-D voxel); 0.721/0.976 via `structure_loss.py:105-107` (2-D plan) / a table spanning both presents a metric change as a model improvement / remedy: label every IoU with its reduction and report both for one model.

4. **[MAJOR]** The file's central architectural justification is arithmetically false for the trained width. / evidence: `ldm.py:91-99` rejects "2:1 (55,296 numbers)" and claims "16:1 at down=8"; trained ch=96 gives 96┬╖6┬│=20,736 = 5.33:1, only 2.7├ù under the rejected width / 16:1 holds only at the unused `CH=32` default (`ldm.py:59`) / remedy: restate the rationale at ch=96 or retrain at ch=32.

5. **[MAJOR]** The prior is fit in a coordinate space ~480├ù larger than the data's effective dimension. / evidence: `ldm_pca.json` `participation_ratio: 42.92` vs `N: 20736`; `ldm_diff_s0.json` `n_train_latents: 1966`; `ldm_train.py:269-271` trains on the full latent with no reduction / the denoiser must model 20,736 coordinates from 1,966 samples for ~43 effective ones ΓÇö the mechanism that yields speckle, not lobes / remedy: train in the K-dim PCA space the packet already constructs, and report sample structure against that arm.

6. **[MAJOR]** `ldm_pca.json` violates its own stated K-selection rule, and the shipped trainer does not implement the space it promises. / evidence: rule "within 0.01 of the untruncated round trip" (0.94 ΓçÆ ΓëÑ~0.93); best row K=512 reaches 0.8836 (`rel_iou_drop: 0.0563`); every row fails; `note` claims the prior "is then fitted" there, but `ldm_train.py:269-271` never reduces / the packet states a selection that its own table refutes / remedy: report K=512 as truncated and delete the unsupported note.

7. **[MAJOR]** The VAE is a deterministic autoencoder whose latent is not Gaussian, so the DDPM's assumption about zΓéÇ is untested. / evidence: `beta: 1e-05` with `kld` 1.94 at ep120 vs `bce` 7.3e-4 (`ldm_vae.json`) ΓçÆ KL contributes ~2.6% of the loss; `ldm_train.py:204` stores `mu` only / no mechanism makes the prior's input distribution Gaussian, and decoder noise tolerance is asserted in prose (`ldm.py:97-99`) with no artifact / remedy: report reconstruction at ╬▓-matched sampled latents and record the noise-tolerance sweep.

8. **[MAJOR]** `loss()`'s prediction mode is independent of the module's. / evidence: `ldm.py:325` `pred: str = "v"` vs `ldm.py:308` `self.pred`; `p_drop` default 0.1 at `ldm.py:325` vs 0.15 at `ldm_train.py:483` / a caller omitting `pred` trains on v-targets and samples as ╬╡ ΓÇö silent and plausible-looking / remedy: assert `pred == self.pred` and drop the parameter.

9. **[MAJOR]** EMA is not resumable, so "EMA weights" may not be a trajectory average. / evidence: `EMA.__init__/update` (`ldm_train.py:236-254`) keep `self.n`, never saved in `ldm_train.py:358-362` nor restored in `load_shadow`; on `--resume` the ramp `min(decay,(1+n)/(10+n))` restarts at dΓëê0.18 / the sampler's weights silently re-anchor to raw weights / remedy: persist and restore `n`.

10. **[MAJOR]** Sample-time conditioning is out-of-distribution relative to training conditioning. / evidence: training conditions on the surrogate's *predicted* vectors (`ldm_train.py:89-112`) whose held-out R┬▓ is 0.121ΓÇô0.313 (`regime_targets.json` `predictor.fields`); sampling conditions on target centroids with components to 2.44╧â (`target_normalised`), then amplifies with `w=3` / the "regime request" is an extrapolation the prior never saw / remedy: report the predicted-vs-target marginal and cap `w` to the trained regime.

11. **[MAJOR]** The only conditioning evidence present shows no conditioning benefit, and does not belong to this model. / evidence: `headline.json` `verdict.regimes_where_conditioning_wins: 0`; dash ╬ö=ΓêÆ0.0298 CI[ΓêÆ0.0409,ΓêÆ0.0188], long_range ╬ö=ΓêÆ0.0561 CI[ΓêÆ0.0687,ΓêÆ0.0431]; `cond_native_mean` 0.614/0.655/0.322 vs within-support real medians 0.729/0.936/0.760 / "improve toward it" is contradicted by the packet's own comparator / remedy: run the same frozen-╬▒ control on the spatial model.

12. **[MINOR]** Documented sampling protection is inactive at the recorded settings. / evidence: `s_max=3.0` at `ldm.py:363` but CLI default 6.0 at `ldm_train.py:494`; with unit-variance latents the 99.5th percentile is ~2.8, so the clamp never fires; and the DDIM step mixes clamped `z0` with unclamped `eps` (`ldm.py:443-450`) / the docstring credits a mechanism not in effect / remedy: state the operative `s_max` and clamp `eps` consistently.

13. **[MINOR]** The 1e-8 schedule floor creates the pathology the sampler then truncates around. / evidence: `ldm.py:210` `clamp(1e-8,1.0)`; `a_floor=1e-2` at `ldm.py:363` drops roughly the first quarter of the chain / the reverse process sampled is not the one trained over tΓêê[0,500) / remedy: use a schedule whose floor is a posted choice, and record `hi`.

14. **[MINOR]** The structural verdict is instrument-dependent, and `structure_loss.json` argues against itself. / evidence: `lobes` is post-2-erosion component count (`structure_loss.py:69-78`) and `ncomp` is unfiltered (`:93`); by `ncomp` (3.79) and `plan_iou` (0.642) the long_range_cruise arm **beats** `uncond` (8.48, 0.482), contradicting `verdict.ordinal_ranking` / two of four columns invert the claimed ordering / remedy: report per-column rankings and drop the single ordinal verdict.

15. **[MINOR]** The decode threshold is fixed in logits, not probability. / evidence: `pos_weight=20.0` (`ldm.py:486-488`) makes `logits>0` an implicit pΓëê0.048 cutoff (`ldm.py:502`, `:538`) / "fixed threshold comparable to earlier numbers" is not a fixed probability / bounded because occupancy calibrates (val 0.0176 vs real 0.0180), but must be stated / remedy: report IoU at p>0.5 alongside.

16. **[MINOR]** Model selection and provenance are unrecorded. / evidence: `best_val_iou` 0.9579 is the max over 120 epochs (argmax ep85; ep120 = 0.9554) chosen on the same set used to report it; `ldm_vae.json` omits `ch/base/hi`, so the ch=96 width is unrecoverable from the record; `STATUS.md` says 5.32M params vs `ldm_vae.json` 7,029,473 / the shipped checkpoint is not identified by its own record / remedy: log ch/base/hi and the selection rule. (Note: the 0.6776 nearest-neighbour ceiling in `STATUS.md` limits, but does not eliminate, the related family-leakage concern from `split_audit.json`.)

Verified by line-level reading of the pinned code and full traversal of every history array; no training, no CFD, no writes. The v-prediction, DDIM/DDPM algebra, and guidance path are correct ΓÇö the rejection rests on artifact provenance, latent-space sizing, and conditioning evidence, not on a numerical bug in the sampler.
