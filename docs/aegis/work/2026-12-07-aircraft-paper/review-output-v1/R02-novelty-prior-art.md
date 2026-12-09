[0m
> dsh ┬╖ deepseek-v4.1-flash-1017
I'll start by listing the packet directory and reading the required files.
[0mΓ£ù [0mRead STATUS.md failed
[91m[1mError: [0mFile not found: D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\STATUS.md

Did you mean one of these?
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\evidence-v2__research_programme__STATUS.md
[0mΓåÆ [0mRead . 
> dsh ┬╖ deepseek-v4.1-flash-1017
Files are prefixed from their original paths. Reading the required set.
[0mΓåÆ [0mRead evidence-v2__research_programme__STATUS.md 
[0mΓåÆ [0mRead scientific-reconciliation.md 
> dsh ┬╖ deepseek-v4.1-flash-1017
Reading the code and regime targets; checking sizes first.
[0m$ [0mGet-ChildItem -File | Select-Object Name,Length | Sort-Object Name | Format-Table -AutoSize | Out-String -Width 200
Name                                                         Length
----                                                         ------
baseline-reconciliation.json                                   2728
cfd-independent-unit-audit.json                                3961
confirmation-protocol-v1.md                                   12098
evidence-v2__research_programme__data__cond_eval.json          4327
evidence-v2__research_programme__data__cond_train.json         5835
evidence-v2__research_programme__data__headline.json           2372
evidence-v2__research_programme__data__ldm_diff_s0.json       46261
evidence-v2__research_programme__data__ldm_pca.json            1006
evidence-v2__research_programme__data__ldm_vae.json           21673
evidence-v2__research_programme__data__regime_confusion.json   1056
evidence-v2__research_programme__data__regime_targets.json    34294
evidence-v2__research_programme__data__split_audit.json         492
evidence-v2__research_programme__data__structure_loss.json     4270
evidence-v2__research_programme__gd__ldm.py                   22617
evidence-v2__research_programme__gd__ldm_train.py             22132
evidence-v2__research_programme__gd__regime.py                38191
evidence-v2__research_programme__gd__stage_a.py               25069
evidence-v2__research_programme__gd__structure_loss.py        13312
evidence-v2__research_programme__STATUS.md                     4296
LANES.md                                                       3985
lineage-metadata-audit.json                                    5945
manifest-label-census.json                                     1601
scientific-reconciliation.md                                  11682
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead evidence-v2__research_programme__gd__ldm.py 
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead evidence-v2__research_programme__gd__ldm_train.py 
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead evidence-v2__research_programme__data__headline.json 
[0mΓåÆ [0mRead LANES.md 
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead evidence-v2__research_programme__data__regime_confusion.json 
[0mΓåÆ [0mRead evidence-v2__research_programme__data__cond_eval.json 
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓ£▒ [0mGrep "def (score_geometry|predict_performance|load_targets|train_surrogate)|cfd|CFD|aero|score" [90min evidence-v2__research_programme__gd__regime.py ┬╖ 35 matches[0m
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead evidence-v2__research_programme__gd__regime.py [90m[limit=60][0m
[0mΓåÆ [0mRead evidence-v2__research_programme__gd__regime.py [90m[offset=520, limit=90][0m
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead evidence-v2__research_programme__gd__regime.py [90m[limit=70, offset=330][0m
[0m$ [0mpython -c "
import json
d=json.load(open(r'evidence-v2__research_programme__data__regime_targets.json'))
print(list(d.keys()))
for k,v in d.items():
    if k not in ('regimes','field_stats','support','regime_support'):
        print(k, str(v)[:400])
print('--- regimes keys', list(d['regimes'].keys()))
for r,v in d['regimes'].items():
    print(r, {kk:(vv if not isinstance(vv,list) else ('list',len(vv),vv[:5])) for kk,vv in v.items()})
"
['n_manifest', 'n_voxels', 'n_without_manifest', 'excluded_ids_sample', 'excluded_ids_policy', 'split_source', 'n_train_all', 'n_train_with_manifest', 'n_val_all', 'n_val_with_manifest', 'split_counts', 'field_stats', 'regime_vector_fields', 'regime_vector_definition', 'score_formula', 'score_formula_python', 'score_range_note', 'min_train_support_requirement', 'regimes', 'predictor', 'ordering', 'provenance']
n_manifest 2000
n_voxels 2313
n_without_manifest 313
excluded_ids_sample ['design_11709', 'design_13145', 'design_13451', 'design_15206', 'design_15268', 'design_15356', 'design_15518', 'design_16450', 'design_17030', 'design_17909', 'design_18054', 'design_18178', 'design_18225', 'design_18464', 'design_18480', 'design_18523', 'design_1854', 'design_18547', 'design_18642', 'design_18756']
excluded_ids_policy voxels with no manifest row carry no measured performance and are excluded from every conditioned statistic, target and support list in this file
split_source research_programme/data/split_train.npy + split_val.npy (family-disjoint over 743 families; indices into the 2313-row voxel ordering above). All statistics are computed on split indices INTERSECTED with manifest-present rows, so no statistic is taken from a val airframe and none from a manifest-less voxel.
n_train_all 1482
n_train_with_manifest 1325
n_val_all 831
n_val_with_manifest 675
split_counts {'n_train_all': 1482, 'n_train_with_manifest': 1325, 'n_train_manifest_less_excluded': 157, 'n_val_all': 831, 'n_val_with_manifest': 675, 'n_val_manifest_less_excluded': 156, 'n_corpus_rows_covered_by_split': 2313}
regime_vector_fields ['Hover_Time', 'Max_Speed', 'Mass', 'Power_MFD', 'Distance_MxSpd']
regime_vector_definition z_j = (p_j - mean_train) / sd_train for j in regime_vector_fields, with mean/sd from field_stats on the train split only, sd as population sd (ddof=0)
score_formula S(d, t) = exp( -0.5 * mean_j ( z_j(d) - t_j )^2 ), z_j(d) = (p_j(d) - mu_j_train) / sd_j_train, mean over the 5 regime_vector_fields
score_formula_python def regime_score(z_row, target):
    # z_row: length-5 normalised performance vector, target: length-5 normalised target
    d2 = [float(z_row[j]) - float(target[j]) for j in range(5)]
    return float(np.exp(-0.5 * sum(v * v for v in d2) / 5.0))

score_range_note S is exactly 1.0 at z = target and strictly decreasing in the Euclidean distance of the normalised vector from the target; S is in (0, 1] on all 2000 real airframes, so the [0, 1] bound holds
min_train_support_requirement 80
predictor {'features': ['pca_00', 'pca_01', 'pca_02', 'pca_03', 'pca_04', 'pca_05', 'pca_06', 'pca_07', 'pca_08', 'pca_09', 'pca_10', 'pca_11', 'pca_12', 'pca_13', 'pca_14', 'pca_15', 'pca_16', 'pca_17', 'pca_18', 'pca_19', 'pca_20', 'pca_21', 'pca_22', 'pca_23', 'pca_24', 'pca_25', 'pca_26', 'pca_27', 'pca_28', 'pca_29', 'pca_30', 'pca_31', 'pca_32', 'pca_33', 'pca_34', 'pca_35', 'pca_36', 'pca_37', 'pca_3
ordering {'method': 'sorted glob of data/aircraftverse_2k/voxels/*.npy, matching gd/stage_a.py:65', 'self_declared': False, 'detail': "build_cache does fs = sorted(glob.glob(os.path.join(VOX, '*.npy'))) and writes out[i] = pool(fs[i]), so corpus row i is the i-th path in sorted absolute filename order. data/split_train.npy and data/split_val.npy hold indices into that same ordering; the keep = X.sum(1) > 0
provenance {'script': 'research_programme/gd/regime.py', 'manifest_path': 'data/aircraftverse_2k/aircraftverse_manifest.jsonl', 'manifest_sha256': '4a81921837bef4b7c9934b493d32848ea1b9c3000e7b2e7c917599080f7e1b8f', 'numpy': '2.2.6', 'ddof': 0}
--- regimes keys ['endurance_hover', 'dash', 'long_range_cruise']
endurance_hover {'target_normalised': ('list', 5, [1.7928912172159848, -0.6946376178500415, 0.6540758540386589, -0.03857579805441182, 1.2280171547225105]), 'target_normalised_dict': {'Hover_Time': 1.7928912172159848, 'Max_Speed': -0.6946376178500415, 'Mass': 0.6540758540386589, 'Power_MFD': -0.03857579805441182, 'Distance_MxSpd': 1.2280171547225105}, 'selection_rule': 'train designs whose normalised Hover_Time is at or above the 80th percentile of the train distribution AND whose normalised Max_Speed is at or below the 50th percentile; the target is the mean normalised vector of exactly those train designs (an empirical centroid, not a hand-picked point)', 'intent': 'stay up as long as possible while giving up top speed', 'quantile_cuts': {'Hover_Time': {'op': 'ge', 'quantile': 0.8, 'threshold_normalised': 0.6030860635786132}, 'Max_Speed': {'op': 'le', 'quantile': 0.5, 'threshold_normalised': 0.04002180463947147}}, 'retuned_from': 'first tried Hover_Time >= p90 AND Max_Speed <= p50, which supports only 54 train airframes (< 80); relaxed both cuts to Hover_Time >= p80 AND Max_Speed <= p50', 'n_train_support': 114, 'n_val_support': 45, 'median_real_score_train': 0.33630573655508755, 'median_real_score_val': 0.34495721406112245, 'median_score_within_support_train': 0.7287311914083403, 'median_score_within_support_val': 0.7693966009739109, 'mean_score_within_support_val': 0.746336873909758, 'mean_score_outside_support_val': 0.40247652078203666, 'support_train_ids': ('list', 114, ['design_1000', 'design_10175', 'design_10320', 'design_10796', 'design_10797']), 'support_val_ids': ('list', 45, ['design_10243', 'design_11054', 'design_12693', 'design_137', 'design_1467'])}
dash {'target_normalised': ('list', 5, [-0.696782930422873, 1.3665115125007803, -0.30585366256861696, 0.13336512691673638, -0.6191403923372237]), 'target_normalised_dict': {'Hover_Time': -0.696782930422873, 'Max_Speed': 1.3665115125007803, 'Mass': -0.30585366256861696, 'Power_MFD': 0.13336512691673638, 'Distance_MxSpd': -0.6191403923372237}, 'selection_rule': 'train designs whose normalised Max_Speed is at or above the 80th percentile AND whose normalised Hover_Time is at or below the 50th percentile; the target is the mean normalised vector of exactly those train designs', 'intent': 'fast, at the cost of endurance', 'quantile_cuts': {'Max_Speed': {'op': 'ge', 'quantile': 0.8, 'threshold_normalised': 0.7700562525564153}, 'Hover_Time': {'op': 'le', 'quantile': 0.5, 'threshold_normalised': -0.4118482306705574}}, 'retuned_from': 'first tried Max_Speed >= p90 AND Hover_Time <= p50, which supports only 62 train airframes (< 80); relaxed the speed cut to p80, keeping Hover_Time <= p50, so that dash is the exact mirror of endurance_hover', 'n_train_support': 109, 'n_val_support': 92, 'median_real_score_train': 0.6275060913229537, 'median_real_score_val': 0.7272783771957829, 'median_score_within_support_train': 0.936336739721205, 'median_score_within_support_val': 0.9446020118596484, 'mean_score_within_support_val': 0.887293868725321, 'mean_score_outside_support_val': 0.6617803044080374, 'support_train_ids': ('list', 109, ['design_10297', 'design_10321', 'design_10502', 'design_11147', 'design_11253']), 'support_val_ids': ('list', 92, ['design_10069', 'design_10828', 'design_12139', 'design_12394', 'design_12451'])}
long_range_cruise {'target_normalised': ('list', 5, [2.209090962416219, 0.5629996986150566, 1.146255029049403, 0.6521269331689173, 2.4448931868901744]), 'target_normalised_dict': {'Hover_Time': 2.209090962416219, 'Max_Speed': 0.5629996986150566, 'Mass': 1.146255029049403, 'Power_MFD': 0.6521269331689173, 'Distance_MxSpd': 2.4448931868901744}, 'selection_rule': 'train designs whose normalised Distance_MxSpd is at or above the 90th percentile; the target is the mean normalised vector of exactly those train designs', 'intent': 'maximise the distance flown at top speed', 'quantile_cuts': {'Distance_MxSpd': {'op': 'ge', 'quantile': 0.9, 'threshold_normalised': 1.471766643354766}}, 'retuned_from': 'no change needed; Distance_MxSpd >= p90 already supports 133 train airframes', 'n_train_support': 133, 'n_val_support': 46, 'median_real_score_train': 0.1399954984535807, 'median_real_score_val': 0.16647409416070322, 'median_score_within_support_train': 0.7602571634014309, 'median_score_within_support_val': 0.7813050657533523, 'mean_score_within_support_val': 0.7316589397092911, 'mean_score_outside_support_val': 0.24590638428909536, 'support_train_ids': ('list', 133, ['design_1000', 'design_10249', 'design_10694', 'design_10701', 'design_11101']), 'support_val_ids': ('list', 46, ['design_1109', 'design_11330', 'design_12768', 'design_13149', 'design_1345'])}
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0mpython -c "
import json
d=json.load(open(r'evidence-v2__research_programme__data__ldm_diff_s0.json'))
def walk(o,p=''):
    if isinstance(o,dict):
        for k,v in o.items():
            if isinstance(v,(dict,list)):
                print(p+'/'+k, type(v).__name__, len(v))
                if p.count('/')<2: walk(v,p+'/'+k)
            else:
                print(p+'/'+k,'=',v)
    elif isinstance(o,list) and o and isinstance(o[0],dict):
        print(p+'[0] keys',list(o[0].keys()))
walk(d)
" 2>&1 | head -60
head : The term 'head' is not recognized as the name of a cmdlet, function, script file, or operable program. Check 
the spelling of the name, or if a path was included, verify that the path is correct and try again.
At line:15 char:10
+ " 2>&1 | head -60
+          ~~~~
    + CategoryInfo          : ObjectNotFound: (head:String) [], CommandNotFoundException
    + FullyQualifiedErrorId : CommandNotFoundException
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0mpython -c "
import json
d=json.load(open(r'evidence-v2__research_programme__data__ldm_diff_s0.json'))
print(list(d.keys()))
for k,v in d.items():
    if isinstance(v,list): print(k,'list len',len(v), v[-2:] if len(str(v[-1]))<600 else str(v[-1])[:400])
    elif isinstance(v,dict): print(k,'dict keys',list(v.keys())[:20])
    else: print(k,'=',v)
"
['stage', 'n_params', 't_steps', 'epochs', 'bs', 'lr', 'p_drop', 'ema', 'history', 'n_train_latents']
stage = diff
n_params = 8681669
t_steps = 500
epochs = 600
bs = 32
lr = 0.0002
p_drop = 0.15
ema = 0.999
history list len 600 [{'epoch': 599, 'loss': 0.06799787285947992, 'sec': 11.0}, {'epoch': 600, 'loss': 0.06573830211475011, 'sec': 10.8}]
n_train_latents = 1966
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0mpython -c "
import json
d=json.load(open(r'evidence-v2__research_programme__data__structure_loss.json'))
print(json.dumps(d,indent=1)[:3000])
"
{
 "res": 48,
 "n": 128,
 "ckpt": "runs/res48_k16_s0",
 "blocks": {
  "real": {
   "occ": 0.01731328611020689,
   "plan_occ": 0.3510267469618056,
   "hull_fill": 0.8056530346819554,
   "lobes": 3.90625,
   "lobes_e1": 3.4609375,
   "ncomp": 1.0,
   "hull_fill_sd": 0.14794699946490475,
   "n": 128
  },
  "recon": {
   "occ": 0.014841927422417533,
   "plan_occ": 0.3190985785590278,
   "hull_fill": 0.8693126007450025,
   "lobes": 2.28125,
   "lobes_e1": 1.8046875,
   "ncomp": 4.640625,
   "plan_iou": 0.7209907814712118,
   "hull_fill_sd": 0.1838160172162406,
   "n": 128
  },
  "uncond": {
   "occ": 0.021456612481011283,
   "plan_occ": 0.3651360405815972,
   "hull_fill": 0.7702591057636035,
   "lobes": 1.640625,
   "lobes_e1": 1.609375,
   "ncomp": 8.4765625,
   "plan_iou": 0.482301088341345,
   "hull_fill_sd": 0.3093433043276733,
   "n": 128
  },
  "cond:endurance_hover": {
   "occ": 0.019087120338722514,
   "plan_occ": 0.311614990234375,
   "hull_fill": 0.8263165452312768,
   "lobes": 1.484375,
   "lobes_e1": 1.453125,
   "ncomp": 6.3828125,
   "plan_iou": 0.5424594326985216,
   "hull_fill_sd": 0.19945328120110012,
   "n": 128
  },
  "cond:dash": {
   "occ": 0.01861784193250868,
   "plan_occ": 0.33810085720486116,
   "hull_fill": 0.8671851856620005,
   "lobes": 1.6015625,
   "lobes_e1": 1.515625,
   "ncomp": 6.78125,
   "plan_iou": 0.5160451796326906,
   "hull_fill_sd": 0.21007676051568916,
   "n": 128
  },
  "cond:long_range_cruise": {
   "occ": 0.023734975744176795,
   "plan_occ": 0.3892381456163194,
   "hull_fill": 0.91639842656875,
   "lobes": 1.1796875,
   "lobes_e1": 1.1328125,
   "ncomp": 3.7890625,
   "plan_iou": 0.6420287880362601,
   "hull_fill_sd": 0.15100511794917965,
   "n": 128
  },
  "control:endurance_hover": {
   "occ": 0.018898646036783852,
   "plan_occ": 0.3348320855034722,
   "hull_fill": 0.846094634863228,
   "lobes": 1.4296875,
   "lobes_e1": 1.359375,
   "ncomp": 5.125,
   "plan_iou": 0.4782903826846102,
   "hull_fill_sd": 0.27813543540744423,
   "n": 128
  },
  "control:dash": {
   "occ": 0.01696028532805266,
   "plan_occ": 0.3092176649305556,
   "hull_fill": 0.8040816609786638,
   "lobes": 1.625,
   "lobes_e1": 1.578125,
   "ncomp": 5.8359375,
   "plan_iou": 0.4416703131895016,
   "hull_fill_sd": 0.29314508521898774,
   "n": 128
  },
  "control:long_range_cruise": {
   "occ": 0.01555103725857205,
   "plan_occ": 0.3060234917534722,
   "hull_fill": 0.7595246988169235,
   "lobes": 1.4609375,
   "lobes_e1": 1.4921875,
   "ncomp": 5.828125,
   "plan_iou": 0.4532734326565036,
   "hull_fill_sd": 0.3082509340213183,
   "n": 128
  }
 },
 "latent_norm_uncond": 10.240104675292969,
 "verdict": {
  "real_hull_fill": 0.8056530346819554,
  "real_lobes": 3.90625,
  "recon_hull_fill": 0.8693126007450025,
  "recon_lobes": 2.28125,
  "recon_plan_iou": 0.7209907814712118,
  "uncond_hull_fill": 0.7702591057636035,
  "uncond_lobes": 1.640625,
  "uncond_plan_iou": 0.482301088341345,
  "recon_retains_lobes_frac": 0.584,
  "uncond_retains_lobes_fra
> dsh ┬╖ deepseek-v4.1-flash-1017
**R02 ΓÇö Novelty & prior art**

**Verdict.** Reject as stated. The claim is not one claim but three, and the packet supports none of them in the form written: there is no CFD in the loop, no generation result attributable to the current checkpoint, and no demonstration that conditioning beats a baseline a designer already has. What remains is a competent re-implementation of published latent diffusion plus a set of diagnostics that are more interesting than the headline.

**What the claim says vs. what the code does.**
- "CFD-informed scoring" ΓåÆ `regime.py:8` states plainly: "there is no CFD substitute for a full mission analysis here, so the honest instrument is a geometry->performance regressor." The scorer is `_Predictor` = PCA(32┬│) + descriptors + ridge (`regime.py:375-380`), held-out R┬▓ 0.12ΓÇô0.31 (`cond_eval.json::predicted_performance_is_weak`). Solver output appears only in `aero_score.json`, on the *older* conditional population (reconciliation ┬º3).
- "a designer specifies a flight regime" ΓåÆ the regime is a 5-D normalised centroid of a quantile-selected training subset (`regime_targets.json::regimes.*.selection_rule`), i.e. a point inside the corpus's own performance distribution.
- "receives airframes that improve toward it" ΓåÆ single-shot conditional DDPM sampling at fixed guidance wΓêê{1,3} (`ldm_train.py:411-431, 502`). No reranker, no rejector, no feedback loop, no optimizer.
- "supports aircraft design" ΓåÆ `ldm_diff_s0.json` contains only 600 loss values. `STATUS.md:87-89` and reconciliation ┬º1 both say no sampling/structure/regime test exists for the spatial checkpoint, and the sample archive's recorded latent header is 32├ù12├ù12├ù12, not 96├ù6├ù6├ù6.

**The one claim that could be novel.** Not the pipeline. The defensible candidate is the *measurement* result: that an apparent regime-conditioning gain is not separable from a single scalar rescaling of the unguided baseline's score (`headline.json::verdict`, deltas ΓêÆ0.008 [CI spans zero], ΓêÆ0.030, ΓêÆ0.056), paired with the topology ladder that localises the failure to the latent (lobes 3.91 real ΓåÆ 2.28 recon ΓåÆ 1.64 uncond ΓåÆ 1.18ΓÇô1.60 cond, `structure_loss.json`; `STATUS.md:15-18`). Framed as a controlled negative result about how conditional 3-D design claims are validated, that is publishable and I cannot name a paper that does it for aircraft voxels.

**The one claim likely already published.** "A conditional generative model maps a requested performance/mission target to shapes." Conditional GAN/VAE inverse aerodynamic design is a mature genre (airfoil conditioning on lift/drag targets; latent-space optimisation in a VAE). I recall Achour et al. (AIAA, conditional GAN for airfoil shape optimisation) and B├⌐zier-GAN airfoil work (Chen/Fuge), plus Yu et al. on deep generative topology optimisation; **I cannot verify year, venue or exact title from this packet and did not search the web ΓÇö treat these as medium-confidence pointers, not citations.** Same for the model side: Rombach 2022 (LDM), Ho 2020, Nichol & Dhariwal 2021, Ho & Salimans 2022, Salimans & Ho 2022, Luo & Hu 2021, Zeng 2022 (LION), Zhou 2021 (point-voxel diffusion) are high-confidence general knowledge. AircraftVerse (`arxiv 2306.05562`) is itself a generative-aircraft-design dataset, so "voxel aircraft generator" is not a contribution by itself; I do not know whether it ships a latent-diffusion baseline.

**Most damaging prior-art argument.** Retrieval. Real training designs drawn from each regime's own support set score *higher* on the authors' own instrument than the conditioned samples do (0.7287 / 0.9363 / 0.7603 vs `cond_eval.json` cond_means 0.6893 / 0.7486 / 0.6777). Different populations and n, so indicative not controlled ΓÇö but a reviewer will ask it, and the generator currently loses.

**Examined:** all 22 packet files' names; STATUS.md, scientific-reconciliation.md, ldm.py, ldm_train.py, regime.py (structure, scorer, predictor), regime_targets.json keys/regimes, headline.json, cond_eval.json, regime_confusion.json, ldm_diff_s0.json, structure_loss.json. **Not examined:** ldm_vae.json, ldm_pca.json, cond_train.json, split_audit.json, stage_a.py, structure_loss.py, confirmation-protocol-v1.md, the three lead audits in full; no code run, no training, no CFD, no other lane.

---

**Findings**

1. **[CRITICAL]** Scoring is a surrogate regressor, not CFD, so the "CFD-informed" half of the claim is unsupported.
 evidence: `regime.py:8, 375-380`; `cond_eval.json::predicted_performance_is_weak` (R┬▓ 0.119ΓÇô0.313); `scientific-reconciliation.md:27`.
 why: the contribution is being positioned against a literature that actually closes the loop with a solver; without a solver in the loop the comparison is to surrogate-conditioned generation, which is commoner and weaker.
 remedy: either run the solver on a small generated subset inside the loop, or delete "CFD-informed" and reposition against surrogate-conditioned design.

2. **[CRITICAL]** No generation instance in the packet is attributable to the current spatial checkpoint.
 evidence: `ldm_diff_s0.json` (training loss history only, epochs=600); `STATUS.md:87-89`; `scientific-reconciliation.md:19` (archived latent header 32├ù12├ù12├ù12 vs model's 96├ù6├ù6├ù6).
 why: the verb "receives airframes" has no supported artefact, so the claim is asserted, not shown.
 remedy: one frozen sampling receipt ΓÇö checkpoint digest, sample archive digest, structure block, regime scores ΓÇö chained to the parent checkpoint.

3. **[CRITICAL]** Missing retrieval baseline; the generator loses to "return a stored design from the target regime."
 evidence: `regime_targets.json::regimes.*.median_score_within_support_train` = 0.7287 / 0.9363 / 0.7603 vs `cond_eval.json::T2_level.*.cond_mean` = 0.6893 / 0.7486 / 0.6777; support sets n=114/109/133.
 why: if retrieval beats generation on the authors' own metric, the generative contribution to design is nil. Populations differ, so this is indicative ΓÇö but it is the first question a prior-art reviewer asks.
 remedy: add a retrieval arm per regime, matched n, same scorer; report both or drop the design claim.

4. **[MAJOR]** Conditioning is circular: the condition vector is the surrogate's own prediction of that training shape, and the same surrogate scores the samples.
 evidence: `ldm_train.py:89-112` (`build_conditioning` ΓåÆ `predict_performance`); `regime.py:586-598` (`score_geometry` = predict then score); `scientific-reconciliation.md:27`.
 why: score increase measures self-consistency with one weak mapping, so no outcome here can distinguish physics from surrogate inversion; this is the mechanism by which the capability claim can grow without physical improvement.
 remedy: split the surrogate ΓÇö fit conditioning on one manifest half, score on the other ΓÇö or score a sample subset with the solver.

5. **[MAJOR]** Conditioning is not separable from a single scalar rescaling of the unguided baseline.
 evidence: `headline.json::regimes.*.cond_beats_rescaled` (delta ΓêÆ0.0080 CI [ΓêÆ0.0178, +0.0018]; ΓêÆ0.0298; ΓêÆ0.0561); `verdict.reading`.
 why: the "regime steering" novelty claim fails against a one-parameter control for the only pipeline that has that control; a reviewer will transfer the burden to the spatial model.
 remedy: run the identical rescaling control on the spatial checkpoint before any steering claim.

6. **[MAJOR]** The model is textbook and self-declared non-novel; the contribution cannot rest on architecture.
 evidence: `ldm.py:37-38` ("Nothing here is novel; this is the ordinary LDM construction"); `ldm.py:205-210, 295-305, 325-358`.
 why: a reviewer reads this as an application of Rombach/Ho/Nichol/Ho-Salimans/Salimans-Ho to voxels, so novelty must be claimed at the measurement or conditioning design level.
 remedy: prior-art positioning table; lead with the diagnostic result, not the architecture.

7. **[MAJOR]** "Improve toward it" implies iteration that does not exist.
 evidence: `ldm_train.py:411-431` (single `net.sample` per weight/regime), `:502` (weights fixed to {1.0, 3.0}); no scoring anywhere in the sampling loop.
 why: surrogate-in-the-loop design literature is literally looped (propose ΓåÆ score ΓåÆ re-propose); one-shot conditional sampling is a different and weaker claim.
 remedy: add score-based rejection/reranking or guidance search, or replace "improve" with "are sampled conditional on".

8. **[MINOR]** Regime targets are in-distribution centroids, the easy case for conditional generation.
 evidence: `regime_targets.json::regimes.*.selection_rule`, `n_train_support` 114/109/133, `retuned_from` (cuts relaxed twice to reach the 80-design floor).
 why: "novel regime specification" is thinly supported, and reviewers will demand extrapolative targets.
 remedy: add ΓëÑ1 target outside the training support (e.g. combined high speed and high hover time) and report it.

9. **[MINOR]** Quantities a novelty claim would lean on are internally inconsistent.
 evidence: `STATUS.md:22-24` (5.32M params, 5.3:1, ch=96/base=160/hi=16) vs `ldm.py:59-60` (CH=BASE=32, hi=8) vs `scientific-reconciliation.md:15` (n_params 7,029,473); `ldm.py:22` vs `:99` (4├ù vs 8├ù down, 16:1 vs 5.3:1).
 why: any "state-of-the-art compression at this fidelity" framing is unverifiable, and the discrepancy invites the suspicion that headline numbers come from a configuration that was not trained.
 remedy: one machine-written config digest per reported artefact; delete the numbers that cannot be traced.

Verified: read-only throughout; no file written, no training or solver run, no other lane consulted. Claim rejected on the packet's own records, not on external literature I could not verify.
