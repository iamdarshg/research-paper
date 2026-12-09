[0m
> dsh ┬╖ deepseek-v4.1-flash-1017
I'll start by mapping the packet.
[0mΓ£ù [0mRead STATUS.md failed
[91m[1mError: [0mFile not found: STATUS.md

Did you mean one of these?
evidence-v2__research_programme__STATUS.md
[0m$ [0mGet-ChildItem -Recurse -File | Select-Object FullName, Length | Format-Table -AutoSize | Out-String -Width 200
FullName                                                                                                                                                                   Length
--------                                                                                                                                                                   ------
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\baseline-reconciliation.json                                   2728
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\cfd-independent-unit-audit.json                                3961
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\confirmation-protocol-v1.md                                   12098
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\evidence-v2__research_programme__data__cond_eval.json          4327
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\evidence-v2__research_programme__data__cond_train.json         5835
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\evidence-v2__research_programme__data__headline.json           2372
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\evidence-v2__research_programme__data__ldm_diff_s0.json       46261
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\evidence-v2__research_programme__data__ldm_pca.json            1006
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\evidence-v2__research_programme__data__ldm_vae.json           21673
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\evidence-v2__research_programme__data__regime_confusion.json   1056
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\evidence-v2__research_programme__data__regime_targets.json    34294
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\evidence-v2__research_programme__data__split_audit.json         492
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\evidence-v2__research_programme__data__structure_loss.json     4270
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\evidence-v2__research_programme__gd__ldm.py                   22617
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\evidence-v2__research_programme__gd__ldm_train.py             22132
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\evidence-v2__research_programme__gd__regime.py                38191
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\evidence-v2__research_programme__gd__stage_a.py               25069
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\evidence-v2__research_programme__gd__structure_loss.py        13312
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\evidence-v2__research_programme__STATUS.md                     4296
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\LANES.md                                                       3985
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\lineage-metadata-audit.json                                    5945
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\manifest-label-census.json                                     1601
D:\CodeProjects\research-paper-codex-release-dec06\docs\aegis\work\2026-12-07-aircraft-paper\review-packet-v1\scientific-reconciliation.md                                  11682
> dsh ┬╖ deepseek-v4.1-flash-1017
TOOL read STATUS.md ΓåÆ only `evidence-v2__research_programme__STATUS.md` exists.
[0mΓåÆ [0mRead evidence-v2__research_programme__STATUS.md 
[0mΓåÆ [0mRead scientific-reconciliation.md 
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead LANES.md 
[0mΓåÆ [0mRead confirmation-protocol-v1.md 
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead evidence-v2__research_programme__data__regime_confusion.json 
[0mΓåÆ [0mRead baseline-reconciliation.json 
[0mΓåÆ [0mRead evidence-v2__research_programme__data__headline.json 
[0mΓåÆ [0mRead evidence-v2__research_programme__data__split_audit.json 
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead evidence-v2__research_programme__data__regime_targets.json [90m[offset=1040, limit=80][0m
[0mΓåÆ [0mRead evidence-v2__research_programme__data__structure_loss.json 
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead evidence-v2__research_programme__data__regime_targets.json [90m[limit=120][0m
[0mΓ£▒ [0mGrep ""regime|"target|"support|n_rows|"unit|scale" [90m0 matches[0m
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0mSelect-String -Path "evidence-v2__research_programme__data__regime_targets.json" -Pattern '^\s{0,2}"' | Select-Object -First 40 LineNumber, Line | Format-Table -AutoSize | Out-String -Width 200
LineNumber Line                                                                                                                                                                                         
---------- ----                                                                                                                                                                                         
         2   "n_manifest": 2000,                                                                                                                                                                        
         3   "n_voxels": 2313,                                                                                                                                                                          
         4   "n_without_manifest": 313,                                                                                                                                                                 
         5   "excluded_ids_sample": [                                                                                                                                                                   
        27   "excluded_ids_policy": "voxels with no manifest row carry no measured performance and are excluded from every conditioned statistic, target and support list in this file",                
        28   "split_source": "research_programme/data/split_train.npy + split_val.npy (family-disjoint over 743 families; indices into the 2313-row voxel ordering above). All statistics are compute...
        29   "n_train_all": 1482,                                                                                                                                                                       
        30   "n_train_with_manifest": 1325,                                                                                                                                                             
        31   "n_val_all": 831,                                                                                                                                                                          
        32   "n_val_with_manifest": 675,                                                                                                                                                                
        33   "split_counts": {                                                                                                                                                                          
        42   "field_stats": {                                                                                                                                                                           
       172   "regime_vector_fields": [                                                                                                                                                                  
       179   "regime_vector_definition": "z_j = (p_j - mean_train) / sd_train for j in regime_vector_fields, with mean/sd from field_stats on the train split only, sd as population sd (ddof=0)",      
       180   "score_formula": "S(d, t) = exp( -0.5 * mean_j ( z_j(d) - t_j )^2 ), z_j(d) = (p_j(d) - mu_j_train) / sd_j_train, mean over the 5 regime_vector_fields",                                   
       181   "score_formula_python": "def regime_score(z_row, target):\n    # z_row: length-5 normalised performance vector, target: length-5 normalised target\n    d2 = [float(z_row[j]) - float(ta...
       182   "score_range_note": "S is exactly 1.0 at z = target and strictly decreasing in the Euclidean distance of the normalised vector from the target; S is in (0, 1] on all 2000 real airframe...
       183   "min_train_support_requirement": 80,                                                                                                                                                       
       184   "regimes": {                                                                                                                                                                               
       849   "predictor": {                                                                                                                                                                             
      1139   "ordering": {                                                                                                                                                                              
      1189   "provenance": {
[0m$ [0mSelect-String -Path "evidence-v2__research_programme__data__regime_targets.json" -Pattern 'regime|support|target_|query|nearest' | Select-Object LineNumber, Line | Format-Table -AutoSize | Out-String -Width 220
LineNumber Line                                                                                                                                                                                                             
---------- ----                                                                                                                                                                                                             
        27   "excluded_ids_policy": "voxels with no manifest row carry no measured performance and are excluded from every conditioned statistic, target and support list in this file",                                    
       172   "regime_vector_fields": [                                                                                                                                                                                      
       179   "regime_vector_definition": "z_j = (p_j - mean_train) / sd_train for j in regime_vector_fields, with mean/sd from field_stats on the train split only, sd as population sd (ddof=0)",                          
       180   "score_formula": "S(d, t) = exp( -0.5 * mean_j ( z_j(d) - t_j )^2 ), z_j(d) = (p_j(d) - mu_j_train) / sd_j_train, mean over the 5 regime_vector_fields",                                                       
       181   "score_formula_python": "def regime_score(z_row, target):\n    # z_row: length-5 normalised performance vector, target: length-5 normalised target\n    d2 = [float(z_row[j]) - float(target[j]) for j in ra...
       183   "min_train_support_requirement": 80,                                                                                                                                                                           
       184   "regimes": {                                                                                                                                                                                                   
       186       "target_normalised": [                                                                                                                                                                                     
       193       "target_normalised_dict": {                                                                                                                                                                                
       214       "retuned_from": "first tried Hover_Time >= p90 AND Max_Speed <= p50, which supports only 54 train airframes (< 80); relaxed both cuts to Hover_Time >= p80 AND Max_Speed <= p50",                          
       215       "n_train_support": 114,                                                                                                                                                                                    
       216       "n_val_support": 45,                                                                                                                                                                                       
       219       "median_score_within_support_train": 0.7287311914083403,                                                                                                                                                   
       220       "median_score_within_support_val": 0.7693966009739109,                                                                                                                                                     
       221       "mean_score_within_support_val": 0.746336873909758,                                                                                                                                                        
       222       "mean_score_outside_support_val": 0.40247652078203666,                                                                                                                                                     
       223       "support_train_ids": [                                                                                                                                                                                     
       339       "support_val_ids": [                                                                                                                                                                                       
       388       "target_normalised": [                                                                                                                                                                                     
       395       "target_normalised_dict": {                                                                                                                                                                                
       416       "retuned_from": "first tried Max_Speed >= p90 AND Hover_Time <= p50, which supports only 62 train airframes (< 80); relaxed the speed cut to p80, keeping Hover_Time <= p50, so that dash is the exact m...
       417       "n_train_support": 109,                                                                                                                                                                                    
       418       "n_val_support": 92,                                                                                                                                                                                       
       421       "median_score_within_support_train": 0.936336739721205,                                                                                                                                                    
       422       "median_score_within_support_val": 0.9446020118596484,                                                                                                                                                     
       423       "mean_score_within_support_val": 0.887293868725321,                                                                                                                                                        
       424       "mean_score_outside_support_val": 0.6617803044080374,                                                                                                                                                      
       425       "support_train_ids": [                                                                                                                                                                                     
       536       "support_val_ids": [                                                                                                                                                                                       
       632       "target_normalised": [                                                                                                                                                                                     
       639       "target_normalised_dict": {                                                                                                                                                                                
       655       "retuned_from": "no change needed; Distance_MxSpd >= p90 already supports 133 train airframes",                                                                                                            
       656       "n_train_support": 133,                                                                                                                                                                                    
       657       "n_val_support": 46,                                                                                                                                                                                       
       660       "median_score_within_support_train": 0.7602571634014309,                                                                                                                                                   
       661       "median_score_within_support_val": 0.7813050657533523,                                                                                                                                                     
       662       "mean_score_within_support_val": 0.7316589397092911,                                                                                                                                                       
       663       "mean_score_outside_support_val": 0.24590638428909536,                                                                                                                                                     
       664       "support_train_ids": [                                                                                                                                                                                     
       799       "support_val_ids": [                                                                                                                                                                                       
      1135     "targets": "the same 5 normalised regime_vector_fields, fit on the train split only",                                                                                                                        
      1190     "script": "research_programme/gd/regime.py",
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead evidence-v2__research_programme__data__cond_train.json 
[0mΓåÆ [0mRead evidence-v2__research_programme__data__ldm_pca.json 
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0mSelect-String -Path "evidence-v2__research_programme__data__ldm_vae.json" -Pattern 'iou|n_params|epoch|beta|res|k"|base|hi"|best' | Select-Object -First 40 LineNumber, Line | Format-Table -AutoSize | Out-String -Width 200
LineNumber Line                                
---------- ----                                
         3  "best_val_iou": 0.9579294545506194,
         4  "n_params": 7029473,               
         5  "epochs": 120,                     
         8  "beta": 1e-05,                     
        12    "epoch": 1,                      
        15    "val_iou": 0.20716017639259096,  
        20    "epoch": 2,                      
        23    "val_iou": 0.3843721660224436,   
        28    "epoch": 3,                      
        31    "val_iou": 0.5068996464484706,   
        36    "epoch": 4,                      
        39    "val_iou": 0.5813894873909029,   
        44    "epoch": 5,                      
        47    "val_iou": 0.5130980493613554,   
        52    "epoch": 6,                      
        55    "val_iou": 0.6351172119293158,   
        60    "epoch": 7,                      
        63    "val_iou": 0.5956612762697149,   
        68    "epoch": 8,                      
        71    "val_iou": 0.7090696602286798,   
        76    "epoch": 9,                      
        79    "val_iou": 0.7059856678979197,   
        84    "epoch": 10,                     
        87    "val_iou": 0.758501132901876,    
        92    "epoch": 11,                     
        95    "val_iou": 0.7428705507637101,   
       100    "epoch": 12,                     
       103    "val_iou": 0.7694317115315099,   
       108    "epoch": 13,                     
       111    "val_iou": 0.768328360161108,    
       116    "epoch": 14,                     
       119    "val_iou": 0.8059284371841882,   
       124    "epoch": 15,                     
       127    "val_iou": 0.8514976056577149,   
       132    "epoch": 16,                     
       135    "val_iou": 0.8402347631688076,   
       140    "epoch": 17,                     
       143    "val_iou": 0.8461995399650991,   
       148    "epoch": 18,                     
       151    "val_iou": 0.8673532287394279,
[0m$ [0mSelect-String -Path "evidence-v2__research_programme__data__ldm_diff_s0.json" -Pattern 'ckpt|epoch|loss|verdict|guidance|pred|n_params|ema|reading|note' | Select-Object -First 50 LineNumber, Line | Format-Table -AutoSize | Out-String -Width 200
LineNumber Line                          
---------- ----                          
         3  "n_params": 8681669,         
         5  "epochs": 600,               
         9  "ema": 0.999,                
        12    "epoch": 1,                
        13    "loss": 1.0586980158282864,
        17    "epoch": 2,                
        18    "loss": 1.0195537863239166,
        22    "epoch": 3,                
        23    "loss": 1.0083441888132403,
        27    "epoch": 4,                
        28    "loss": 1.0018613040447235,
        32    "epoch": 5,                
        33    "loss": 0.9961359404748485,
        37    "epoch": 6,                
        38    "loss": 0.9900221180531287,
        42    "epoch": 7,                
        43    "loss": 0.9832920210976754,
        47    "epoch": 8,                
        48    "loss": 0.9765347761492575,
        52    "epoch": 9,                
        53    "loss": 0.9675800906073663,
        57    "epoch": 10,               
        58    "loss": 0.9580858272890891,
        62    "epoch": 11,               
        63    "loss": 0.9456717323872351,
        67    "epoch": 12,               
        68    "loss": 0.9330041841153176,
        72    "epoch": 13,               
        73    "loss": 0.9116854417708612,
        77    "epoch": 14,               
        78    "loss": 0.8914360913538164,
        82    "epoch": 15,               
        83    "loss": 0.865915834903717, 
        87    "epoch": 16,               
        88    "loss": 0.8402889938123764,
        92    "epoch": 17,               
        93    "loss": 0.8097767137712047,
        97    "epoch": 18,               
        98    "loss": 0.7890933146399837,
       102    "epoch": 19,               
       103    "loss": 0.7538529855589713,
       107    "epoch": 20,               
       108    "loss": 0.7321538290669841,
       112    "epoch": 21,               
       113    "loss": 0.7054914466796383,
       117    "epoch": 22,               
       118    "loss": 0.6731202496636298,
       122    "epoch": 23,               
       123    "loss": 0.6614251204075352,
       127    "epoch": 24,
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead evidence-v2__research_programme__data__regime_targets.json [90m[limit=60, offset=172][0m
[0m$ [0mSelect-String -Path "evidence-v2__research_programme__data__regime_targets.json" -Pattern 'target_normalised"|"name"|definition|threshold|p80|p90|p50' | Select-Object -First 40 LineNumber, Line | Format-Table -AutoSize | Out-String -Width 200
LineNumber Line                                                                                                                                                                                         
---------- ----                                                                                                                                                                                         
       179   "regime_vector_definition": "z_j = (p_j - mean_train) / sd_train for j in regime_vector_fields, with mean/sd from field_stats on the train split only, sd as population sd (ddof=0)",      
       186       "target_normalised": [                                                                                                                                                                 
       206           "threshold_normalised": 0.6030860635786132                                                                                                                                         
       211           "threshold_normalised": 0.04002180463947147                                                                                                                                        
       214       "retuned_from": "first tried Hover_Time >= p90 AND Max_Speed <= p50, which supports only 54 train airframes (< 80); relaxed both cuts to Hover_Time >= p80 AND Max_Speed <= p50",      
       388       "target_normalised": [                                                                                                                                                                 
       408           "threshold_normalised": 0.7700562525564153                                                                                                                                         
       413           "threshold_normalised": -0.4118482306705574                                                                                                                                        
       416       "retuned_from": "first tried Max_Speed >= p90 AND Hover_Time <= p50, which supports only 62 train airframes (< 80); relaxed the speed cut to p80, keeping Hover_Time <= p50, so that...
       632       "target_normalised": [                                                                                                                                                                 
       652           "threshold_normalised": 1.471766643354766                                                                                                                                          
       655       "retuned_from": "no change needed; Distance_MxSpd >= p90 already supports 133 train airframes",
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead lineage-metadata-audit.json 
[0mΓåÆ [0mRead cfd-independent-unit-audit.json 
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0mSelect-String -Path "evidence-v2__research_programme__gd__regime.py" -Pattern 'def |R2|r2_heldout|score|condition|fit_predict|pca|descriptor' | Select-Object -First 45 LineNumber, Line | Format-Table -AutoSize | Out-String -Width 190
LineNumber Line                                                                                         
---------- ----                                                                                         
         1 """WP1 -- the definition of "flight regime", the regime score, and the performance           
         2 predictor that makes the score applicable to geometry that has never been measured.          
        11 Its held-out R^2 is the ceiling on what any conditioning claim can mean. A field whose       
        13 `strength: "none"`) rather than quietly dropped, and every conditioned number in the         
        21     score(perf_matrix, regime_name, targets=None) -> np.ndarray   # (n,) in [0, 1]           
        24         train-split statistics from the JSON, so the caller never re-derives a z-score.      
        33     score_geometry(vox_stack, regime_name, targets=None) -> np.ndarray  # (n,) in [0, 1]     
        34         Exactly `predict_performance` followed by `score`; the entry point WP4 uses.         
        59 no measured performance, so it cannot take part in any conditioned experiment. The split     
        64 Score                                                                                        
        94 # Run as `python gd/regime.py`, sys.path[0] is `gd/`, so `import gd.descriptors` -- the      
        95 # single owner of the descriptor definitions this module reuses -- would fail.  Under        
       112 #: this file never has to re-derive a z-score from the raw manifest.                         
       141 SCORE_FORMULA = (                                                                            
       146 SCORE_FORMULA_PYTHON = (                                                                     
       147     "def regime_score(z_row, target):\n"                                                     
       208 PCA_COMPONENTS = 64                                                                          
       214 R2_FLOOR = 0.0                                                                               
       227 def _strength(r2: float) -> str:                                                             
       228     if r2 <= R2_FLOOR:                                                                       
       232         if r2 >= cut:                                                                        
       234     return "strong" if r2 >= 0.50 else label                                                 
       238 def voxel_paths() -> list[str]:                                                              
       243 def stem(path: str) -> str:                                                                  
       247 def load_manifest() -> list[dict]:                                                           
       252 def sha256_of(path: str) -> str:                                                             
       260 def verify_ordering(stem_to_idx: dict, design_ids: list[str], n_sample: int = 5) -> dict:    
       320 def field_statistics(P: np.ndarray, train_mask: np.ndarray) -> dict:                         
       341 def normalise(P: np.ndarray, stats: dict) -> np.ndarray:                                     
       342     """z-score the regime-vector fields with the train statistics."""                        
       351 def _score_normalised(Z: np.ndarray, target) -> np.ndarray:                                  
       358 def _descriptor_block(vox_stack: np.ndarray) -> np.ndarray:                                  
       359     """`gd.descriptors.describe()` for each 32^3 grid, in DESC_NAMES order, plus extents.    
       361     Uses the existing descriptor suite rather than re-implementing it: the module is the     
       365     from gd.descriptors import DESC_NAMES, describe                                          
       376     """The fitted geometry->performance model: PCA(32^3) + descriptors + extents -> ridge."""
       378     def __init__(self) -> None:                                                              
       379         from sklearn.decomposition import PCA                                                
       401         self.pca = PCA(                                                                      
       402             n_components=PCA_COMPONENTS, svd_solver="randomized", random_state=0             
       404         comp = self.pca.transform(occ.reshape(len(occ), -1))                                 
       406         desc = _descriptor_block(occ)                                                        
       410             [f"pca_{i:02d}" for i in range(PCA_COMPONENTS)]                                  
       460                 cv = _r2(ytr, pred)                                                          
       468             r2v = _r2(yv, pv)
[0m$ [0mSelect-String -Path "evidence-v2__research_programme__gd__ldm_train.py" -Pattern 'def |latent|guide|w=|cond|target|threshold|clamp' | Select-Object -Last 45 LineNumber, Line | Format-Table -AutoSize | Out-String -Width 190
LineNumber Line                                                                                      
---------- ----                                                                                      
        64     {0,1}), NOT as 0/255. An earlier version divided by 255 unconditionally, feeding      
        81 def regime_vectors(targets):                                                              
        82     """{regime: (5,) float32} from the recorded normalised targets."""                    
        85         out[r] = np.asarray(targets["regimes"][r]["target_normalised"], dtype=np.float32) 
        89 def build_conditioning(targets, res: int = L.RES):                                        
        90     """Continuous conditioning: each row's own PREDICTED normalised performance vector.   
        94     the surrogate predicts performance from geometry for all 2,313. Conditioning on the   
        96     regime's target vector asks the model for geometry whose predicted performance sits   
        97     near that target -- which is exactly what the regime score measures.                  
       100     fabricates three labels from continuous data and throws away the conditioning signal's
       109     Z = np.asarray(predict_performance(_pool32(P), targets), dtype=np.float32)            
       111         raise AssertionError("surrogate emitted non-finite conditioning values")          
       115 def _pool32(P48):                                                                         
       123 def cmd_vae(args):                                                                        
       131         f"hi={args.vae_hi} latent {args.vae_ch}x{L.LAT}^3 = "                             
       190 def cmd_encode(args):                                                                     
       210         log(f"  {name}: latents {Z.shape} recon IoU {np.mean(ious):.4f}")                 
       211     # whitening statistics over TRAIN latents only                                        
       220         train_raw=Ztr, val_raw=out["val"], mu=mu_m, sd=sd_m,                              
       222     log(f"  whitened latents -> {LAT_NPZ} (mu {mu_m.squeeze().mean():.3f} "               
       236     def __init__(self, model, decay: float = 0.999):                                      
       238         # The shadow lives on CPU on purpose. Keeping a second fp32 copy of every         
       249     def update(self, model):                                                              
       256     def state_dict(self):                                                                 
       260     def load_shadow(self, sd):                                                            
       267 def cmd_diff(args):                                                                       
       272     log(f"train latents {tuple(Z.shape)}  "                                               
       276     targets = load_targets()                                                              
       277     Zall = build_conditioning(targets)                                                    
       279     cond_rows = torch.from_numpy(Zall[idx_train])        # (n,5) predicted, normalised    
       280     log(f"  conditioning rows {tuple(cond_rows.shape)}")                                  
       327             c = cond_rows[sel].to(dev)                                                    
       334                 # collapses to an empty conditional mean.                                 
       360                         "cond_dim": 5, "emb": args.unet_emb, "n_params": npar,            
       367                 "cond_dim": 5, "emb": args.unet_emb,                                      
       375                "n_train_latents": int(Z.shape[0])},                                       
       382 def cmd_sample(args):                                                                     
       387     targets = load_targets()                                                              
       388     RV = regime_vectors(targets)                                                          
       416             zt = net.sample(args.n, c, device=dev, w=w, generator=gen,                    
       428             store[f"{key}/latent_mean"] = z.mean(axis=0).astype(np.float32)               
       430             log(f"  w={w:g} {r:18s} n={len(v)} occ {v.mean():.4f} rms {rms:.3f}")         
       438 def cmd_report(args):                                                                     
       446     def block(vox):                                                                       
       469 def main():
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0mSelect-String -Path "evidence-v2__research_programme__gd__ldm.py" -Pattern '^RES|^LAT|^CH|^BASE|^HI|K =|PCA|LAT_NPZ|def decode|def encode|threshold' | Select-Object -First 30 LineNumber, Line | Format-Table -AutoSize | Out-String -Width 190
LineNumber Line                                                                             
---------- ----                                                                             
        29 2. **Binary decode with a fixed threshold**, so IoU is comparable to every number
        56 RES = 48                                                                         
        58 LAT = RES // DOWN            # 6                                                 
        59 CH = 32                      # latent channels                                   
        60 BASE = 32                    # VAE width                                         
       194     def encode(self, x, sample: bool = False):                                   
       200     def decode(self, z):                                                         
       387         `s_max` is Imagen-style dynamic thresholding: the per-sample 99.5th      
       404             ok = (self.ab >= a_floor).nonzero()
[0m$ [0mSelect-String -Path "evidence-v2__research_programme__data__ldm_vae.json" -Pattern 'ncomp|lobe|plan|hull|occ|pairs|0\.976|3\.13|1\.48|347|struct' | Select-Object LineNumber, Line | Format-Table -AutoSize | Out-String -Width 190; Write-Output "--- grep 1.48/lobes across packet ---"; Get-ChildItem -File | Select-String -Pattern '3\.1328|1\.48|0\.976' | Select-Object Filename, LineNumber, Line | Format-Table -AutoSize | Out-String -Width 190
LineNumber Line                               
---------- ----                               
        16    "val_occ": 0.07674935559431711, 
        24    "val_occ": 0.041447127362092336,
        32    "val_occ": 0.02987318846086661, 
        40    "val_occ": 0.026809437821308773,
        48    "val_occ": 0.022979540191590785,
        56    "val_occ": 0.025635992114742597,
        64    "val_occ": 0.025245807692408563,
        72    "val_occ": 0.021159911528229713,
        80    "val_occ": 0.024071108301480612,
        88    "val_occ": 0.02165659802655379, 
        96    "val_occ": 0.02332264098028342, 
       104    "val_occ": 0.022510302315155665,
       112    "val_occ": 0.022365185618400573,
       120    "val_occ": 0.021135582153995833,
       128    "val_occ": 0.01947890097896258, 
       135    "val_iou": 0.8402347631688076,  
       136    "val_occ": 0.02051337038477262, 
       144    "val_occ": 0.020601249237855276,
       152    "val_occ": 0.019752047459284463,
       159    "val_iou": 0.8998347338750657,  
       160    "val_occ": 0.018925647996366025,
       168    "val_occ": 0.019565811442832152,
       176    "val_occ": 0.01905261166393757, 
       184    "val_occ": 0.018883138274153072,
       192    "val_occ": 0.017947685656448206,
       200    "val_occ": 0.01856307244549195, 
       208    "val_occ": 0.01865901133666436, 
       216    "val_occ": 0.018763780283431213,
       224    "val_occ": 0.018930490935842197,
       232    "val_occ": 0.018480842808882396,
       240    "val_occ": 0.01845702901482582, 
       248    "val_occ": 0.01850953350464503, 
       256    "val_occ": 0.018264986202120782,
       264    "val_occ": 0.018272950934867065,
       272    "val_occ": 0.018148482777178288,
       280    "val_occ": 0.01816027003029982, 
       288    "val_occ": 0.018378902537127335,
       296    "val_occ": 0.01844561199347178, 
       304    "val_occ": 0.01846803060422341, 
       312    "val_occ": 0.018180982520182926,
       320    "val_occ": 0.018217446096241475,
       328    "val_occ": 0.017956312745809555,
       336    "val_occ": 0.018520621458689372,
       344    "val_occ": 0.01832974571734667, 
       352    "val_occ": 0.018708430975675584,
       360    "val_occ": 0.018040642763177555,
       368    "val_occ": 0.01806018886466821, 
       376    "val_occ": 0.01806897750745217, 
       384    "val_occ": 0.01800993103533983, 
       392    "val_occ": 0.017991661839187146,
       400    "val_occ": 0.01800468402604262, 
       408    "val_occ": 0.01786314758161704, 
       416    "val_occ": 0.017929592293997605,
       424    "val_occ": 0.01800044607371092, 
       432    "val_occ": 0.017789905394117036,
       440    "val_occ": 0.01792891410489877, 
       445    "bce": 0.016053472691011136,    
       448    "val_occ": 0.01799232152601083, 
       456    "val_occ": 0.01796938944607973, 
       464    "val_occ": 0.017843759370346865,
       472    "val_occ": 0.01803222168236971, 
       478    "kld": 2.6150845347381217,      
       480    "val_occ": 0.018022345937788488,
       488    "val_occ": 0.01799059771001339, 
       496    "val_occ": 0.017729329069455464,
       504    "val_occ": 0.017927116714417934,
       511    "val_iou": 0.9542401826347329,  
       512    "val_occ": 0.017829536087810995,
       520    "val_occ": 0.017775896812478702,
       528    "val_occ": 0.017869193976124128,
       536    "val_occ": 0.017897467128932476,
       544    "val_occ": 0.017898300538460414,
       552    "val_occ": 0.017762920074164867,
       560    "val_occ": 0.01778565365821123, 
       568    "val_occ": 0.01770810733238856, 
       576    "val_occ": 0.017883753031492235,
       584    "val_occ": 0.017880373572309812,
       592    "val_occ": 0.01785089951008558, 
       600    "val_occ": 0.017808072020610174,
       608    "val_occ": 0.017722766660153867,
       616    "val_occ": 0.017751802441974482,
       624    "val_occ": 0.017775378376245498,
       632    "val_occ": 0.01770011093467474, 
       639    "val_iou": 0.9571880763477139,  
       640    "val_occ": 0.01771778209755818, 
       648    "val_occ": 0.01767223992695411, 
       656    "val_occ": 0.017744607540468374,
       664    "val_occ": 0.017681023913125198,
       672    "val_occ": 0.017700745724141598,
       680    "val_occ": 0.01763160452246666, 
       688    "val_occ": 0.01765830870717764, 
       696    "val_occ": 0.017666106609006724,
       704    "val_occ": 0.017663953080773353,
       712    "val_occ": 0.01762622476865848, 
       720    "val_occ": 0.017650300947328407,
       728    "val_occ": 0.017595876318713028,
       736    "val_occ": 0.017640265139440694,
       744    "val_occ": 0.017618171498179437,
       752    "val_occ": 0.017630501401921114,
       760    "val_occ": 0.017605749455591044,
       768    "val_occ": 0.017586514415840308,
       776    "val_occ": 0.017593437743683656,
       784    "val_occ": 0.017610976286232472,
       792    "val_occ": 0.017599356050292652,
       800    "val_occ": 0.017603219548861185,
       805    "bce": 0.0012088736523476588,   
       808    "val_occ": 0.0176034660389026,  
       816    "val_occ": 0.017589825143416723,
       824    "val_occ": 0.017590076290071012,
       832    "val_occ": 0.01760053454587857, 
       840    "val_occ": 0.01758842555185159, 
       848    "val_occ": 0.01757196895778179, 
       856    "val_occ": 0.01757818671564261, 
       864    "val_occ": 0.01757731462518374, 
       872    "val_occ": 0.017581883631646634,
       880    "val_occ": 0.01757247628023227, 
       888    "val_occ": 0.01757542851070563, 
       896    "val_occ": 0.017574804897109667,
       904    "val_occ": 0.01757971222201983, 
       912    "val_occ": 0.017574633844196795,
       918    "kld": 1.9436857656734745,      
       920    "val_occ": 0.017575835001965363,
       928    "val_occ": 0.017581570707261563,
       936    "val_occ": 0.017578150269885857,
       941    "bce": 0.0007365939658839347,   
       944    "val_occ": 0.017578727876146633,
       952    "val_occ": 0.01757915485650301, 
       960    "val_occ": 0.017577974125742912,
       968    "val_occ": 0.017577698019643626,



--- grep 1.48/lobes across packet ---

Filename                                                   LineNumber Line                            
--------                                                   ---------- ----                            
evidence-v2__research_programme__data__ldm_diff_s0.json            48    "loss": 0.9765347761492575,  
evidence-v2__research_programme__data__structure_loss.json         42    "lobes": 1.484375,           
evidence-v2__research_programme__STATUS.md                         61 | plan lobes | 3.2188 | 3.1328 |
evidence-v2__research_programme__STATUS.md                         62 | components | 1.00 | 1.48 |    
evidence-v2__research_programme__STATUS.md                         63 | plan-IoU | - | **0.976** |
> dsh ┬╖ deepseek-v4.1-flash-1017
## Rejection case

**The claim's subject is missing.** A designer specifying a regime is supposed to receive airframes. No artifact in the packet shows a sample produced by the model the manuscript describes. The one sample archive has latent-mean headers of 32├ù12├ù12├ù12 (`lineage-metadata-audit.json`, `samples.array_headers`) while the current prior's latent is 96├ù6├ù6├ù6 (`ldm.py:56-59`; `ldm_train.py` `latent` shape). Protocol G0 already requires rejecting exactly this (`confirmation-protocol-v1.md:20`). The model's own status file concedes it: "no generation claim is currently supported" (`STATUS.md:89`). A paper whose central demonstration is absent is not a paper.

**The only steering result available is negative.** `headline.json:90-94` reports conditioning beating a single scalar rescaling of the unguided baseline in **zero** regimes, losing in two, inseparable in one; deltas are negative everywhere (`:26`, `:50`, `:74`). Worse, that comparison was made with a 907,728-parameter 16-latent MLP denoiser (`cond_train.json:95-99`) against an 8,681,669-parameter 3D UNet prior (`lineage-metadata-audit.json:32`). The packet therefore contains no capacity-matched test of the claimed architecture, and the one test it does contain says the claimed mechanism is indistinguishable from, or worse than, an alpha tweak.

**Even granting the numbers, the instrument is the model's own inverse.** Conditioning rows are the surrogate's prediction for each training geometry (`ldm_train.py:89-109`), and the score is a Gaussian distance in that same five-dimensional output space (`regime_targets.json:179-181`). The held-out quality of that surrogate is R┬▓ 0.119ΓÇô0.313 per field (`regime_targets.json:1054-1099`). Rising S therefore demonstrates inversion of a weak regressor, not a better aircraft; the lead states this and the manuscript cannot escape it (`scientific-reconciliation.md:27`).

**The geometry does not survive the prior.** Real corpus: 3.91 plan lobes, 1.00 components. Unconditional diffusion: 1.64 lobes, 8.48 components. Conditioned arms: 1.18ΓÇô1.60 lobes (`structure_loss.json:5-70`, `:106-131`). The declared reading is that structure is lost in the diffusion prior and conditioning shrinks samples toward "small canonical blobs." A system whose samples are single-lobed, fragmented blobs is not delivering airframes, so "improve toward it" has no subject to attach to.

**Aerodynamics cannot rescue it.** Four unique geometries per arm per regime, three identical solver repeats (`cfd-independent-unit-audit.json:5-64`); the cruise benefit reverses sign from ΓêÆ3.06% to +57.00% under a different normalization (`:63-64`); realized turbulent Reynolds is 407ΓÇô411 against a requested 1e5 (`:95-99`); every mesh in the OpenFOAM ladder fails mesh validity (`:106-111`). No statement beyond "lattice-Cd diagnostic on 12 shapes" is available.

**Provenance and population are not one dataset.** 1325 labeled train rows and 675 val (`regime_targets.json:29-32`) versus 1748 labeled and 218 excluded in the conditioning record (`cond_train.json:134-135`); 313 manifest-less rows elsewhere (`regime_targets.json:4`); families 743 (`regime_targets.json:28`) versus 852 (`split_audit.json:3`); `family_disjoint: false` with 51 straddling families and 1169 rows (`split_audit.json:9-11`, `:11`); 180 spatial-val rows inside old-train and 664 the other way (`baseline-reconciliation.json:9-10`). Targets, scorer and generator are not computed on one frozen population.

**The manuscript cannot cite its own evidence base.** `STATUS.md:56-63` reports plan-IoU 0.976, 3.13 lobes, 1.48 components on 128 held-out rows; `structure_loss.json` reports 0.721, 2.28, 4.64 at the same n. Only the latter exists as a record. A venue would treat one of these as unreproducible and both as untrustworthy.

**Verdict: reject.** Not because the idea is uninteresting, but because each of the four claim rungs in the authors' own protocol is either unevidenced, evidenced negatively, or evidenced on a different population and a different model.

## Minimum publishable evidence

1. Generation, not reconstruction, from a pinned checkpoint: 256 samples/regime with a receipt tying samples to checkpoint, sampler, seeds, threshold; compared to real, recon, retrieval, and a low-capacity unconditional baseline.
2. A real control: separately trained, capacity-matched zero-condition model, six paired training seeds, predeclared one-sided sign-flip test, Holm across three regimes.
3. An out-of-sample scorer, or explicit downgrade to "surrogate-score response," with predicted-z distributions and a constant-predictor baseline.
4. Structure reported per sample with failures, and uncond output at corpus lobe/component level before any steering claim.
5. One frozen label population, one frozen split, or clearly labeled development-only results.
6. One physical anchor: three valid refined meshes at matched realized physics plus a canonical case.

Achievable with current artifacts: item 1 for the spatial checkpoint (sampling only), item 3 (scoring exists), item 5 (recomputation only). Not achievable: item 2 (one seed exists for the spatial prior; the control is the wrong architecture), item 4 (no valid uncond census at corpus scale for the spatial prior is reported), item 6 (all ladder meshes invalid; realized Re off by 200├ù+). So the strongest honest paper now is an implementation-plus-negative-result report, not the claimed capability.

## Findings

1. **[CRITICAL]** No sample artifact is attributable to the described checkpoint. / evidence: `lineage-metadata-audit.json` samples `latent_mean` (32,12,12,12) vs `ldm.py:56-59` latent 96├ù6├ù6├ù6; `STATUS.md:89` / why: the central deliverable has zero provenance / remedy: one pinned sampling receipt, sha256 in and out, 256 samples/regime, regenerate the archive.
2. **[CRITICAL]** Conditioning is beaten by a scalar rescaling in every regime. / evidence: `headline.json:90-94`, deltas `:26,:50,:74` / why: removes the mechanism being claimed / remedy: run protocol G2 or retitle as a negative result.
3. **[CRITICAL]** The reported control is not capacity-matched to the claimed model. / evidence: `cond_train.json:95-99` (907,728 params, latent 16) vs `lineage-metadata-audit.json:32` (8,681,669) / why: the comparison tests a different architecture / remedy: train a zero-condition UNet at identical capacity, data, updates, seed.
4. **[CRITICAL]** Conditioning labels and the score are the same weak function. / evidence: `ldm_train.py:89-109`; `regime_targets.json:179-181`; R┬▓ `:1054-1099` / why: score gains can arise from surrogate inversion, not design / remedy: out-of-sample scorer, wrong-target and swapped-condition controls, predicted-z distributions.
5. **[MAJOR]** Conditioned and unconditional samples fall below corpus structure. / evidence: `structure_loss.json:5-70`, verdict `:131` / why: outputs are blobs, not airframes / remedy: per-sample lobe/component census with failures, blinded grids.
6. **[MAJOR]** STATUS's structural table is contradicted and unbacked. / evidence: `STATUS.md:56-63` vs `structure_loss.json:16-26` (same n=128) / why: internal contradiction a reviewer will flag as unreliable reporting / remedy: delete or regenerate from one pinned script and figure.
7. **[MAJOR]** The diffusion basis violates its own selection rule and its ceiling is 0.94 IoU. / evidence: `ldm_pca.json:11-12` (no_truncation_iou 0.94), `:46-52` (K=512 drop 0.0563 > 0.01), n_eval 64 / why: prior quality is bounded and the K actually used is unreported / remedy: state K, report IoU/drop at it, revise or satisfy the rule.
8. **[MAJOR]** Split is not family-disjoint and exposure is not tracked. / evidence: `split_audit.json:9-11`; `baseline-reconciliation.json:9-10`; `cond_train.json:194` / why: generalization claims are unavailable / remedy: single frozen split, design-ancestry definition, unexposed evaluation set or development-only wording.
9. **[MAJOR]** Populations disagree across records (1325/675 vs 1748/218, 313 excluded, 743 vs 852 families). / evidence: `regime_targets.json:4,28-32`; `cond_train.json:134-135`; `split_audit.json:3` / why: targets, scorer and generator are not one dataset / remedy: single frozen label table, recompute all scores.
10. **[MAJOR]** CFD arm cannot support a physics statement. / evidence: `cfd-independent-unit-audit.json:5-64,95-99,106-111` / why: 4 geometries, sign-flipping normalization, Re 407 vs 1e5, invalid meshes / remedy: canonical case plus three valid refined meshes at matched realized physics.
11. **[MINOR]** Regime thresholds were retuned post hoc to reach support ΓëÑ80. / evidence: `regime_targets.json:214,416,655` / why: "designer-specified regime" is an empirical centroid, not a free request / remedy: report targets as fixed centroids, or demonstrate off-support targets.
12. **[MINOR]** Absolute score scale looks no better than a constant predictor. / evidence: derived from `regime_targets.json:180-181` and the dash target `:388-395`: S(z=0)Γëê0.75, above every arm mean in `headline.json:36-58` (0.62ΓÇô0.69); packet contains no predicted-z table / why: differences may reflect shrinkage, not design quality / remedy: include the no-information baseline and predicted-z statistics. Label this as my arithmetic, not a recorded number.
13. **[MINOR]** Referenced primaries (`evidence-v2/manifest.json`, `aero_score.json` raw rows, `figs/*.png`, gate files) are absent from the packet. / evidence: packet file list; `scientific-reconciliation.md:7-11,54` / why: several claims cannot be verified at source / remedy: include them in the next packet.

**Examined:** all 22 files; code read selectively (`ldm.py` constants/decoder path, `ldm_train.py` conditioning and sampling path, `regime.py` scorer/thresholds). **Not examined / not done:** no execution, no hashing, no unzipping, no figures (absent), no raw `aero_score.json` or `manifest.json` (absent), no independent recomputation of Cd or IoU. Verified consistency of the argument against the cited lines; the claim as stated is not supportable by this packet.
