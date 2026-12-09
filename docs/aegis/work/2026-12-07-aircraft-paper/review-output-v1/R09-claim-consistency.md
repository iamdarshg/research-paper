[0m
> dsh ┬╖ deepseek-v4.1-flash-1017
I'll start by inventorying the packet directory, then read the six specified files.
[0mΓ£▒ [0mGlob "**/*" [90m23 matches[0m
[0m$ [0mGet-ChildItem -Force | Select-Object Mode,Length,Name | Format-Table -AutoSize
Mode   Length Name                                                        
----   ------ ----                                                        
-a----   2728 baseline-reconciliation.json                                
-a----   3961 cfd-independent-unit-audit.json                             
-a----  12098 confirmation-protocol-v1.md                                 
-a----   4327 evidence-v2__research_programme__data__cond_eval.json       
-a----   5835 evidence-v2__research_programme__data__cond_train.json      
-a----   2372 evidence-v2__research_programme__data__headline.json        
-a----  46261 evidence-v2__research_programme__data__ldm_diff_s0.json     
-a----   1006 evidence-v2__research_programme__data__ldm_pca.json         
-a----  21673 evidence-v2__research_programme__data__ldm_vae.json         
-a----   1056 evidence-v2__research_programme__data__regime_confusion.json
-a----  34294 evidence-v2__research_programme__data__regime_targets.json  
-a----    492 evidence-v2__research_programme__data__split_audit.json     
-a----   4270 evidence-v2__research_programme__data__structure_loss.json  
-a----  22617 evidence-v2__research_programme__gd__ldm.py                 
-a----  22132 evidence-v2__research_programme__gd__ldm_train.py           
-a----  38191 evidence-v2__research_programme__gd__regime.py              
-a----  25069 evidence-v2__research_programme__gd__stage_a.py             
-a----  13312 evidence-v2__research_programme__gd__structure_loss.py      
-a----   4296 evidence-v2__research_programme__STATUS.md                  
-a----   3985 LANES.md                                                    
-a----   5945 lineage-metadata-audit.json                                 
-a----   1601 manifest-label-census.json                                  
-a----  11682 scientific-reconciliation.md
> dsh ┬╖ deepseek-v4.1-flash-1017
TOOL read scientific-reconciliation.md ΓåÆ primary claim document
[0mΓåÆ [0mRead scientific-reconciliation.md 
[0mΓåÆ [0mRead evidence-v2__research_programme__STATUS.md 
> dsh ┬╖ deepseek-v4.1-flash-1017
TOOL read cond_eval.json, headline.json, structure_loss.json, manifest-label-census.json ΓåÆ
[0mΓåÆ [0mRead evidence-v2__research_programme__data__cond_eval.json 
[0mΓåÆ [0mRead evidence-v2__research_programme__data__headline.json 
> dsh ┬╖ deepseek-v4.1-flash-1017
TOOL read structure_loss.json, manifest-label-census.json ΓåÆ next records
[0mΓåÆ [0mRead evidence-v2__research_programme__data__structure_loss.json 
[0mΓåÆ [0mRead manifest-label-census.json 
> dsh ┬╖ deepseek-v4.1-flash-1017
TOOL read confirmation-protocol-v1.md ΓåÆ the prospective gate document
[0mΓåÆ [0mRead confirmation-protocol-v1.md 
> dsh ┬╖ deepseek-v4.1-flash-1017
TOOL read split_audit, baseline-reconciliation, cfd-independent-unit-audit, LANES.md ΓåÆ denominator cross-checks
[0mΓåÆ [0mRead baseline-reconciliation.json 
[0mΓåÆ [0mRead evidence-v2__research_programme__data__split_audit.json 
> dsh ┬╖ deepseek-v4.1-flash-1017
TOOL read cfd-independent-unit-audit.json ΓåÆ verify the ┬▒Cd table's provenance
[0mΓåÆ [0mRead cfd-independent-unit-audit.json 
> dsh ┬╖ deepseek-v4.1-flash-1017
TOOL grep regime_targets for the n=675 denominator and ldm_vae params ΓåÆ
[0m$ [0mSelect-String -Path 'evidence-v2__research_programme__data__regime_targets.json' -Pattern 'n_|r2|R2|rows|val|0\.28|0\.31|675|852' | Select-Object -First 40 | ForEach-Object { "$($_.LineNumber): $($_.Line.Trim())" }
2: "n_manifest": 2000,
3: "n_voxels": 2313,
4: "n_without_manifest": 313,
6: "design_11709",
7: "design_13145",
8: "design_13451",
9: "design_15206",
10: "design_15268",
11: "design_15356",
12: "design_15518",
13: "design_16450",
14: "design_17030",
15: "design_17909",
16: "design_18054",
17: "design_18178",
18: "design_18225",
19: "design_18464",
20: "design_18480",
21: "design_18523",
22: "design_1854",
23: "design_18547",
24: "design_18642",
25: "design_18756"
28: "split_source": "research_programme/data/split_train.npy + split_val.npy (family-disjoint over 743 families; indices into the 2313-row voxel ordering above). All statistics are computed on split indices INTERSECTED with manifest-present rows, so no statistic is taken from a val airframe and none from a manifest-less voxel.",
29: "n_train_all": 1482,
30: "n_train_with_manifest": 1325,
31: "n_val_all": 831,
32: "n_val_with_manifest": 675,
34: "n_train_all": 1482,
35: "n_train_with_manifest": 1325,
36: "n_train_manifest_less_excluded": 157,
37: "n_val_all": 831,
38: "n_val_with_manifest": 675,
39: "n_val_manifest_less_excluded": 156,
40: "n_corpus_rows_covered_by_split": 2313
47: "n_train": 1325,
48: "min_train": 0.126990229,
55: "n_train": 1325,
56: "min_train": 0.126990229,
63: "n_train": 1325,
[0m$ [0mGet-Content 'evidence-v2__research_programme__data__ldm_vae.json' -Raw | Select-Object -First 1; Write-Output '---PCA---'; Get-Content 'evidence-v2__research_programme__data__ldm_pca.json' -Raw; Write-Output '---CONFUSION---'; Get-Content 'evidence-v2__research_programme__data__regime_confusion.json' -Raw
{
 "stage": "vae",
 "best_val_iou": 0.9579294545506194,
 "n_params": 7029473,
 "epochs": 120,
 "bs": 24,
 "lr": 0.0006,
 "beta": 1e-05,
 "pos_weight": 20.0,
 "history": [
  {
   "epoch": 1,
   "bce": 1.6119977264869503,
   "kld": 0.11677040064298524,
   "val_iou": 0.20716017639259096,
   "val_occ": 0.07674935559431711,
   "sec": 54.9
  },
  {
   "epoch": 2,
   "bce": 1.0320444157937678,
   "kld": 0.10771570854434152,
   "val_iou": 0.3843721660224436,
   "val_occ": 0.041447127362092336,
   "sec": 48.9
  },
  {
   "epoch": 3,
   "bce": 0.6102165521644964,
   "kld": 0.10424586885222574,
   "val_iou": 0.5068996464484706,
   "val_occ": 0.02987318846086661,
   "sec": 49.1
  },
  {
   "epoch": 4,
   "bce": 0.4968992755180452,
   "kld": 0.1314533337405542,
   "val_iou": 0.5813894873909029,
   "val_occ": 0.026809437821308773,
   "sec": 49.3
  },
  {
   "epoch": 5,
   "bce": 0.4219214007621858,
   "kld": 0.16148976472819723,
   "val_iou": 0.5130980493613554,
   "val_occ": 0.022979540191590785,
   "sec": 49.2
  },
  {
   "epoch": 6,
   "bce": 0.37737839723505623,
   "kld": 0.21745471910732547,
   "val_iou": 0.6351172119293158,
   "val_occ": 0.025635992114742597,
   "sec": 49.5
  },
  {
   "epoch": 7,
   "bce": 0.3488790610941445,
   "kld": 0.28349526335553427,
   "val_iou": 0.5956612762697149,
   "val_occ": 0.025245807692408563,
   "sec": 49.1
  },
  {
   "epoch": 8,
   "bce": 0.3224206141582349,
   "kld": 0.406152094646198,
   "val_iou": 0.7090696602286798,
   "val_occ": 0.021159911528229713,
   "sec": 49.9
  },
  {
   "epoch": 9,
   "bce": 0.27572257126249916,
   "kld": 0.5345841377246671,
   "val_iou": 0.7059856678979197,
   "val_occ": 0.024071108301480612,
   "sec": 49.6
  },
  {
   "epoch": 10,
   "bce": 0.2600458184393441,
   "kld": 0.6940626625607653,
   "val_iou": 0.758501132901876,
   "val_occ": 0.02165659802655379,
   "sec": 49.7
  },
  {
   "epoch": 11,
   "bce": 0.23088536429695966,
   "kld": 0.8478268166867698,
   "val_iou": 0.7428705507637101,
   "val_occ": 0.02332264098028342,
   "sec": 49.9
  },
  {
   "epoch": 12,
   "bce": 0.1986957534057338,
   "kld": 1.0111401102891782,
   "val_iou": 0.7694317115315099,
   "val_occ": 0.022510302315155665,
   "sec": 49.5
  },
  {
   "epoch": 13,
   "bce": 0.18515789036343738,
   "kld": 1.1319857922995962,
   "val_iou": 0.768328360161108,
   "val_occ": 0.022365185618400573,
   "sec": 52.2
  },
  {
   "epoch": 14,
   "bce": 0.1668301918884603,
   "kld": 1.3548101317591783,
   "val_iou": 0.8059284371841882,
   "val_occ": 0.021135582153995833,
   "sec": 49.3
  },
  {
   "epoch": 15,
   "bce": 0.14922508860870107,
   "kld": 1.506952736435867,
   "val_iou": 0.8514976056577149,
   "val_occ": 0.01947890097896258,
   "sec": 49.3
  },
  {
   "epoch": 16,
   "bce": 0.1252793141799729,
   "kld": 1.5595478866158463,
   "val_iou": 0.8402347631688076,
   "val_occ": 0.02051337038477262,
   "sec": 49.4
  },
  {
   "epoch": 17,
   "bce": 0.10675505948502843,
   "kld": 1.5991897132338546,
   "val_iou": 0.8461995399650991,
   "val_occ": 0.020601249237855276,
   "sec": 49.3
  },
  {
   "epoch": 18,
   "bce": 0.10736531446256288,
   "kld": 1.7835963150350058,
   "val_iou": 0.8673532287394279,
   "val_occ": 0.019752047459284463,
   "sec": 49.3
  },
  {
   "epoch": 19,
   "bce": 0.09057455228232755,
   "kld": 1.8005355160410812,
   "val_iou": 0.8998347338750657,
   "val_occ": 0.018925647996366025,
   "sec": 49.3
  },
  {
   "epoch": 20,
   "bce": 0.08057497850641972,
   "kld": 1.735120489829924,
   "val_iou": 0.8894097585155916,
   "val_occ": 0.019565811442832152,
   "sec": 49.1
  },
  {
   "epoch": 21,
   "bce": 0.07715004818832003,
   "kld": 1.8167112469673157,
   "val_iou": 0.9020898561999846,
   "val_occ": 0.01905261166393757,
   "sec": 52.2
  },
  {
   "epoch": 22,
   "bce": 0.07402024231851101,
   "kld": 1.8923129482967098,
   "val_iou": 0.9102024721137385,
   "val_occ": 0.018883138274153072,
   "sec": 50.3
  },
  {
   "epoch": 23,
   "bce": 0.06623069474064722,
   "kld": 1.8898265463549917,
   "val_iou": 0.915260100227268,
   "val_occ": 0.017947685656448206,
   "sec": 49.3
  },
  {
   "epoch": 24,
   "bce": 0.062349655188438366,
   "kld": 1.8958101388884754,
   "val_iou": 0.9238009045721818,
   "val_occ": 0.01856307244549195,
   "sec": 49.3
  },
  {
   "epoch": 25,
   "bce": 0.06075458028694478,
   "kld": 1.9564298289578135,
   "val_iou": 0.918074027605634,
   "val_occ": 0.01865901133666436,
   "sec": 49.3
  },
  {
   "epoch": 26,
   "bce": 0.05378382135091758,
   "kld": 1.9324686527252197,
   "val_iou": 0.9182730523241356,
   "val_occ": 0.018763780283431213,
   "sec": 49.2
  },
  {
   "epoch": 27,
   "bce": 0.06732404245654257,
   "kld": 2.1234433520130995,
   "val_iou": 0.8898765151026613,
   "val_occ": 0.018930490935842197,
   "sec": 49.3
  },
  {
   "epoch": 28,
   "bce": 0.05726400422068631,
   "kld": 2.326013188536574,
   "val_iou": 0.9253114728144335,
   "val_occ": 0.018480842808882396,
   "sec": 51.1
  },
  {
   "epoch": 29,
   "bce": 0.04574461821920988,
   "kld": 2.1833677742539384,
   "val_iou": 0.9312163354340479,
   "val_occ": 0.01845702901482582,
   "sec": 49.4
  },
  {
   "epoch": 30,
   "bce": 0.04479624976108714,
   "kld": 2.1617825554638372,
   "val_iou": 0.9303712676512749,
   "val_occ": 0.01850953350464503,
   "sec": 49.4
  },
  {
   "epoch": 31,
   "bce": 0.04184472867537562,
   "kld": 2.1512146374074423,
   "val_iou": 0.9350671136070053,
   "val_occ": 0.018264986202120782,
   "sec": 49.3
  },
  {
   "epoch": 32,
   "bce": 0.039621843297670524,
   "kld": 2.157394625791689,
   "val_iou": 0.9360049569641136,
   "val_occ": 0.018272950934867065,
   "sec": 49.3
  },
  {
   "epoch": 33,
   "bce": 0.039386615066266645,
   "kld": 2.157309181806518,
   "val_iou": 0.9331813099061378,
   "val_occ": 0.018148482777178288,
   "sec": 49.6
  },
  {
   "epoch": 34,
   "bce": 0.051330575855766856,
   "kld": 2.498492005394726,
   "val_iou": 0.9386614940695529,
   "val_occ": 0.01816027003029982,
   "sec": 49.7
  },
  {
   "epoch": 35,
   "bce": 0.034645859515521585,
   "kld": 2.3922252669567015,
   "val_iou": 0.937836242512255,
   "val_occ": 0.018378902537127335,
   "sec": 49.2
  },
  {
   "epoch": 36,
   "bce": 0.03531639854900721,
   "kld": 2.3412775528140184,
   "val_iou": 0.9329266525826468,
   "val_occ": 0.01844561199347178,
   "sec": 49.3
  },
  {
   "epoch": 37,
   "bce": 0.03464066718773144,
   "kld": 2.4061544842836335,
   "val_iou": 0.9356747068657999,
   "val_occ": 0.01846803060422341,
   "sec": 49.4
  },
  {
   "epoch": 38,
   "bce": 0.03221987399113614,
   "kld": 2.4031706975727545,
   "val_iou": 0.9428796010676996,
   "val_occ": 0.018180982520182926,
   "sec": 49.6
  },
  {
   "epoch": 39,
   "bce": 0.03003569851379569,
   "kld": 2.388043256794534,
   "val_iou": 0.942685327028335,
   "val_occ": 0.018217446096241475,
   "sec": 49.6
  },
  {
   "epoch": 40,
   "bce": 0.028426649821240726,
   "kld": 2.3824162294224993,
   "val_iou": 0.9435510022152398,
   "val_occ": 0.017956312745809555,
   "sec": 49.2
  },
  {
   "epoch": 41,
   "bce": 0.02820474629449408,
   "kld": 2.3997870829047225,
   "val_iou": 0.9356029093780848,
   "val_occ": 0.018520621458689372,
   "sec": 49.2
  },
  {
   "epoch": 42,
   "bce": 0.02963416943917187,
   "kld": 2.4313666471620885,
   "val_iou": 0.9427964158291775,
   "val_occ": 0.01832974571734667,
   "sec": 49.5
  },
  {
   "epoch": 43,
   "bce": 0.027448175088843195,
   "kld": 2.4412866888976676,
   "val_iou": 0.9231898686727804,
   "val_occ": 0.018708430975675584,
   "sec": 50.0
  },
  {
   "epoch": 44,
   "bce": 0.041481570658705585,
   "kld": 2.943723794890613,
   "val_iou": 0.9470081690065455,
   "val_occ": 0.018040642763177555,
   "sec": 49.7
  },
  {
   "epoch": 45,
   "bce": 0.024856042207741156,
   "kld": 2.6995759330144744,
   "val_iou": 0.9487339959020917,
   "val_occ": 0.01806018886466821,
   "sec": 49.3
  },
  {
   "epoch": 46,
   "bce": 0.021323643056902944,
   "kld": 2.631218290910488,
   "val_iou": 0.9494854910916485,
   "val_occ": 0.01806897750745217,
   "sec": 50.1
  },
  {
   "epoch": 47,
   "bce": 0.020284456382619172,
   "kld": 2.5544250738330003,
   "val_iou": 0.9491857649269984,
   "val_occ": 0.01800993103533983,
   "sec": 49.4
  },
  {
   "epoch": 48,
   "bce": 0.020321651305094723,
   "kld": 2.512808285108427,
   "val_iou": 0.9488080539002542,
   "val_occ": 0.017991661839187146,
   "sec": 49.5
  },
  {
   "epoch": 49,
   "bce": 0.020077036284818883,
   "kld": 2.532526179057796,
   "val_iou": 0.9496237264586457,
   "val_occ": 0.01800468402604262,
   "sec": 49.2
  },
  {
   "epoch": 50,
   "bce": 0.01988906811968219,
   "kld": 2.5285333627607764,
   "val_iou": 0.9501120137206416,
   "val_occ": 0.01786314758161704,
   "sec": 49.2
  },
  {
   "epoch": 51,
   "bce": 0.01928546078639423,
   "kld": 2.533189130992424,
   "val_iou": 0.9505651734060788,
   "val_occ": 0.017929592293997605,
   "sec": 49.3
  },
  {
   "epoch": 52,
   "bce": 0.02430299149326435,
   "kld": 2.6588607706674714,
   "val_iou": 0.9501720845527539,
   "val_occ": 0.01800044607371092,
   "sec": 49.6
  },
  {
   "epoch": 53,
   "bce": 0.018312396901864106,
   "kld": 2.656998424995236,
   "val_iou": 0.9510079642881234,
   "val_occ": 0.017789905394117036,
   "sec": 49.3
  },
  {
   "epoch": 54,
   "bce": 0.016373235084934205,
   "kld": 2.620054064727411,
   "val_iou": 0.9527531360686684,
   "val_occ": 0.01792891410489877,
   "sec": 49.3
  },
  {
   "epoch": 55,
   "bce": 0.016053472691011136,
   "kld": 2.6036299786916595,
   "val_iou": 0.9517260863732879,
   "val_occ": 0.01799232152601083,
   "sec": 49.1
  },
  {
   "epoch": 56,
   "bce": 0.015240082755775713,
   "kld": 2.5878632446614707,
   "val_iou": 0.9516808873294753,
   "val_occ": 0.01796938944607973,
   "sec": 49.2
  },
  {
   "epoch": 57,
   "bce": 0.014957710260116473,
   "kld": 2.6120985804534538,
   "val_iou": 0.9507196983617733,
   "val_occ": 0.017843759370346865,
   "sec": 49.3
  },
  {
   "epoch": 58,
   "bce": 0.015469849745674832,
   "kld": 2.622606379229848,
   "val_iou": 0.9511931835746216,
   "val_occ": 0.01803222168236971,
   "sec": 49.4
  },
  {
   "epoch": 59,
   "bce": 0.014565576549346855,
   "kld": 2.6150845347381217,
   "val_iou": 0.952641681223163,
   "val_occ": 0.018022345937788488,
   "sec": 49.3
  },
  {
   "epoch": 60,
   "bce": 0.016106862449882235,
   "kld": 2.6209358296743255,
   "val_iou": 0.9516234289672257,
   "val_occ": 0.01799059771001339,
   "sec": 49.3
  },
  {
   "epoch": 61,
   "bce": 0.014061538718368223,
   "kld": 2.6394691670813213,
   "val_iou": 0.9519121945763184,
   "val_occ": 0.017729329069455464,
   "sec": 49.3
  },
  {
   "epoch": 62,
   "bce": 0.01709514228263643,
   "kld": 2.6931865796810244,
   "val_iou": 0.9534305797873726,
   "val_occ": 0.017927116714417934,
   "sec": 49.4
  },
  {
   "epoch": 63,
   "bce": 0.01236101180860182,
   "kld": 2.6740425999571635,
   "val_iou": 0.9542401826347329,
   "val_occ": 0.017829536087810995,
   "sec": 49.4
  },
  {
   "epoch": 64,
   "bce": 0.010906729398567865,
   "kld": 2.6657069950568966,
   "val_iou": 0.9556239967043874,
   "val_occ": 0.017775896812478702,
   "sec": 49.7
  },
  {
   "epoch": 65,
   "bce": 0.01020741067463305,
   "kld": 2.650723274161176,
   "val_iou": 0.9555730661672542,
   "val_occ": 0.017869193976124128,
   "sec": 49.5
  },
  {
   "epoch": 66,
   "bce": 0.0097936833129696,
   "kld": 2.6124857373353914,
   "val_iou": 0.9548928457653144,
   "val_occ": 0.017897467128932476,
   "sec": 49.4
  },
  {
   "epoch": 67,
   "bce": 0.009166299916304103,
   "kld": 2.5940744527956334,
   "val_iou": 0.9551140702079971,
   "val_occ": 0.017898300538460414,
   "sec": 49.4
  },
  {
   "epoch": 68,
   "bce": 0.009468819872226293,
   "kld": 2.5865154353583732,
   "val_iou": 0.9554205182993446,
   "val_occ": 0.017762920074164867,
   "sec": 49.5
  },
  {
   "epoch": 69,
   "bce": 0.009322358993813396,
   "kld": 2.5763734637237174,
   "val_iou": 0.9556385879901369,
   "val_occ": 0.01778565365821123,
   "sec": 49.9
  },
  {
   "epoch": 70,
   "bce": 0.008613098037951603,
   "kld": 2.5536452037532156,
   "val_iou": 0.9556477976807256,
   "val_occ": 0.01770810733238856,
   "sec": 49.7
  },
  {
   "epoch": 71,
   "bce": 0.007716050178448602,
   "kld": 2.5475528821712587,
   "val_iou": 0.9555921642168798,
   "val_occ": 0.017883753031492235,
   "sec": 51.9
  },
  {
   "epoch": 72,
   "bce": 0.007567029778573026,
   "kld": 2.539267237593488,
   "val_iou": 0.956483013691751,
   "val_occ": 0.017880373572309812,
   "sec": 52.4
  },
  {
   "epoch": 73,
   "bce": 0.007306992666932141,
   "kld": 2.5258536309730717,
   "val_iou": 0.9568550267205802,
   "val_occ": 0.01785089951008558,
   "sec": 50.3
  },
  {
   "epoch": 74,
   "bce": 0.006913990759086318,
   "kld": 2.5156797577695147,
   "val_iou": 0.9566206308538013,
   "val_occ": 0.017808072020610174,
   "sec": 49.7
  },
  {
   "epoch": 75,
   "bce": 0.0065482017504641925,
   "kld": 2.51371357208345,
   "val_iou": 0.9562162523310879,
   "val_occ": 0.017722766660153867,
   "sec": 49.3
  },
  {
   "epoch": 76,
   "bce": 0.005997986299917102,
   "kld": 2.492354643054125,
   "val_iou": 0.9571905831782206,
   "val_occ": 0.017751802441974482,
   "sec": 49.3
  },
  {
   "epoch": 77,
   "bce": 0.005649178635283578,
   "kld": 2.4821072497018952,
   "val_iou": 0.9573693335571619,
   "val_occ": 0.017775378376245498,
   "sec": 49.2
  },
  {
   "epoch": 78,
   "bce": 0.005213653075327052,
   "kld": 2.469310208064754,
   "val_iou": 0.9573765644422526,
   "val_occ": 0.01770011093467474,
   "sec": 49.6
  },
  {
   "epoch": 79,
   "bce": 0.0047785917910315645,
   "kld": 2.438499654211649,
   "val_iou": 0.9571880763477139,
   "val_occ": 0.01771778209755818,
   "sec": 50.2
  },
  {
   "epoch": 80,
   "bce": 0.004658557051542874,
   "kld": 2.4204050186203747,
   "val_iou": 0.9576319162371523,
   "val_occ": 0.01767223992695411,
   "sec": 51.2
  },
  {
   "epoch": 81,
   "bce": 0.004294320966525957,
   "kld": 2.3921999320751284,
   "val_iou": 0.9571051271229725,
   "val_occ": 0.017744607540468374,
   "sec": 50.6
  },
  {
   "epoch": 82,
   "bce": 0.004211981352077934,
   "kld": 2.3886878068854167,
   "val_iou": 0.9572052691099623,
   "val_occ": 0.017681023913125198,
   "sec": 51.9
  },
  {
   "epoch": 83,
   "bce": 0.003910448774127517,
   "kld": 2.379890088627978,
   "val_iou": 0.9572828016981955,
   "val_occ": 0.017700745724141598,
   "sec": 52.2
  },
  {
   "epoch": 84,
   "bce": 0.0036801257307027897,
   "kld": 2.3465183595331705,
   "val_iou": 0.9571866463515531,
   "val_occ": 0.01763160452246666,
   "sec": 52.2
  },
  {
   "epoch": 85,
   "bce": 0.003281831830774048,
   "kld": 2.329415622280865,
   "val_iou": 0.9579294545506194,
   "val_occ": 0.01765830870717764,
   "sec": 53.0
  },
  {
   "epoch": 86,
   "bce": 0.0029353462188027616,
   "kld": 2.3177809308214887,
   "val_iou": 0.957888559924079,
   "val_occ": 0.017666106609006724,
   "sec": 53.9
  },
  {
   "epoch": 87,
   "bce": 0.0026912074749039987,
   "kld": 2.2888007309378646,
   "val_iou": 0.9575805643449943,
   "val_occ": 0.017663953080773353,
   "sec": 51.6
  },
  {
   "epoch": 88,
   "bce": 0.002434561317275483,
   "kld": 2.263272220041694,
   "val_iou": 0.9574244558295874,
   "val_occ": 0.01762622476865848,
   "sec": 49.9
  },
  {
   "epoch": 89,
   "bce": 0.002241806493413339,
   "kld": 2.2397282109027956,
   "val_iou": 0.9577861890325629,
   "val_occ": 0.017650300947328407,
   "sec": 49.5
  },
  {
   "epoch": 90,
   "bce": 0.0021206740667566474,
   "kld": 2.216798147050346,
   "val_iou": 0.9573158654424574,
   "val_occ": 0.017595876318713028,
   "sec": 49.1
  },
  {
   "epoch": 91,
   "bce": 0.001973871979294572,
   "kld": 2.190100197384997,
   "val_iou": 0.957548711588472,
   "val_occ": 0.017640265139440694,
   "sec": 50.5
  },
  {
   "epoch": 92,
   "bce": 0.0018709662424332303,
   "kld": 2.176642723199798,
   "val_iou": 0.957384467124939,
   "val_occ": 0.017618171498179437,
   "sec": 49.9
  },
  {
   "epoch": 93,
   "bce": 0.001725808788295381,
   "kld": 2.1553835330939872,
   "val_iou": 0.957387691959524,
   "val_occ": 0.017630501401921114,
   "sec": 49.6
  },
  {
   "epoch": 94,
   "bce": 0.0016133024047764882,
   "kld": 2.1288933521363793,
   "val_iou": 0.9571321086168977,
   "val_occ": 0.017605749455591044,
   "sec": 50.4
  },
  {
   "epoch": 95,
   "bce": 0.0015245478106208328,
   "kld": 2.1084605833379233,
   "val_iou": 0.9568919582394427,
   "val_occ": 0.017586514415840308,
   "sec": 50.0
  },
  {
   "epoch": 96,
   "bce": 0.0014303006138084683,
   "kld": 2.095902687165795,
   "val_iou": 0.9566598912480929,
   "val_occ": 0.017593437743683656,
   "sec": 49.6
  },
  {
   "epoch": 97,
   "bce": 0.0013428610684236557,
   "kld": 2.078223036556709,
   "val_iou": 0.956966748326931,
   "val_occ": 0.017610976286232472,
   "sec": 49.2
  },
  {
   "epoch": 98,
   "bce": 0.0012830188938007668,
   "kld": 2.0704287828468697,
   "val_iou": 0.956567116360843,
   "val_occ": 0.017599356050292652,
   "sec": 49.0
  },
  {
   "epoch": 99,
   "bce": 0.001246511605752791,
   "kld": 2.0510199578796944,
   "val_iou": 0.9566276415280719,
   "val_occ": 0.017603219548861185,
   "sec": 49.1
  },
  {
   "epoch": 100,
   "bce": 0.0012088736523476588,
   "kld": 2.0544818349000886,
   "val_iou": 0.95678859433798,
   "val_occ": 0.0176034660389026,
   "sec": 48.4
  },
  {
   "epoch": 101,
   "bce": 0.0011324266819340155,
   "kld": 2.031608000034239,
   "val_iou": 0.9564231419425876,
   "val_occ": 0.017589825143416723,
   "sec": 48.3
  },
  {
   "epoch": 102,
   "bce": 0.0010756535630207509,
   "kld": 2.021526179662565,
   "val_iou": 0.9563905567531971,
   "val_occ": 0.017590076290071012,
   "sec": 48.4
  },
  {
   "epoch": 103,
   "bce": 0.0010362823604515231,
   "kld": 2.0086670445232855,
   "val_iou": 0.9562446066213273,
   "val_occ": 0.01760053454587857,
   "sec": 48.7
  },
  {
   "epoch": 104,
   "bce": 0.0009827853830690245,
   "kld": 1.9999360093256322,
   "val_iou": 0.9559198106056676,
   "val_occ": 0.01758842555185159,
   "sec": 48.4
  },
  {
   "epoch": 105,
   "bce": 0.000945060574250841,
   "kld": 1.987652697214266,
   "val_iou": 0.9558243234494234,
   "val_occ": 0.01757196895778179,
   "sec": 48.3
  },
  {
   "epoch": 106,
   "bce": 0.0009111894220795209,
   "kld": 1.9803047340090683,
   "val_iou": 0.9557658351463956,
   "val_occ": 0.01757818671564261,
   "sec": 48.4
  },
  {
   "epoch": 107,
   "bce": 0.0008773080225204822,
   "kld": 1.9742458709856359,
   "val_iou": 0.9558211120130006,
   "val_occ": 0.01757731462518374,
   "sec": 48.3
  },
  {
   "epoch": 108,
   "bce": 0.0008548365766750421,
   "kld": 1.967293215960991,
   "val_iou": 0.9557406909184085,
   "val_occ": 0.017581883631646634,
   "sec": 49.0
  },
  {
   "epoch": 109,
   "bce": 0.0008291665286467433,
   "kld": 1.958394789114231,
   "val_iou": 0.9556503957217983,
   "val_occ": 0.01757247628023227,
   "sec": 48.8
  },
  {
   "epoch": 110,
   "bce": 0.0008090385888907604,
   "kld": 1.95557794047565,
   "val_iou": 0.9555794148348937,
   "val_occ": 0.01757542851070563,
   "sec": 48.5
  },
  {
   "epoch": 111,
   "bce": 0.0007938728848807286,
   "kld": 1.9500400758371121,
   "val_iou": 0.9555023005098019,
   "val_occ": 0.017574804897109667,
   "sec": 48.3
  },
  {
   "epoch": 112,
   "bce": 0.0007742733134541706,
   "kld": 1.947318113431698,
   "val_iou": 0.9556367359518662,
   "val_occ": 0.01757971222201983,
   "sec": 48.2
  },
  {
   "epoch": 113,
   "bce": 0.000763890618478266,
   "kld": 1.946346716182988,
   "val_iou": 0.9555157938333341,
   "val_occ": 0.017574633844196795,
   "sec": 48.6
  },
  {
   "epoch": 114,
   "bce": 0.0007545784837708286,
   "kld": 1.9436857656734745,
   "val_iou": 0.955474903844619,
   "val_occ": 0.017575835001965363,
   "sec": 48.4
  },
  {
   "epoch": 115,
   "bce": 0.0007464727887276151,
   "kld": 1.941103342102795,
   "val_iou": 0.9554970960108622,
   "val_occ": 0.017581570707261563,
   "sec": 48.4
  },
  {
   "epoch": 116,
   "bce": 0.0007406400091429354,
   "kld": 1.9402830077380668,
   "val_iou": 0.9554593437686777,
   "val_occ": 0.017578150269885857,
   "sec": 48.4
  },
  {
   "epoch": 117,
   "bce": 0.0007365939658839347,
   "kld": 1.9392672777175903,
   "val_iou": 0.9554504695474586,
   "val_occ": 0.017578727876146633,
   "sec": 48.2
  },
  {
   "epoch": 118,
   "bce": 0.0007346687936394407,
   "kld": 1.9387845527835008,
   "val_iou": 0.9554588659008917,
   "val_occ": 0.01757915485650301,
   "sec": 48.3
  },
  {
   "epoch": 119,
   "bce": 0.0007334221981426064,
   "kld": 1.9388796323683204,
   "val_iou": 0.955448304026546,
   "val_occ": 0.017577974125742912,
   "sec": 48.3
  },
  {
   "epoch": 120,
   "bce": 0.0007335958674425123,
   "kld": 1.93900611051699,
   "val_iou": 0.9554365187969263,
   "val_occ": 0.017577698019643626,
   "sec": 48.4
  }
 ]
}
---PCA---
{
 "res": 48,
 "shape": [
  96,
  6,
  6,
  6
 ],
 "N": 20736,
 "n_train": 1966,
 "participation_ratio": 42.92,
 "no_truncation_iou": 0.94,
 "n_eval": 64,
 "rows": [
  {
   "K": 32,
   "iou": 0.5982,
   "frac_var_kept": 0.448,
   "rel_iou_drop": 0.3417
  },
  {
   "K": 64,
   "iou": 0.673,
   "frac_var_kept": 0.5619,
   "rel_iou_drop": 0.267
  },
  {
   "K": 128,
   "iou": 0.7508,
   "frac_var_kept": 0.6694,
   "rel_iou_drop": 0.1892
  },
  {
   "K": 256,
   "iou": 0.8257,
   "frac_var_kept": 0.7775,
   "rel_iou_drop": 0.1143
  },
  {
   "K": 384,
   "iou": 0.8637,
   "frac_var_kept": 0.8411,
   "rel_iou_drop": 0.0762
  },
  {
   "K": 512,
   "iou": 0.8836,
   "frac_var_kept": 0.8789,
   "rel_iou_drop": 0.0563
  }
 ],
 "note": "K is chosen as the smallest basis whose decode IoU stays within 0.01 of the untruncated round trip; the diffusion prior is then fitted in that K-dimensional whitened space instead of the 20,736-dimensional latent."
}
---CONFUSION---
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
TOOL read LANES.md and lineage-metadata-audit.json ΓåÆ lane scope + archive/checkpoint lineage
[0mΓåÆ [0mRead LANES.md 
[0m$ [0mGet-Content 'lineage-metadata-audit.json' -Raw
{
  "method": "stream hashes plus pickletools opcode inspection and npy headers; no unpickling or tensor/model loading",
  "checkpoints": [
    {
      "relative_path": "research_programme/runs_ldm/vae.pt",
      "sha256": "cd81db42ec3d2f6ca75c857fe0d180b670e686468fd0232cee3f6c79ff32c973",
      "matches_pin": true,
      "bytes": 28146307,
      "scalar_metadata": {
        "iou": 0.9579294545506194,
        "ch": 96,
        "base": 160,
        "hi": 16,
        "lat": 6,
        "res": 48,
        "epoch": 85,
        "n_params": 7029473
      },
      "pickle_bytes_inspected": 14809
    },
    {
      "relative_path": "research_programme/runs_ldm/diff_s0.pt",
      "sha256": "ffe3c33b9502647481938dafa0ddfcd53bc7653c39e60d05947d05ae16fea4cc",
      "matches_pin": true,
      "bytes": 69521055,
      "scalar_metadata": {
        "ch": 96,
        "lat": 6,
        "steps": 500,
        "cond_dim": 5,
        "emb": 192,
        "n_params": 8681669,
        "epochs": 200,
        "p_drop": 0.15,
        "pred": "v",
        "epoch": 1
      },
      "pickle_bytes_inspected": 29659
    },
    {
      "relative_path": "research_programme/runs_ldm/diff_s0_eps_v1.pt",
      "sha256": "3646f040861ff419ae83ad1da91831d134c7e431b586dc4feac6622f283da745",
      "matches_pin": true,
      "bytes": 69512351,
      "scalar_metadata": {
        "ch": 96,
        "lat": 6,
        "steps": 500,
        "cond_dim": 5,
        "emb": 192,
        "n_params": 8681669,
        "epochs": 600,
        "p_drop": 0.15
      },
      "pickle_bytes_inspected": 20983
    }
  ],
  "samples": {
    "relative_path": "research_programme/data/ldm_samples.npz",
    "sha256": "457c9c62aa7b20abe6ddfbab58d68300018bebb69b78d16f334a011d3460d1ad",
    "matches_pin": true,
    "bytes": 11407959,
    "array_headers": [
      {
        "key": "w1/endurance_hover",
        "shape": [
          192,
          48,
          48,
          48
        ],
        "fortran_order": false,
        "dtype": "uint8",
        "uncompressed_bytes": 21233792
      },
      {
        "key": "w1/endurance_hover/latent_mean",
        "shape": [
          32,
          12,
          12,
          12
        ],
        "fortran_order": false,
        "dtype": "float32",
        "uncompressed_bytes": 221312
      },
      {
        "key": "w1/dash",
        "shape": [
          192,
          48,
          48,
          48
        ],
        "fortran_order": false,
        "dtype": "uint8",
        "uncompressed_bytes": 21233792
      },
      {
        "key": "w1/dash/latent_mean",
        "shape": [
          32,
          12,
          12,
          12
        ],
        "fortran_order": false,
        "dtype": "float32",
        "uncompressed_bytes": 221312
      },
      {
        "key": "w1/long_range_cruise",
        "shape": [
          192,
          48,
          48,
          48
        ],
        "fortran_order": false,
        "dtype": "uint8",
        "uncompressed_bytes": 21233792
      },
      {
        "key": "w1/long_range_cruise/latent_mean",
        "shape": [
          32,
          12,
          12,
          12
        ],
        "fortran_order": false,
        "dtype": "float32",
        "uncompressed_bytes": 221312
      },
      {
        "key": "w3/endurance_hover",
        "shape": [
          192,
          48,
          48,
          48
        ],
        "fortran_order": false,
        "dtype": "uint8",
        "uncompressed_bytes": 21233792
      },
      {
        "key": "w3/endurance_hover/latent_mean",
        "shape": [
          32,
          12,
          12,
          12
        ],
        "fortran_order": false,
        "dtype": "float32",
        "uncompressed_bytes": 221312
      },
      {
        "key": "w3/dash",
        "shape": [
          192,
          48,
          48,
          48
        ],
        "fortran_order": false,
        "dtype": "uint8",
        "uncompressed_bytes": 21233792
      },
      {
        "key": "w3/dash/latent_mean",
        "shape": [
          32,
          12,
          12,
          12
        ],
        "fortran_order": false,
        "dtype": "float32",
        "uncompressed_bytes": 221312
      },
      {
        "key": "w3/long_range_cruise",
        "shape": [
          192,
          48,
          48,
          48
        ],
        "fortran_order": false,
        "dtype": "uint8",
        "uncompressed_bytes": 21233792
      },
      {
        "key": "w3/long_range_cruise/latent_mean",
        "shape": [
          32,
          12,
          12,
          12
        ],
        "fortran_order": false,
        "dtype": "float32",
        "uncompressed_bytes": 221312
      }
    ]
  },
  "aero_recalculation": {
    "case_rows": 216,
    "unique_source_regime_grid_id_groups": 72,
    "source_groups": {
      "real": 48,
      "cond": 12,
      "uncond": 12
    },
    "generated_unique_groups_by_source_regime": {
      "('cond', 'dash')": 4,
      "('cond', 'endurance_hover')": 4,
      "('cond', 'long_range_cruise')": 4,
      "('uncond', 'dash')": 4,
      "('uncond', 'endurance_hover')": 4,
      "('uncond', 'long_range_cruise')": 4
    },
    "groups_with_multiple_distinct_cd": 0,
    "source_npz_record": {
      "path": "cond_samples.npz",
      "sha256_before_read": "049a287456a2ccc8c22afb5fa976b9b4b32ef75721ce11d2a3b66d7074d72373",
      "sha256_after_read": "049a287456a2ccc8c22afb5fa976b9b4b32ef75721ce11d2a3b66d7074d72373",
      "verified_stable_during_read": true,
      "note": "an earlier attempt died with zipfile.BadZipFile: Bad magic number for file header because this archive was rewritten mid-read; this run hashes before and after and refuses on mismatch"
    }
  }
}
> dsh ┬╖ deepseek-v4.1-flash-1017
## R09 ΓÇö claim consistency

**Verdict on the claim under test: rejected by the packet's own records.** The claim "a designer specifies a regime and receives airframes that improve toward it" is the *fourth* rung of the protocol's own ladder (`confirmation-protocol-v1.md:13-14`), and `headline.json` vetoes the *third* rung it depends on: conditioning wins 0/3 regimes, a development-selected scalar rescaling matches or beats it on two, and the record's own reading says the paper "must not credit the conditioning signal for the score gain" (`headline.json:verdict`).

The mechanism is visible in the same records and is worse than a null. The score is `S(z,t)=exp(-0.5┬╖mean_j((z_j-t_j)┬▓))` (`confirmation-protocol-v1.md:40`), maximised by shrinking latent norm toward the target; conditioned latents already sit at norm 3.01ΓÇô3.09 versus 4.29ΓÇô4.35 for controls (`cond_eval.json:latent_norm`). So "improvement toward the regime" is consistent with the sampler learning to emit a latents near the target vector, which the decoder realises as a small canonical blob ΓÇö exactly what `structure_loss.json` reports: conditioned arms at 1.18ΓÇô1.60 plan-lobes (real 3.91) and 3.79ΓÇô6.78 disconnected components (real 1.00). Those are not airframes; the protocol's own G1 realism rubric fails on the "absence of nonsensical disconnected fragments" item alone (`confirmation-protocol-v1.md:34`).

`STATUS.md` is the weak link. It states results that no pinned file in the packet contains ΓÇö a plan-IoU of 0.976 and 1.48 components (`STATUS.md:61-63`) where the pinned structure record says 0.72099 and 4.640625 ΓÇö and then concludes "the latent is lossless for aircraft structure" (`STATUS.md:65`). The same file contains three mutually inconsistent occupancy triples (lines 49, 58, and `structure_loss.json:blocks.real.occ`), and it calls the split "family-disjoint" (`STATUS.md:43`) while `split_audit.json` records `family_disjoint: false`, 51 straddling families and 1,169 straddling rows. `regime_targets.json:28` compounds this by asserting "family-disjoint over 743 families" against `split_audit`'s 852 ΓÇö two irreconcilable family counts, both claiming disjointness that the audit denies.

The pooling in the CFD table is not what it says. The pooled control medians are *bit-identical* to the dash control medians (`0.21919507481873057`, `164.0`, `36.43589968456846` under both `dash.uncond` and `ALL.uncond`), while pooled cond is genuinely recomputed. A 12-geometry pooled median cannot exactly equal a 4-geometry subset median across three independent statistics. The headline ΓêÆ2.98% pooled CD┬╖area change (`scientific-reconciliation.md:42`) therefore rests on a 4-geometry dash denominator, and its sign is unreliable.

`ldm_pca.json` undercuts the architectural story: participation ratio 42.92 against the 20,736-value latent, i.e. an effective dimensionality about 2.7├ù the 16-number global latent that `STATUS.md:9-13` says "could not generate airframes." The "5.3:1 compression" is a tensor-shape ratio, not an information ratio.

**Examined:** all six named files, plus `split_audit.json`, `baseline-reconciliation.json`, `cfd-independent-unit-audit.json`, `lineage-metadata-audit.json`, `ldm_vae.json`, `ldm_pca.json`, `regime_targets.json`, `regime_confusion.json`, `LANES.md`. **Not examined:** the five pinned `.py` files, `cond_train.json`, `ldm_diff_s0.json`; no code run. **Not in packet, so unverifiable:** `aero_score.json`, `evidence-v2/manifest.json`, `evidence-addendum-v1/*`, `DATASET_PROVENANCE.md` ΓÇö several of the reconciliation's line-level citations point at files a reviewer cannot open, and the raw aero rows are absent so I could not recompute the pooled medians myself. The 256-draw-per-seed count is also unattested: `ldm_samples.npz` records 192 volumes per guidance-weight├ùregime.

## Findings

1. **[CRITICAL]** Conditioning yields airframes that improve toward the requested regime. / evidence: `headline.json:verdict` (`regimes_where_conditioning_wins: 0`) / the central claim is refuted by the record that tests it / restate as "not separable from a scalar rescaling," or withdraw.

2. **[CRITICAL]** "The latent is lossless for aircraft structure," plan-IoU 0.976, components 1.48. / evidence: `STATUS.md:61-65` vs `structure_loss.json:verdict.recon_plan_iou` (0.72099), `blocks.recon.ncomp` (4.640625) / no pinned artifact supports 0.976, and 4.6 components means spurious fragments / replace the table with the record's values and re-derive the conclusion.

3. **[CRITICAL]** The 347-row VAE validation set is "family-disjoint at 48┬│." / evidence: `STATUS.md:43` vs `split_audit.json:family_disjoint=false`, `straddling_families=51`, `straddling_rows=1169` / the exact claim `confirmation-protocol-v1.md:24` forbids / report "shape-cluster-disjoint" and withhold family wording.

4. **[CRITICAL]** Conditioning separation is significant with n=768. / evidence: `cond_eval.json:T2_level.*.ci95`, `n_cond:768`; `headline.json:n_per_arm:768` / 768 is 3 seeds ├ù 256 draws; the replication unit is the training seed, and 3 seeds cannot support this CI (`confirmation-protocol-v1.md:46`) / report within-checkpoint MC and between-seed spread separately; delete `ci_excludes_zero:true`.

5. **[CRITICAL]** Pooled CFD CD change is ΓêÆ2.98%. / evidence: `cfd-independent-unit-audit.json:ALL.uncond` Γëí `dash.uncond` to full precision / a 12-geometry control median cannot equal a 4-geometry dash median; the denominator is wrong / recompute the pooled medians from raw rows before quoting any pooled figure.

6. **[MAJOR]** Prior is "training now, 600 epochs, 5.3 s/epoch." / evidence: `STATUS.md:87` vs `baseline-reconciliation.json:diff_last_history.sec` (10.8), `ldm_diff_s0.pt:epochs=200` / three conflicting states, and the run is recorded complete, not running / state which checkpoint each number belongs to.

7. **[MAJOR]** Structure eval and regime-specificity test "have not been run." / evidence: `STATUS.md:89` vs `structure_loss.json`, `cond_eval.json:T3_specificity` / mutually exclusive assertions in one packet / date- and checkpoint-stamp STATUS or drop it from the packet.

8. **[MAJOR]** The K-basis rule "smallest K whose decode IoU stays within 0.01 of untruncated." / evidence: `ldm_pca.json:note` vs rows (`no_truncation_iou` 0.94, best K=512 IoU 0.8836, `rel_iou_drop` 0.0563) / no listed K satisfies the rule, so the selected K is unexplained and costs 5.6% IoU / state the rule actually used.

9. **[MAJOR]** The spatial latent fixed the 16-number bottleneck. / evidence: `ldm_pca.json:participation_ratio` 42.92; `STATUS.md:9-13` / effective dimensionality ~2.7├ù the latent claimed structurally incapable / report participation ratio beside the 5.3:1 figure.

10. **[MINOR]** Ordinal structure ranking is `endurance_hover` before `dash`. / evidence: `structure_loss.json:verdict.ordinal_ranking` vs lobes 1.4844 (endurance) < 1.6016 (dash) / ranking is monotone in neither `lobes` nor `plan_iou` / sort by the declared instrument or state the sort key.

11. **[MINOR]** VAE is 5.32M parameters. / evidence: `STATUS.md:22` vs 7,029,473 (`ldm_vae.json`, `lineage-metadata-audit.json`) / 24% understatement, already noted at `scientific-reconciliation.md:15` but left standing in the packet / correct or strike.

Verified arithmetic in the reconciliation's Cd table, the R┬▓ values against n=675 (`regime_targets.json:n_val_with_manifest`), and the 2,000├ù16 census all check out; the defects above are in the *interpretive* layer and in pooling, not in the table's own percentages. Task complete; read-only throughout, no files modified.
