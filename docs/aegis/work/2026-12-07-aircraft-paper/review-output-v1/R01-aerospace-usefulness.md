[0m
> dsh ┬╖ deepseek-v4.1-flash-1017
I'll start by surveying the packet structure.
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
TOOL shell directory listing ΓåÆ names truncated; re-listing with full names.
[0m$ [0mGet-ChildItem -Recurse -File | ForEach-Object { "{0,8}  {1}" -f $_.Length, ($_.FullName.Substring((Get-Location).Path.Length+1)) }
2728  baseline-reconciliation.json
    3961  cfd-independent-unit-audit.json
   12098  confirmation-protocol-v1.md
    4327  evidence-v2__research_programme__data__cond_eval.json
    5835  evidence-v2__research_programme__data__cond_train.json
    2372  evidence-v2__research_programme__data__headline.json
   46261  evidence-v2__research_programme__data__ldm_diff_s0.json
    1006  evidence-v2__research_programme__data__ldm_pca.json
   21673  evidence-v2__research_programme__data__ldm_vae.json
    1056  evidence-v2__research_programme__data__regime_confusion.json
   34294  evidence-v2__research_programme__data__regime_targets.json
     492  evidence-v2__research_programme__data__split_audit.json
    4270  evidence-v2__research_programme__data__structure_loss.json
   22617  evidence-v2__research_programme__gd__ldm.py
   22132  evidence-v2__research_programme__gd__ldm_train.py
   38191  evidence-v2__research_programme__gd__regime.py
   25069  evidence-v2__research_programme__gd__stage_a.py
   13312  evidence-v2__research_programme__gd__structure_loss.py
    4296  evidence-v2__research_programme__STATUS.md
    3985  LANES.md
    5945  lineage-metadata-audit.json
    1601  manifest-label-census.json
   11682  scientific-reconciliation.md
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead evidence-v2__research_programme__STATUS.md 
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead scientific-reconciliation.md 
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead evidence-v2__research_programme__data__cond_eval.json 
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead evidence-v2__research_programme__data__headline.json 
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0m$f='evidence-v2__research_programme__data__regime_targets.json'; (Get-Content $f | Measure-Object -Line).Lines; Get-Content $f -TotalCount 60
1196
{
  "n_manifest": 2000,
  "n_voxels": 2313,
  "n_without_manifest": 313,
  "excluded_ids_sample": [
    "design_11709",
    "design_13145",
    "design_13451",
    "design_15206",
    "design_15268",
    "design_15356",
    "design_15518",
    "design_16450",
    "design_17030",
    "design_17909",
    "design_18054",
    "design_18178",
    "design_18225",
    "design_18464",
    "design_18480",
    "design_18523",
    "design_1854",
    "design_18547",
    "design_18642",
    "design_18756"
  ],
  "excluded_ids_policy": "voxels with no manifest row carry no measured performance and are excluded from every conditioned statistic, target and support list in this file",
  "split_source": "research_programme/data/split_train.npy + split_val.npy (family-disjoint over 743 families; indices into the 2313-row voxel ordering above). All statistics are computed on split indices INTERSECTED with manifest-present rows, so no statistic is taken from a val airframe and none from a manifest-less voxel.",
  "n_train_all": 1482,
  "n_train_with_manifest": 1325,
  "n_val_all": 831,
  "n_val_with_manifest": 675,
  "split_counts": {
    "n_train_all": 1482,
    "n_train_with_manifest": 1325,
    "n_train_manifest_less_excluded": 157,
    "n_val_all": 831,
    "n_val_with_manifest": 675,
    "n_val_manifest_less_excluded": 156,
    "n_corpus_rows_covered_by_split": 2313
  },
  "field_stats": {
    "Batt_amps_ratio_MFD": {
      "mean": 0.8254119038407548,
      "sd": 0.6665080295188768,
      "ddof": 0,
      "n_train": 1325,
      "min_train": 0.126990229,
      "max_train": 8.0977354
    },
    "Batt_amps_ratio_MxSpd": {
      "mean": 0.9649838863954716,
      "sd": 0.8100807343920755,
      "ddof": 0,
      "n_train": 1325,
      "min_train": 0.126990229,
      "max_train": 8.0977354
    },
    "Distance_MxSpd": {
      "mean": 3349.1284078320004,
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0m$f='evidence-v2__research_programme__data__regime_targets.json'; Get-Content $f | Select-Object -Skip 900 -First 300
"pca_50",
      "pca_51",
      "pca_52",
      "pca_53",
      "pca_54",
      "pca_55",
      "pca_56",
      "pca_57",
      "pca_58",
      "pca_59",
      "pca_60",
      "pca_61",
      "pca_62",
      "pca_63",
      "desc_occ",
      "desc_n_vox",
      "desc_ext_x",
      "desc_ext_y",
      "desc_ext_z",
      "desc_aspect_xy",
      "desc_flatness",
      "desc_n_comp3d",
      "desc_n_comp_top",
      "desc_n_arms",
      "desc_sym_score",
      "desc_rotor_r",
      "desc_hub_r",
      "desc_hub_fill",
      "desc_ring_fill",
      "desc_arm_width",
      "desc_solidity",
      "desc_z_center",
      "desc_z_spread",
      "desc_min_feature",
      "ext_x",
      "ext_y",
      "ext_z"
    ],
    "feature_names": [
      "pca_00",
      "pca_01",
      "pca_02",
      "pca_03",
      "pca_04",
      "pca_05",
      "pca_06",
      "pca_07",
      "pca_08",
      "pca_09",
      "pca_10",
      "pca_11",
      "pca_12",
      "pca_13",
      "pca_14",
      "pca_15",
      "pca_16",
      "pca_17",
      "pca_18",
      "pca_19",
      "pca_20",
      "pca_21",
      "pca_22",
      "pca_23",
      "pca_24",
      "pca_25",
      "pca_26",
      "pca_27",
      "pca_28",
      "pca_29",
      "pca_30",
      "pca_31",
      "pca_32",
      "pca_33",
      "pca_34",
      "pca_35",
      "pca_36",
      "pca_37",
      "pca_38",
      "pca_39",
      "pca_40",
      "pca_41",
      "pca_42",
      "pca_43",
      "pca_44",
      "pca_45",
      "pca_46",
      "pca_47",
      "pca_48",
      "pca_49",
      "pca_50",
      "pca_51",
      "pca_52",
      "pca_53",
      "pca_54",
      "pca_55",
      "pca_56",
      "pca_57",
      "pca_58",
      "pca_59",
      "pca_60",
      "pca_61",
      "pca_62",
      "pca_63",
      "desc_occ",
      "desc_n_vox",
      "desc_ext_x",
      "desc_ext_y",
      "desc_ext_z",
      "desc_aspect_xy",
      "desc_flatness",
      "desc_n_comp3d",
      "desc_n_comp_top",
      "desc_n_arms",
      "desc_sym_score",
      "desc_rotor_r",
      "desc_hub_r",
      "desc_hub_fill",
      "desc_ring_fill",
      "desc_arm_width",
      "desc_solidity",
      "desc_z_center",
      "desc_z_spread",
      "desc_min_feature",
      "ext_x",
      "ext_y",
      "ext_z"
    ],
    "feature_blocks": {
      "pca": "64 principal components of the flattened 32^3 block-max-pooled occupancy, PCA fit on train rows only",
      "descriptors": "gd/descriptors.py::describe(), 20 named descriptors",
      "extents": "ext_x, ext_y, ext_z of the occupied bounding box (already inside describe(), repeated here as an explicit axis-extent block as the specification asks)"
    },
    "pca_components": 64,
    "cv_folds": 5,
    "ridge_alpha_grid": [
      1.0,
      10.0,
      100.0,
      300.0,
      1000.0,
      3000.0
    ],
    "ridge_alpha": {
      "Hover_Time": 100.0,
      "Max_Speed": 300.0,
      "Mass": 100.0,
      "Power_MFD": 100.0,
      "Distance_MxSpd": 100.0
    },
    "n_train": 1325,
    "n_val": 675,
    "r2_floor": 0.0,
    "r2_floor_meaning": "held-out R^2 strictly above this is required for usable=True; 0.0 means the field must at least beat predicting the train mean",
    "fields": {
      "Hover_Time": {
        "r2_heldout": 0.2804525944143411,
        "rmse_heldout": 0.7207070434830997,
        "n_train": 1325,
        "n_val": 675,
        "cv_r2_train": 0.37841544605603117,
        "usable": true,
        "strength": "weak"
      },
      "Max_Speed": {
        "r2_heldout": 0.12111648202182013,
        "rmse_heldout": 0.8603553990360006,
        "n_train": 1325,
        "n_val": 675,
        "cv_r2_train": 0.14486519251382923,
        "usable": true,
        "strength": "weak"
      },
      "Mass": {
        "r2_heldout": 0.302682329281566,
        "rmse_heldout": 0.691015968245393,
        "n_train": 1325,
        "n_val": 675,
        "cv_r2_train": 0.4751398359998341,
        "usable": true,
        "strength": "modest"
      },
      "Power_MFD": {
        "r2_heldout": 0.11897108314841076,
        "rmse_heldout": 0.8110762792688203,
        "n_train": 1325,
        "n_val": 675,
        "cv_r2_train": 0.319693089035177,
        "usable": true,
        "strength": "weak"
      },
      "Distance_MxSpd": {
        "r2_heldout": 0.3134801737717917,
        "rmse_heldout": 0.7316272837786835,
        "n_train": 1325,
        "n_val": 675,
        "cv_r2_train": 0.4076571603064889,
        "usable": true,
        "strength": "modest"
      }
    },
    "feature_set_ablation_r2": {
      "pca_only": {
        "Hover_Time": 0.2661,
        "Max_Speed": -0.0082,
        "Mass": 0.3308,
        "Power_MFD": 0.1529,
        "Distance_MxSpd": 0.2866
      },
      "desc_only": {
        "Hover_Time": 0.005,
        "Max_Speed": 0.0221,
        "Mass": 0.0809,
        "Power_MFD": 0.0504,
        "Distance_MxSpd": 0.0202
      },
      "pca_plus_desc_plus_ext": {
        "Hover_Time": 0.2495,
        "Max_Speed": 0.087,
        "Mass": 0.3359,
        "Power_MFD": 0.1581,
        "Distance_MxSpd": 0.2753
      }
    },
    "feature_set_note": "the descriptor block and extents are included per the specification, but the ablation shows they are not uniformly helpful: pure PCA is better for Distance_MxSpd. The chosen set is reported as specified, not pointwise-optimal.",
    "leakage_checks": {
      "n_constant_features": 2,
      "n_nonconstant_features": 85,
      "train_feature_mean_abs_max": 2.503565489092271e-14,
      "train_feature_sd_min_nonconstant": 0.9999999999999956,
      "train_feature_sd_max_nonconstant": 1.0000000000000218,
      "val_feature_mean_abs_max": 1.226811702076992,
      "val_feature_sd_max": 1.216991489449011,
      "note": "standardisation uses train-only mean/sd, so train features have mean 0 and sd 1 by construction while the val block does not. Train R^2 exceeds val R^2 on every field and a label-permutation control drives val R^2 negative, so the held-out numbers are not inflated by leakage."
    },
    "targets": "the same 5 normalised regime_vector_fields, fit on the train split only",
    "heldout_split": "family-disjoint val split (675 airframes with a manifest row)",
    "caveat": "held-out R^2 is the ceiling on what any conditioning result can mean. Fields marked weak explain under 10% of held-out variance and must not be presented as if the predictor determined them. No field reaches 0.5; 'strong' is unused."
  },
  "ordering": {
    "method": "sorted glob of data/aircraftverse_2k/voxels/*.npy, matching gd/stage_a.py:65",
    "self_declared": false,
    "detail": "build_cache does fs = sorted(glob.glob(os.path.join(VOX, '*.npy'))) and writes out[i] = pool(fs[i]), so corpus row i is the i-th path in sorted absolute filename order. data/split_train.npy and data/split_val.npy hold indices into that same ordering; the keep = X.sum(1) > 0 filter just after it is a no-op here because all 2313 voxels are non-empty, so the split indices are into the raw 2313-row ordering. This script reproduces that enumeration and then proves it against data/cache32.npy rather than trusting it.",
    "reference": "research_programme/gd/stage_a.py:58-77",
    "n_files": 2313,
    "checks": {
      "checked_against": "research_programme/data/cache32.npy",
      "n_sampled": 5,
      "sample": [
        {
          "design_id": "design_16152",
          "row": 988,
          "occupancy_self_pooled_32": 0.054199,
          "occupancy_cache32": 0.054199,
          "voxel_agreement": 1.0
        },
        {
          "design_id": "design_16704",
          "row": 1253,
          "occupancy_self_pooled_32": 0.029602,
          "occupancy_cache32": 0.029602,
          "voxel_agreement": 1.0
        },
        {
          "design_id": "design_10969",
          "row": 91,
          "occupancy_self_pooled_32": 0.014923,
          "occupancy_cache32": 0.014923,
          "voxel_agreement": 1.0
        },
        {
          "design_id": "design_17886",
          "row": 1776,
          "occupancy_self_pooled_32": 0.030396,
          "occupancy_cache32": 0.030396,
          "voxel_agreement": 1.0
        },
        {
          "design_id": "design_17061",
          "row": 1410,
          "occupancy_self_pooled_32": 0.030212,
          "occupancy_cache32": 0.030212,
          "voxel_agreement": 1.0
        }
      ],
      "mean_occupancy_manifest_present_rows_cache32": 0.031514,
      "verdict": "confirmed: every sampled design reproduces its cache32 row element-for-element"
    }
  },
  "provenance": {
    "script": "research_programme/gd/regime.py",
    "manifest_path": "data/aircraftverse_2k/aircraftverse_manifest.jsonl",
    "manifest_sha256": "4a81921837bef4b7c9934b493d32848ea1b9c3000e7b2e7c917599080f7e1b8f",
    "numpy": "2.2.6",
    "ddof": 0
  }
}
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0m$f='evidence-v2__research_programme__data__regime_targets.json'; Get-Content $f | Select-Object -Skip 100 -First 400
"sd": 9.862548295555488,
      "ddof": 0,
      "n_train": 1325,
      "min_train": 1.0,
      "max_train": 50.0
    },
    "Max_uc_at_MFD": {
      "mean": 0.864604180818868,
      "sd": 0.1578308292215614,
      "ddof": 0,
      "n_train": 1325,
      "min_train": 0.298299342,
      "max_train": 1.0
    },
    "Mot_amps_ratio_MFD": {
      "mean": 0.6578449908299623,
      "sd": 0.22917771834797573,
      "ddof": 0,
      "n_train": 1325,
      "min_train": 0.0927262381,
      "max_train": 0.999667406
    },
    "Mot_amps_ratio_MxSpd": {
      "mean": 0.7091880364843018,
      "sd": 0.23695359106233607,
      "ddof": 0,
      "n_train": 1325,
      "min_train": 0.0927262381,
      "max_train": 0.999924958
    },
    "Mot_power_ratio_MFD": {
      "mean": 0.4544053829911697,
      "sd": 0.2434691842076206,
      "ddof": 0,
      "n_train": 1325,
      "min_train": 0.0267484114,
      "max_train": 0.998877704
    },
    "Mot_power_ratio_MxSpd": {
      "mean": 0.4914151722529056,
      "sd": 0.25711532353809136,
      "ddof": 0,
      "n_train": 1325,
      "min_train": 0.0267484114,
      "max_train": 0.998877704
    },
    "Power_MFD": {
      "mean": 1803.6308202407545,
      "sd": 1337.8686829160451,
      "ddof": 0,
      "n_train": 1325,
      "min_train": 254.941315,
      "max_train": 17088.8984
    },
    "Power_MxSpd": {
      "mean": 2198.082031003774,
      "sd": 1607.707301014222,
      "ddof": 0,
      "n_train": 1325,
      "min_train": 254.941315,
      "max_train": 17088.8984
    },
    "Speed_MFD": {
      "mean": 22.31924528301887,
      "sd": 8.305849688806305,
      "ddof": 0,
      "n_train": 1325,
      "min_train": 1.0,
      "max_train": 50.0
    }
  },
  "regime_vector_fields": [
    "Hover_Time",
    "Max_Speed",
    "Mass",
    "Power_MFD",
    "Distance_MxSpd"
  ],
  "regime_vector_definition": "z_j = (p_j - mean_train) / sd_train for j in regime_vector_fields, with mean/sd from field_stats on the train split only, sd as population sd (ddof=0)",
  "score_formula": "S(d, t) = exp( -0.5 * mean_j ( z_j(d) - t_j )^2 ), z_j(d) = (p_j(d) - mu_j_train) / sd_j_train, mean over the 5 regime_vector_fields",
  "score_formula_python": "def regime_score(z_row, target):\n    # z_row: length-5 normalised performance vector, target: length-5 normalised target\n    d2 = [float(z_row[j]) - float(target[j]) for j in range(5)]\n    return float(np.exp(-0.5 * sum(v * v for v in d2) / 5.0))\n",
  "score_range_note": "S is exactly 1.0 at z = target and strictly decreasing in the Euclidean distance of the normalised vector from the target; S is in (0, 1] on all 2000 real airframes, so the [0, 1] bound holds",
  "min_train_support_requirement": 80,
  "regimes": {
    "endurance_hover": {
      "target_normalised": [
        1.7928912172159848,
        -0.6946376178500415,
        0.6540758540386589,
        -0.03857579805441182,
        1.2280171547225105
      ],
      "target_normalised_dict": {
        "Hover_Time": 1.7928912172159848,
        "Max_Speed": -0.6946376178500415,
        "Mass": 0.6540758540386589,
        "Power_MFD": -0.03857579805441182,
        "Distance_MxSpd": 1.2280171547225105
      },
      "selection_rule": "train designs whose normalised Hover_Time is at or above the 80th percentile of the train distribution AND whose normalised Max_Speed is at or below the 50th percentile; the target is the mean normalised vector of exactly those train designs (an empirical centroid, not a hand-picked point)",
      "intent": "stay up as long as possible while giving up top speed",
      "quantile_cuts": {
        "Hover_Time": {
          "op": "ge",
          "quantile": 0.8,
          "threshold_normalised": 0.6030860635786132
        },
        "Max_Speed": {
          "op": "le",
          "quantile": 0.5,
          "threshold_normalised": 0.04002180463947147
        }
      },
      "retuned_from": "first tried Hover_Time >= p90 AND Max_Speed <= p50, which supports only 54 train airframes (< 80); relaxed both cuts to Hover_Time >= p80 AND Max_Speed <= p50",
      "n_train_support": 114,
      "n_val_support": 45,
      "median_real_score_train": 0.33630573655508755,
      "median_real_score_val": 0.34495721406112245,
      "median_score_within_support_train": 0.7287311914083403,
      "median_score_within_support_val": 0.7693966009739109,
      "mean_score_within_support_val": 0.746336873909758,
      "mean_score_outside_support_val": 0.40247652078203666,
      "support_train_ids": [
        "design_1000",
        "design_10175",
        "design_10320",
        "design_10796",
        "design_10797",
        "design_10979",
        "design_11097",
        "design_11113",
        "design_11138",
        "design_11458",
        "design_11492",
        "design_11623",
        "design_11663",
        "design_11683",
        "design_11809",
        "design_1196",
        "design_12257",
        "design_12291",
        "design_12526",
        "design_12568",
        "design_12883",
        "design_13122",
        "design_13148",
        "design_13359",
        "design_13471",
        "design_13954",
        "design_14",
        "design_14202",
        "design_14399",
        "design_14544",
        "design_14906",
        "design_14946",
        "design_14991",
        "design_14999",
        "design_15052",
        "design_15202",
        "design_15212",
        "design_15390",
        "design_15398",
        "design_15422",
        "design_15611",
        "design_15664",
        "design_15665",
        "design_15688",
        "design_1570",
        "design_15709",
        "design_15723",
        "design_15779",
        "design_15885",
        "design_15926",
        "design_15951",
        "design_15992",
        "design_16150",
        "design_16156",
        "design_16187",
        "design_16188",
        "design_16211",
        "design_16251",
        "design_16258",
        "design_16263",
        "design_16388",
        "design_16439",
        "design_16446",
        "design_16471",
        "design_16522",
        "design_16562",
        "design_16575",
        "design_1658",
        "design_16596",
        "design_16597",
        "design_16613",
        "design_16635",
        "design_16702",
        "design_16750",
        "design_16761",
        "design_16868",
        "design_16876",
        "design_16877",
        "design_16915",
        "design_16979",
        "design_17010",
        "design_17033",
        "design_17035",
        "design_17036",
        "design_1705",
        "design_17248",
        "design_17288",
        "design_1734",
        "design_17349",
        "design_1735",
        "design_17399",
        "design_17400",
        "design_1747",
        "design_17488",
        "design_17530",
        "design_17536",
        "design_17537",
        "design_17539",
        "design_17571",
        "design_17586",
        "design_17594",
        "design_17598",
        "design_17892",
        "design_17978",
        "design_17996",
        "design_18016",
        "design_1805",
        "design_18071",
        "design_18142",
        "design_18229",
        "design_18252",
        "design_18281",
        "design_18393",
        "design_18412"
      ],
      "support_val_ids": [
        "design_10243",
        "design_11054",
        "design_12693",
        "design_137",
        "design_1467",
        "design_1468",
        "design_14971",
        "design_15173",
        "design_15174",
        "design_15264",
        "design_15311",
        "design_15342",
        "design_15373",
        "design_15374",
        "design_15419",
        "design_15455",
        "design_15552",
        "design_15555",
        "design_15675",
        "design_15710",
        "design_15898",
        "design_16227",
        "design_16437",
        "design_16480",
        "design_16481",
        "design_16703",
        "design_16855",
        "design_16965",
        "design_16971",
        "design_16990",
        "design_17044",
        "design_17138",
        "design_17455",
        "design_17495",
        "design_17496",
        "design_17500",
        "design_17570",
        "design_17672",
        "design_17886",
        "design_18005",
        "design_18006",
        "design_18076",
        "design_18181",
        "design_18373",
        "design_18376"
      ]
    },
    "dash": {
      "target_normalised": [
        -0.696782930422873,
        1.3665115125007803,
        -0.30585366256861696,
        0.13336512691673638,
        -0.6191403923372237
      ],
      "target_normalised_dict": {
        "Hover_Time": -0.696782930422873,
        "Max_Speed": 1.3665115125007803,
        "Mass": -0.30585366256861696,
        "Power_MFD": 0.13336512691673638,
        "Distance_MxSpd": -0.6191403923372237
      },
      "selection_rule": "train designs whose normalised Max_Speed is at or above the 80th percentile AND whose normalised Hover_Time is at or below the 50th percentile; the target is the mean normalised vector of exactly those train designs",
      "intent": "fast, at the cost of endurance",
      "quantile_cuts": {
        "Max_Speed": {
          "op": "ge",
          "quantile": 0.8,
          "threshold_normalised": 0.7700562525564153
        },
        "Hover_Time": {
          "op": "le",
          "quantile": 0.5,
          "threshold_normalised": -0.4118482306705574
        }
      },
      "retuned_from": "first tried Max_Speed >= p90 AND Hover_Time <= p50, which supports only 62 train airframes (< 80); relaxed the speed cut to p80, keeping Hover_Time <= p50, so that dash is the exact mirror of endurance_hover",
      "n_train_support": 109,
      "n_val_support": 92,
      "median_real_score_train": 0.6275060913229537,
      "median_real_score_val": 0.7272783771957829,
      "median_score_within_support_train": 0.936336739721205,
      "median_score_within_support_val": 0.9446020118596484,
      "mean_score_within_support_val": 0.887293868725321,
      "mean_score_outside_support_val": 0.6617803044080374,
      "support_train_ids": [
        "design_10297",
        "design_10321",
        "design_10502",
        "design_11147",
        "design_11253",
        "design_11326",
        "design_11519",
        "design_116",
        "design_117",
        "design_118",
        "design_11823",
        "design_12433",
        "design_12684",
        "design_12767",
        "design_12810",
        "design_12915",
        "design_12966",
        "design_13501",
        "design_14579",
        "design_14613",
        "design_14727",
        "design_14787",
        "design_15079",
        "design_15113",
        "design_15114",
        "design_15245",
        "design_15252",
        "design_15361",
        "design_15362",
        "design_15407",
        "design_15440",
        "design_15441",
        "design_15498",
        "design_15511",
        "design_15527",
        "design_15573",
        "design_15687",
        "design_15772",
        "design_15813",
        "design_15894",
        "design_15927",
        "design_15932",
        "design_15966",
        "design_15989",
        "design_15997",
        "design_16",
        "design_16045",
        "design_16046",
        "design_16066",
        "design_16067",
        "design_16080",
        "design_1610",
        "design_16134",
        "design_16320",
        "design_16410",
        "design_16413",
        "design_16467",
        "design_16483",
        "design_16494",
        "design_16533",
        "design_16539",
        "design_16614",
        "design_16637",
        "design_16645",
        "design_16650",
        "design_16681",
        "design_16696",
        "design_16755",
        "design_16776",
        "design_16809",
        "design_16832",
        "design_16901",
        "design_16902",
        "design_16909",
        "design_16911",
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0m$f='evidence-v2__research_programme__gd__ldm_train.py'; Get-Content $f | Select-Object -Skip 380 -First 90
# -------------------------------------------------------------------- sample
def cmd_sample(args):
    dev = "cuda"
    d = np.load(LAT_NPZ)
    lat_mu = d["mu"]
    lat_sd = d["sd"]
    targets = load_targets()
    RV = regime_vectors(targets)

    L.set_seed(args.seed)
    ck = torch.load(DIFF_CKPT.format(arm=f"s{args.seed}"), map_location=dev)
    net = L.SpatialDiffusion(ch=ck["ch"], steps=ck["steps"],
                             emb=ck.get("emb", 128),
                             pred=ck.get("pred", "eps")).to(dev)
    wts = dict(ck["sd"])
    use_ema = bool(ck.get("ema")) and args.use_ema
    if use_ema:
        for k, v in ck["ema"].items():
            if k in wts:
                wts[k] = v.to(wts[k].dtype)
        log("  using EMA weights")
    net.load_state_dict(wts)
    net.eval()

    vck = torch.load(VAE_CKPT, map_location=dev)
    vae = L.SpatialVAE(ch=vck["ch"], base=vck["base"], down=L.DOWN,
                       hi=vck.get("hi", 8)).to(dev)
    vae.load_state_dict(vck["sd"])
    vae.eval()

    store = {}
    for w in args.weights:
        for r in REGIMES:
            c = torch.from_numpy(RV[r])[None, :].to(dev)
            gen = torch.Generator(device=dev).manual_seed(args.seed * 1000 + 17)
            zt = net.sample(args.n, c, device=dev, w=w, generator=gen,
                            sampler=args.sampler, s_max=args.s_max,
                            n_steps=args.n_steps)
            z = zt.cpu().numpy() * lat_sd + lat_mu
            zt_t = torch.from_numpy(z.astype(np.float32)).to(dev)
            vols = []
            for i in range(0, zt_t.shape[0], 32):
                logits = vae.dec(zt_t[i:i + 32])
                vols.append((logits > 0).to(torch.uint8).cpu().numpy()[:, 0])
            v = np.concatenate(vols, 0)
            key = f"w{w:g}/{r}"
            store[key] = v
            store[f"{key}/latent_mean"] = z.mean(axis=0).astype(np.float32)
            rms = float(np.sqrt((z.astype(np.float64) ** 2).mean()))
            log(f"  w={w:g} {r:18s} n={len(v)} occ {v.mean():.4f} rms {rms:.3f}")
    np.savez_compressed(SAMPLES, **store)
    log(f"wrote {SAMPLES} keys={len(store)} size="
        f"{os.path.getsize(SAMPLES)/1e6:.1f} MB")
    return 0


# -------------------------------------------------------------------- report
def cmd_report(args):
    """Structural + regime measurement, mirroring the baseline's instruments exactly."""
    import gd.structure_loss as SL

    d = np.load(SAMPLES)
    keys = [k for k in d.files if k.count("/") == 1]
    log(f"sample keys: {len(keys)}")

    def block(vox):
        return SL.struct_block(vox)

    out = {"blocks": {}, "n": None}
    X = L.load_volumes()
    tr, va = L.load_split()
    real = np.asarray(X[np.sort(va)], dtype=np.uint8)
    out["blocks"]["real"] = block(real)
    out["n"] = int(len(real))
    log(f"  real {json.dumps({k: round(v,3) if isinstance(v,float) else v for k,v in out['blocks']['real'].items()})}")

    for k in keys:
        v = np.asarray(d[k])
        out["blocks"][k] = block(v)
        b = out["blocks"][k]
        log(f"  {k:28s} occ {b['occ']:.4f} hull {b['hull_fill']:.3f} "
            f"lobes {b['lobes']:.2f} ncomp {b['ncomp']:.2f}")

    json.dump(out, open(os.path.join(DATA, "ldm_structure.json"), "w"), indent=1)
    log("wrote data/ldm_structure.json")
    return 0


def main():
    ap = argparse.ArgumentParser()
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓ£▒ [0mGrep "score|target|cond|regime|S\(|guidance|w=" [90min evidence-v2__research_programme__gd__ldm_train.py ┬╖ 35 matches[0m
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0m$f='evidence-v2__research_programme__gd__ldm_train.py'; Get-Content $f | Select-Object -Skip 85 -First 40; "-----"; Get-Content $f | Select-Object -Skip 320 -First 40
return out


def build_conditioning(targets, res: int = L.RES):
    """Continuous conditioning: each row's own PREDICTED normalised performance vector.

    This is the honest construction for an unlabelled corpus. The corpus pairs geometry
    with *measured* performance only for the 2,000 airframes carrying a manifest row, and
    the surrogate predicts performance from geometry for all 2,313. Conditioning on the
    row's own predicted 5-vector teaches p(geometry | performance), so sampling with a
    regime's target vector asks the model for geometry whose predicted performance sits
    near that target -- which is exactly what the regime score measures.

    The alternative (assigning each row to the nearest discrete regime) was rejected: it
    fabricates three labels from continuous data and throws away the conditioning signal's
    resolution, which is the mistake that made the previous generator's three regime rows
    visually indistinguishable.
    """
    X = L.load_volumes()
    P = np.asarray([np.asarray(X[i], dtype=np.float32) for i in range(len(X))])
    # `predict_performance` already returns the NORMALISED 5-vector, so it must NOT be
    # z-scored again here (doing both is a double-normalisation bug).
    from gd.regime import predict_performance
    Z = np.asarray(predict_performance(_pool32(P), targets), dtype=np.float32)
    if not np.isfinite(Z).all():
        raise AssertionError("surrogate emitted non-finite conditioning values")
    return Z


def _pool32(P48):
    """48^3 -> 32^3 by adaptive max-pool (the surrogate's feature space)."""
    t = torch.from_numpy(P48.astype(np.float32))[:, None]
    g = F.adaptive_max_pool3d(t, (32, 32, 32))
    return g[:, 0].numpy()


# ---------------------------------------------------------------------- vae
def cmd_vae(args):
    dev = "cuda"
    X, tr, va = load_data()
-----
        run = 0.0
        nb = 0
        perm = torch.randperm(Z.shape[0])
        for i in range(0, Z.shape[0], args.bs):
            sel = perm[i:i + args.bs]
            z0 = Z[sel].to(dev)
            c = cond_rows[sel].to(dev)
            if args.aug:
                # DIHEDRAL augmentation: the corpus is axial, so a 90-degree
                # rotation about any axis and any axis flip maps an airframe to
                # an equally valid airframe. This multiplies an effective
                # 1,966-shape corpus by 8 at zero cost, which matters because
                # the failure this run is fixing is an under-trained prior that
                # collapses to an empty conditional mean.
                for ax in (2, 3, 4):
                    if torch.rand(()) < 0.5:
                        z0 = torch.flip(z0, dims=[ax])
                k = int(torch.randint(0, 4, ()))
                if k:
                    z0 = torch.rot90(z0, k, dims=(2, 3))
            loss = net.loss(z0, c, p_drop=args.p_drop, pred=args.pred)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            ema.update(net)
            run += float(loss.detach())
            nb += 1
        hist.append({"epoch": ep + 1, "loss": run / max(nb, 1),
                     "sec": round(time.time() - t0, 1)})
        log(f"  ep{ep+1:3d}/{args.epochs} loss {hist[-1]['loss']:.5f} {hist[-1]['sec']}s")
        # Checkpoint every `--ckpt-every` epochs (and always on the last). The
        # previous run died at ep534 of 600 and lost everything because the only
        # write was at the end; a 40-minute allocation must not be all-or-nothing.
        if args.ckpt_every and ((ep + 1) % args.ckpt_every == 0
                                or ep + 1 == args.epochs):
            torch.save({"sd": net.state_dict(), "ema": ema.state_dict(),
                        "ch": args.unet_ch, "lat": L.LAT, "steps": args.t_steps,
                        "cond_dim": 5, "emb": args.unet_emb, "n_params": npar,
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0mGet-Content evidence-v2__research_programme__data__regime_confusion.json; "=== SPLIT ==="; Get-Content evidence-v2__research_programme__data__split_audit.json; "=== STRUCT ==="; Get-Content evidence-v2__research_programme__data__structure_loss.json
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
=== SPLIT ===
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
=== STRUCT ===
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
  "uncond_retains_lobes_frac": 0.42,
  "cond_retains_lobes_frac": {
   "endurance_hover": 0.38,
   "dash": 0.41,
   "long_range_cruise": 0.302
  },
  "ordinal_ranking": [
   "real",
   "recon",
   "uncond",
   "endurance_hover",
   "dash",
   "long_range_cruise"
  ],
  "instrument_caveat": "`lobes` is an ORDINAL instrument. Absolute retain-fractions are fragile: 2 cells of binary erosion separate the rotor groups of a thin real airframe but not those of the blurrier reconstruction, so `recon` scores 0.58 of the corpus rank even though its PLAN image reproduces the four-lobed silhouette and central void (figs/structure_loss.png rows 1-3). Do not read these fractions as 'the VAE lost 42% of the rotor structure'.",
  "reading": "the VAE reconstruction preserves the multirotor planform (plan-IoU 0.721, lobes 2.28 of 3.91 corpus); the UNCONDITIONAL diffusion is the first stage that drops to blob level (lobes 1.64, plan-IoU 0.482); the conditioned arms fall further below even that (lobes 1.18-1.60). So the structure is lost in the DIFFUSION prior, not in the latent bottleneck, and conditioning then shrinks the samples toward small canonical blobs."
 }
}
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0mGet-Content baseline-reconciliation.json; "=== CENSUS ==="; Get-Content manifest-label-census.json
{
  "basis": "pinned evidence-v2; recorded metrics not independently rerun",
  "split_sizes": {
    "split_train": 1482,
    "split_val": 831,
    "split_train_48": 1966,
    "split_val_48": 347
  },
  "spatial_val_in_old_train": 180,
  "old_val_in_spatial_train": 664,
  "spatial_train_val_overlap": 0,
  "old_train_val_overlap": 0,
  "vae_record": {
    "stage": "vae",
    "best_val_iou": 0.9579294545506194,
    "n_params": 7029473,
    "epochs": 120,
    "bs": 24,
    "lr": 0.0006,
    "beta": 1e-05,
    "pos_weight": 20.0
  },
  "diff_record": {
    "stage": "diff",
    "n_params": 8681669,
    "t_steps": 500,
    "epochs": 600,
    "bs": 32,
    "lr": 0.0002,
    "p_drop": 0.15,
    "ema": 0.999,
    "n_train_latents": 1966
  },
  "diff_last_history": {
    "epoch": 600,
    "loss": 0.06573830211475011,
    "sec": 10.8
  },
  "aero_top_keys": [
    "cases",
    "config",
    "ram_guard",
    "grid_delta",
    "ranking_proxy",
    "selection",
    "diagnostics",
    "counts",
    "caveats",
    "ranking_robustness",
    "replay_verification",
    "generated_comparison"
  ],
  "aero_case_count": 216,
  "unavailable_records": [
    {
      "relativePath": "research_programme/data/ldm_diff2.log",
      "source": "D:\\CodeProjects\\research-paper\\research_programme\\data\\ldm_diff2.log",
      "bytes": 18185,
      "lastWriteUtc": "2026-12-07T05:12:37.2381281Z",
      "status": "unavailable-busy",
      "sha256": null,
      "copied": false,
      "reason": "Sharing or lock violation; source writer left untouched."
    },
    {
      "relativePath": "research_programme/runs_ldm/latents.npz",
      "source": "D:\\CodeProjects\\research-paper\\research_programme\\runs_ldm\\latents.npz",
      "bytes": 359221666,
      "lastWriteUtc": "2026-12-07T04:15:45.0263171Z",
      "status": "metadata-only",
      "sha256": null,
      "copied": false
    },
    {
      "relativePath": "research_programme/data/cache48.npy",
      "source": "D:\\CodeProjects\\research-paper\\research_programme\\data\\cache48.npy",
      "bytes": 255799424,
      "lastWriteUtc": "2026-11-27T21:41:17.7717454Z",
      "status": "metadata-only",
      "sha256": null,
      "copied": false
    },
    {
      "relativePath": "research_programme/data/cache32.npy",
      "source": "D:\\CodeProjects\\research-paper\\research_programme\\data\\cache32.npy",
      "bytes": 75792512,
      "lastWriteUtc": "2026-11-28T04:40:59.7488327Z",
      "status": "metadata-only",
      "sha256": null,
      "copied": false
    },
    {
      "relativePath": "research_programme/data/corpus96_packed.npy",
      "status": "missing"
    }
  ]
}
=== CENSUS ===
{
  "sha256": "4a81921837bef4b7c9934b493d32848ea1b9c3000e7b2e7c917599080f7e1b8f",
  "matches_pin": true,
  "rows": 2000,
  "unique_source_ids": 2000,
  "duplicate_source_ids": 0,
  "top_level_keys_counts": {
    "design_spec": 2000,
    "performance": 2000,
    "source_id": 2000,
    "voxel_hash": 2000,
    "geometry_path": 2000
  },
  "performance_value_type_counts": {
    "Batt_amps_ratio_MFD": {
      "float": 2000
    },
    "Batt_amps_ratio_MxSpd": {
      "float": 2000
    },
    "Distance_MxSpd": {
      "float": 2000
    },
    "Hover_Time": {
      "float": 2000
    },
    "Interferences": {
      "int": 2000
    },
    "Mass": {
      "float": 2000
    },
    "Max_Distance": {
      "float": 2000
    },
    "Max_Speed": {
      "float": 2000
    },
    "Max_uc_at_MFD": {
      "float": 2000
    },
    "Mot_amps_ratio_MFD": {
      "float": 2000
    },
    "Mot_amps_ratio_MxSpd": {
      "float": 2000
    },
    "Mot_power_ratio_MFD": {
      "float": 2000
    },
    "Mot_power_ratio_MxSpd": {
      "float": 2000
    },
    "Power_MFD": {
      "float": 2000
    },
    "Power_MxSpd": {
      "float": 2000
    },
    "Speed_MFD": {
      "float": 2000
    }
  },
  "first_design_spec_keys": [
    "components",
    "connections",
    "extra",
    "name",
    "parameters"
  ],
  "top_level_provenance_field_names": [
    "source_id"
  ],
  "interpretation": "Numeric manifest values are dataset labels; this census does not establish experimental measurement, correct units, or simulation fidelity."
}
> dsh ┬╖ deepseek-v4.1-flash-1017
[0mΓåÆ [0mRead confirmation-protocol-v1.md [90m[limit=90][0m
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0mGet-Content LANES.md; "=== PCA ==="; Get-Content evidence-v2__research_programme__data__ldm_pca.json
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
=== PCA ===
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
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0mGet-Content evidence-v2__research_programme__data__ldm_vae.json | Select-Object -First 40; "=== DIFF keys ==="; (Get-Content evidence-v2__research_programme__data__ldm_diff_s0.json -Raw | ConvertFrom-Json).PSObject.Properties | Where-Object {$_.Name -ne 'history'} | ForEach-Object { "{0} = {1}" -f $_.Name, ($_.Value | ConvertTo-Json -Compress -Depth 3) }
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
=== DIFF keys ===
stage = "diff"
n_params = 8681669
t_steps = 500
epochs = 600
bs = 32
lr = 0.0002
p_drop = 0.15
ema = 0.999
n_train_latents = 1966
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0mGet-Content evidence-v2__research_programme__data__cond_train.json
{
  "schema": "cond_train/v1",
  "arms": {
    "cond_s0": {
      "kind": "cond",
      "seed": 0,
      "k": 16,
      "iters": 20000,
      "wall_sec": 170.13,
      "sec_per_iter": 0.00851,
      "n_params": 907728,
      "final_loss": 0.1307846138253808,
      "final_loss_last": 0.11822118610143661,
      "ckpt": "research_programme/runs_cond/cond_s0.pt",
      "hidden": 512,
      "depth": 4,
      "steps": 200
    },
    "cond_s1": {
      "kind": "cond",
      "seed": 1,
      "k": 16,
      "iters": 20000,
      "wall_sec": 116.08,
      "sec_per_iter": 0.0058,
      "n_params": 907728,
      "final_loss": 0.13776519481092692,
      "final_loss_last": 0.11895786225795746,
      "ckpt": "research_programme/runs_cond/cond_s1.pt",
      "hidden": 512,
      "depth": 4,
      "steps": 200
    },
    "cond_s2": {
      "kind": "cond",
      "seed": 2,
      "k": 16,
      "iters": 20000,
      "wall_sec": 210.16,
      "sec_per_iter": 0.01051,
      "n_params": 907728,
      "final_loss": 0.1354635114595294,
      "final_loss_last": 0.13840244710445404,
      "ckpt": "research_programme/runs_cond/cond_s2.pt",
      "hidden": 512,
      "depth": 4,
      "steps": 200
    },
    "control_s0": {
      "kind": "control",
      "seed": 0,
      "k": 16,
      "iters": 20000,
      "wall_sec": 377.63,
      "sec_per_iter": 0.01888,
      "n_params": 907728,
      "final_loss": 0.32770501881837844,
      "final_loss_last": 0.3003169894218445,
      "ckpt": "research_programme/runs_cond/control_s0.pt",
      "hidden": 512,
      "depth": 4,
      "steps": 200
    },
    "control_s1": {
      "kind": "control",
      "seed": 1,
      "k": 16,
      "iters": 20000,
      "wall_sec": 483.81,
      "sec_per_iter": 0.02419,
      "n_params": 907728,
      "final_loss": 0.333314051926136,
      "final_loss_last": 0.3293834924697876,
      "ckpt": "research_programme/runs_cond/control_s1.pt",
      "hidden": 512,
      "depth": 4,
      "steps": 200
    },
    "control_s2": {
      "kind": "control",
      "seed": 2,
      "k": 16,
      "iters": 20000,
      "wall_sec": 468.02,
      "sec_per_iter": 0.0234,
      "n_params": 907728,
      "final_loss": 0.3274896201491356,
      "final_loss_last": 0.32399845123291016,
      "ckpt": "research_programme/runs_cond/control_s2.pt",
      "hidden": 512,
      "depth": 4,
      "steps": 200
    }
  },
  "n_params_cond": 907728,
  "n_params_control": 907728,
  "capacity_note": "identical by construction: both arms instantiate CondDenoiser with the same latent/cond_dim/hidden/depth, so the parameter count is equal without measurement; asserted above",
  "latent": 16,
  "cond_dim": 5,
  "regime_fields": [
    "Hover_Time",
    "Max_Speed",
    "Mass",
    "Power_MFD",
    "Distance_MxSpd"
  ],
  "whiten_seed": 1234,
  "vae": {
    "path": "research_programme/runs/res48_k16_s0/vae.pt",
    "k": 16,
    "res": 48,
    "base": 12
  },
  "vae_check": {
    "n_per_split": 200,
    "iou_band_val": [
      0.5205249309539796,
      0.6361971378326416
    ],
    "expected_val_iou": 0.5783610343933105,
    "expected_val_iou_source": "census48.json recon.k16_s0.iou_mean",
    "expected_val_iou_band": "+-10% of the record",
    "recon_iou_mean_train": 0.5254709720611572,
    "recon_iou_p05_train": 0.008872561156749725,
    "recon_acc_mean_train": 0.9892107248306274,
    "recon_occ_mean_train": 0.023822112008929253,
    "true_occ_mean_train": 0.023822111906828702,
    "recon_iou_mean_val": 0.5250171422958374,
    "recon_iou_p05_val": 0.02283870242536068,
    "recon_acc_mean_val": 0.9896626472473145,
    "recon_occ_mean_val": 0.019334174692630768,
    "true_occ_mean_val": 0.019334174262152778
  },
  "n_train_with_manifest": 1748,
  "n_excluded_no_manifest": 218,
  "regimes": {
    "endurance_hover": [
      1.7928912172159848,
      -0.6946376178500415,
      0.6540758540386589,
      -0.03857579805441182,
      1.2280171547225105
    ],
    "dash": [
      -0.696782930422873,
      1.3665115125007803,
      -0.30585366256861696,
      0.13336512691673638,
      -0.6191403923372237
    ],
    "long_range_cruise": [
      2.209090962416219,
      0.5629996986150566,
      1.146255029049403,
      0.6521269331689173,
      2.4448931868901744
    ]
  },
  "field_stats": {
    "Hover_Time": {
      "mean": 178.53875113228682,
      "sd": 185.78499659378727,
      "n_train": 1325
    },
    "Max_Speed": {
      "mean": 24.605283018867926,
      "sd": 9.862548295555488,
      "n_train": 1325
    },
    "Mass": {
      "mean": 5.997097226879947,
      "sd": 2.633191984758012,
      "n_train": 1325
    },
    "Power_MFD": {
      "mean": 1803.6308202407545,
      "sd": 1337.8686829160451,
      "n_train": 1325
    },
    "Distance_MxSpd": {
      "mean": 3349.1284078320004,
      "sd": 3911.708162542088,
      "n_train": 1325
    }
  },
  "provenance": "gd/cond_model.py --train",
  "split_provenance": {
    "loader": "gd.splits.load_split",
    "res": 48,
    "train_path": "research_programme/data/split_train_48.npy",
    "val_path": "research_programme/data/split_val_48.npy",
    "n_train": 1966,
    "n_val": 347,
    "note": "the family split is a function of resolution; the legacy data/split_train.npy belongs to 32^3 and must never be read by a 48^3 run -- 664 of its 831 'val' rows are training rows at 48^3, so using it would score a model on data it was fitted on"
  },
  "split_provenance_note": "added after the arms were trained: the training run already read these files via gd.splits, this key records it. No measured value in 'arms' was touched; the assertion above pins n_train_with_manifest == 1748, the 48^3 figure."
}
> dsh ┬╖ deepseek-v4.1-flash-1017
[0m$ [0m$f='evidence-v2__research_programme__data__regime_targets.json'; $j=Get-Content $f -Raw | ConvertFrom-Json; foreach($r in 'endurance_hover','dash','long_range_cruise'){ "--- $r"; "rule: " + $j.regimes.$r.selection_rule; "intent: " + $j.regimes.$r.intent; "n_train_support: " + $j.regimes.$r.n_train_support; "n_val_support: " + $j.regimes.$r.n_val_support; "target: " + ($j.regimes.$r.target_normalised -join ', ') }
--- endurance_hover
rule: train designs whose normalised Hover_Time is at or above the 80th percentile of the train distribution AND whose normalised Max_Speed is at or below the 50th percentile; the target is the mean normalised vector of exactly those train designs (an empirical centroid, not a hand-picked point)
intent: stay up as long as possible while giving up top speed
n_train_support: 114
n_val_support: 45
target: 1.7928912172159848, -0.6946376178500415, 0.6540758540386589, -0.03857579805441182, 1.2280171547225105
--- dash
rule: train designs whose normalised Max_Speed is at or above the 80th percentile AND whose normalised Hover_Time is at or below the 50th percentile; the target is the mean normalised vector of exactly those train designs
intent: fast, at the cost of endurance
n_train_support: 109
n_val_support: 92
target: -0.696782930422873, 1.3665115125007803, -0.30585366256861696, 0.13336512691673638, -0.6191403923372237
--- long_range_cruise
rule: train designs whose normalised Distance_MxSpd is at or above the 90th percentile; the target is the mean normalised vector of exactly those train designs
intent: maximise the distance flown at top speed
n_train_support: 133
n_val_support: 46
target: 2.209090962416219, 0.5629996986150566, 1.146255029049403, 0.6521269331689173, 2.4448931868901744
> dsh ┬╖ deepseek-v4.1-flash-1017
TOOL read packet (22 files) ΓåÆ read STATUS, reconciliation, protocol, cond_eval, headline, cond_train, regime_targets, structure_loss, split_audit, ldm_vae, ldm_pca, base-recon, census, ldm_train.py.

**What a designer can specify.** Nothing in engineering units. `regime_targets.json:regime_vector_definition` defines the condition input as a five-element vector of train z-scores; `ldm_train.py:413` supplies one of three hard-coded presets. There is no Mach, altitude, ISA, payload, MTOW, rotor count/RPM, disk loading, span limit, or voxel pitch anywhere in the packet. The interface is "pick one of three label-centroids", not "specify a flight regime".

**What it returns.** A 48┬│ binary occupancy volume. Per `structure_loss.json:verdict` the conditioned samples have 3.79ΓÇô6.78 disconnected components (real 1.00), plan-IoU 0.44ΓÇô0.64 against held-out real, and 1.18ΓÇô1.60 plan lobes against 3.91 real. Those are blobs with debris, not airframes ΓÇö unusable for any downstream structural, propulsion or manufacturing decision, and not even single-bodied.

**Which decisions it cannot support.** All of them. There is no sizing loop: mass is a regressed label (R┬▓=0.303), not a computed quantity; no structure, materials, propulsion, thrust or blade element model; no constraint satisfaction (S is a soft Gaussian in label space, no feasibility boundary); no uncertainty on the target itself.

**Rejecting the claim.** Three independent grounds.

1. The conditioning evidence is not from the current model. `cond_train.json` records `latent: 16`, `k: 16`, VAE `base: 12`, `recon_iou_mean_val: 0.525` ΓÇö the legacy global-latent denoiser and a VAE that reconstructs at IoU 0.53. `scientific-reconciliation.md:23` calls these "global-vector" seeds. `STATUS.md:87-89` states the regime-specificity test has not been run against the current spatial checkpoint and "no generation claim is currently supported".
2. The evaluation is circular. `ldm_train.py:89-101` trains on each row's own surrogate-predicted 5-vector and says so: the model is asked "for geometry whose predicted performance sits near that target ΓÇö which is exactly what the regime score measures". Training target and scoring instrument are the same ridge regression. A score rise is then a tautology, not steering.
3. The one control that could separate signal from artefact defeats it. `headline.json:verdict` ΓÇö a scalar latent rescaling chosen on controls matches or beats conditioning in two of three regimes and is inseparable in the third. Combined with `structure_loss.json`'s reading that conditioning "shrinks the samples toward small canonical blobs", the score gain is plausibly a magnitude/occupancy shift, not regime-specific geometry.

A designer would additionally reject the targets: `long_range_cruise` is the centroid of designs ΓëÑp90 on distance, and demands +2.21 sd hover time and +1.15 sd mass ΓÇö a dataset corner labelled as a mission intent, not a cruise point. And the R┬▓ gate that makes the surrogate "usable" (0.119ΓÇô0.313) sits on a split whose own audit reports `family_disjoint: false` with 1169 straddling rows.

**Examined:** all 22 files in this packet, including the five pinned code files at the cited regions. **Not examined:** `aero_score.json`, `gd/model.py`, `descriptors.py`, `gate_g7_*`, `DATASET_PROVENANCE.md`, the sample archive, checkpoints, figures ΓÇö absent from the packet, so CFD and lineage claims in the reconciliation are unverifiable here. No number below is invented; where absent I say so.

## Findings

1. [CRITICAL] Conditioning results belong to the abandoned 16-dim global latent, not the spatial model under test. / `cond_train.json:latent,k,vae.base,recon_iou_mean_val`; `STATUS.md:87-89`; `scientific-reconciliation.md:23` / The paper's steering evidence comes from a model recorded as unable to generate airframes. / Re-run T2/T3 on the current checkpoint with a pinned sample archive, or drop the steering claim.

2. [CRITICAL] Scoring instrument is the training target ΓÇö the loop is circular. / `ldm_train.py:89-101`; `regime_targets.json:score_formula` / S can rise without any physical or regime-specific improvement. / Score against a model not used to build the conditioning, and report the surrogate's residual uncertainty at the target.

3. [CRITICAL] Conditioning loses to a scalar rescaling of the unguided baseline. / `headline.json:verdict` (ΓêÆ0.008 not separable, ΓêÆ0.030, ΓêÆ0.056) / The claimed mechanism is not needed to explain the gain; "improves toward the regime" is unsupported. / Beat the frozen development-selected rescale on all three regimes with correctly paired seed uncertainty, or restate the claim as surrogate-score response.

4. [CRITICAL] Generated "airframes" are multi-component blobs. / `structure_loss.json:blocks cond:*` ncomp 3.79ΓÇô6.78 vs real 1.00; plan_iou 0.516ΓÇô0.642; lobes 1.18ΓÇô1.60 vs 3.906 / A designer cannot use a disconnected body; no structural, aero or manufacturing analysis is definable. / Report component census as a hard gate; reject samples with ncomp>1 or state the pipeline generates shape-like blobs only.

5. [CRITICAL] No physical scale, units or rotor state anywhere in the packet. / `regime_targets.json:regime_vector_definition`; `ldm_train.py:413`; `ldm_vae.json:res=48` / Geometry cannot be dimensioned, meshed, or compared to any aircraft; "max speed" and "hover time" are dataset labels of unspecified rotor/propulsion configuration. / Record voxel pitch, reference length and rotor treatment; express targets in engineering units.

6. [MAJOR] The design targets are empirical centroids with three of five fields free, mislabelled as intents. / `regime_targets.json:regimes.long_range_cruise.selection_rule` (p90 distance only; target = +2.209 hover, +1.146 mass, +2.445 distance) / "Long-range cruise" is a dataset corner, not a cruise design point; a designer would not accept the implied coupling. / Report the full target vector with its support set and state that unspecified fields are dataset-determined.

7. [MAJOR] Split is not family-disjoint, but is described as such. / `split_audit.json:family_disjoint=false, straddling_rows=1169, n_families=852`; `regime_targets.json:split_source` claims 743 families / The R┬▓ values gating "usable" are computed across straddling families, so surrogate quality ΓÇö and thus every S ΓÇö is inflated by construction. / Re-fit and report R┬▓ on the audit's actual disjoint subset, and use one family count.

8. [MAJOR] The surrogate cannot resolve the targets it is used to score. / `regime_targets.json:fields` R┬▓: Power_MFD 0.119, Max_Speed 0.121, Hover_Time 0.280, Mass 0.303, Distance 0.313; `r2_floor=0.0` / A z-distance goal in a space with ~0.9 residual sd does not identify a design; no per-target prediction interval is reported, so no bound can be claimed. / Report prediction intervals at each target and set a defensible `r2_floor`; state the band, not the mean.

9. [MAJOR] The same named arm has different means in two records, by more than the effects at issue. / `cond_eval.json:T2_level` endurance cond 0.689 vs `headline.json:cond_native_mean` 0.614; dash control 0.633 vs 0.685 / No frozen population; the differences (0.008ΓÇô0.056) are smaller than the between-record discrepancy (0.03ΓÇô0.09) of the same arm. / Publish one lineage-reconciled table and delete the unreconciled one.

10. [MAJOR] "CFD-informed scoring" is not what the pipeline scores with, and the CFD is physically unresolved. / `scientific-reconciliation.md:33-48` (CFD on `cond_samples.npz`, 4 geometries/arm, realized Re 269ΓÇô411 vs requested 1e5, `mesh_ok=false`) / The aerodynamic credibility a designer would weigh is absent; `aero_score.json` is not in this packet, so even that is unverifiable here. / Either supply the CFD record and a realized-Reynolds-correct case, or drop "CFD" from the scoring description.

11. [MINOR] Two contradictory reconstruction tables for the same 128-row check. / `STATUS.md:53-63` (plan-IoU 0.976, lobes 3.13/3.22, ncomp 1.48) vs `structure_loss.json:blocks.recon` (plan_iou 0.721, lobes 2.281, ncomp 4.641); `STATUS.md:22` says 5.32M params vs 7,029,473 in `ldm_vae.json` / Undermines the "latent is lossless" premise and the reader's ability to tell which checkpoint produced which figure. / Name the checkpoint per table and reconcile the parameter count.

12. [MINOR] Replicate structure is overstated. / `ldm_train.py:414` reuses one generator across regimes; `cond_train.json` has three training seeds vs `confirmation-protocol-v1.md:46` requiring six; `cond_eval.json` reports n=768 as if independent / Within-checkpoint draws are paired and cannot supply training-seed uncertainty. / Report 3 seeds as exploratory, label n=768 as draws, and add the sixth seed before any significance claim.

13. [MINOR] "Weak" band definition contradicts its own numbers. / `regime_targets.json:fields.caveat` says weak fields "explain under 10% of held-out variance", but `strength:"weak"` is assigned to R┬▓=0.280/0.121/0.119 / A reader cannot tell what threshold was applied. / State the actual band boundaries or drop the labels.

Verified: every cited key exists in the named packet file; nothing was written, executed, or retrained. Conclusion: the claim fails on point 1 alone and is triply unsupported.
