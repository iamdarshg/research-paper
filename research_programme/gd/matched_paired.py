"""The matched-occupancy comparison, tested PAIRED.

Why this exists. Section sec:matched compares two deficits -- the oracle's against the
corpus before the occupancy sweep and after it -- by asking whether their intervals
overlap. Both deficits are read off the SAME 128 generated samples at seed 0, so the two
estimates are dependent, and subtracting interval bounds treats them as independent.
Two things follow, and both are measured here rather than asserted:

  1. The five-cluster percentile bootstrap is too narrow for this purpose, because the
     split-half reliability of frac_single at n = 128 (recorded in
     data/topo_stats.json, matched_occupancy.held_out_control) is larger than the
     between-cluster spread of the five matched deficits. Noise inside each number
     exceeds the spread across numbers.

  2. The correct instrument for "did matching move it" is the paired per-width
     difference, which cancels the shared sampling error. It is computed here from the
     artefacts, independently of gd/topo_stats.py: the matched deficit is re-derived
     from the raw occupancy sweep in data/repair.json by choosing, per width, the sweep
     point whose occupancy is closest to the corpus value, and the unmatched deficit is
     re-derived from data/connectivity.json at seed 0. If either re-derivation disagrees
     with the value topo_stats.py recorded, this script fails loudly rather than
     reporting a paired number built on a different population.

Output: data/matched_paired.json.

Run:  python gd/matched_paired.py
"""
from __future__ import annotations

import json
import math
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
DATA = os.path.join(PROG, "data")

# Two-sided 95% Student t, df = 4. Hard-coded so the script needs no SciPy.
T4 = 2.7764451051977987
WIDTHS = ("k4", "k8", "k16", "k32", "k64")


def load(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as fh:
        return json.load(fh)


def t_interval(values):
    n = len(values)
    mean = st.mean(values)
    sd = st.stdev(values)
    se = sd / math.sqrt(n)
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "se": se,
        "t": mean / se,
        "ci95": [mean - T4 * se, mean + T4 * se],
        "n_positive": sum(1 for v in values if v > 0),
        "values": list(values),
    }


def main():
    ts = load("topo_stats.json")
    rep = load("repair.json")
    conn = load("connectivity.json")

    corpus_occ = rep["Q1_matched_occ"]["k4"]["corpus_occ"]

    # ---- matched deficits, re-derived from the raw sweep -------------------------------
    matched = {}
    matched_thr = {}
    matched_occ = {}
    for k in WIDTHS:
        pts = rep["Q1_matched_occ"][k]["gauss"]
        best = min(pts, key=lambda p: abs(p["occ"] - corpus_occ))
        matched[k] = 1.0 - best["frac_single"]
        matched_thr[k] = best["thr"]
        matched_occ[k] = best["occ"]

    # ---- cross-check against what topo_stats.py recorded ------------------------------
    recorded = ts["matched_occupancy"]["per_k"]
    worst = 0.0
    for k in WIDTHS:
        cited = recorded[k]["gauss"]["deficit_vs_corpus"]
        worst = max(worst, abs(cited - matched[k]))
        if abs(cited - matched[k]) > 1e-9:
            raise SystemExit(
                "re-derived matched deficit for %s (%.9f) disagrees with the artefact "
                "(%.9f); refusing to report a paired test on a different population"
                % (k, matched[k], cited))

    # ---- unmatched deficits at seed 0, re-derived -------------------------------------
    unmatched = {}
    for row in conn["rows"]:
        if row["seed"] != 0:
            continue
        key = "k%d" % row["k"]
        if key in WIDTHS:
            unmatched[key] = 1.0 - row["gen"]["gauss"]["frac_single_component"]
    if sorted(unmatched) != sorted(WIDTHS):
        raise SystemExit("seed-0 rows are %s, expected %s" % (sorted(unmatched), sorted(WIDTHS)))

    # the six-width seed-0 population the paper quotes for the like-for-like closure
    seed0_all = {}
    for row in conn["rows"]:
        if row["seed"] == 0:
            seed0_all["k%d" % row["k"]] = 1.0 - row["gen"]["gauss"]["frac_single_component"]
    six = [seed0_all[k] for k in sorted(seed0_all, key=lambda t: int(t[1:]))]
    six_mean = st.mean(six)
    cited_six = ts["connectivity"]["arms"]["gauss"]["seed0_only_deficit"]["mean"]
    if abs(six_mean - cited_six) > 1e-9:
        raise SystemExit("seed-0 six-width mean %.9f != artefact %.9f" % (six_mean, cited_six))

    # ---- the paired test --------------------------------------------------------------
    diffs = [unmatched[k] - matched[k] for k in WIDTHS]
    paired = t_interval(diffs)

    # closure expressed against the six-width seed-0 reference, matching the prose
    closure_abs = six_mean - st.mean([matched[k] for k in WIDTHS])
    closure_pct = closure_abs / six_mean * 100.0

    # ---- is the five-cluster bootstrap interval too narrow? ----------------------------
    hcv = ts["matched_occupancy"]["held_out_control"]
    split_half_sd = [r["split_half_sd"] for r in hcv["rows"]
                     if r["key"].endswith("_gauss") and int(r["key"].split("_k")[1].split("_")[0]) in (4, 8, 16, 32, 64)]
    mean_split_half_sd = st.mean(split_half_sd)
    between_cluster_sd = st.stdev([matched[k] for k in WIDTHS])
    ratio = mean_split_half_sd / between_cluster_sd

    width_ok = True
    out = {
        "_purpose": "paired test of the matched-occupancy effect; see module docstring",
        "_inputs": ["data/topo_stats.json", "data/repair.json", "data/connectivity.json"],
        "_derivation": {
            "matched": "per width, the Q1 sweep point whose occupancy is closest to corpus",
            "unmatched": "data/connectivity.json, seed 0, gaussian arm, 1 - frac_single",
            "paired": "per-width difference, Student t interval, df = n - 1 = 4",
        },
        "res": 32,
        "nsamp": 128,
        "corpus_occ": corpus_occ,
        "per_width": {
            k: {
                "unmatched_deficit": unmatched[k],
                "matched_deficit": matched[k],
                "difference": unmatched[k] - matched[k],
                "matched_thr": matched_thr[k],
                "matched_occ": matched_occ[k],
            }
            for k in WIDTHS
        },
        "max_abs_disagreement_with_artefact": worst,
        "paired": paired,
        "seed0_six_width_mean": six_mean,
        "closure_abs": closure_abs,
        "closure_pct": closure_pct,
        "interval_width_check": {
            "mean_split_half_sd": mean_split_half_sd,
            "between_cluster_sd": between_cluster_sd,
            "ratio": ratio,
            "interpretation": ("split-half noise inside one number exceeds the spread "
                               "across the five numbers when the ratio is above 1"),
            "noise_exceeds_spread": bool(ratio > 1.0),
        },
        "clusters_are_one_seed": True,
    }

    path = os.path.join(DATA, "matched_paired.json")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=2, sort_keys=False)
        fh.write("\n")

    print("paired per-width difference: mean %+.5f  sd %.5f  se %.5f  t(%d) = %.3f"
          % (paired["mean"], paired["sd"], paired["se"], paired["n"] - 1, paired["t"]))
    print("  95%% CI [%+.5f, %+.5f]   positive at %d of %d widths"
          % (paired["ci95"][0], paired["ci95"][1], paired["n_positive"], paired["n"]))
    print("closure against the six-width seed-0 reference: %.5f = %.2f%%"
          % (closure_abs, closure_pct))
    print("split-half sd %.5f vs between-cluster sd %.5f  ratio %.2f  (noise exceeds spread: %s)"
          % (mean_split_half_sd, between_cluster_sd, ratio, ratio > 1.0))
    print("max disagreement with the recorded matched deficits: %.2e" % worst)
    print("wrote", os.path.relpath(path, PROG))


if __name__ == "__main__":
    main()
