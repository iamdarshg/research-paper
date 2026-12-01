"""R9: the oracle interval under the clustering unit the design licenses.

Reviewer R9 caught that the manuscript declares the (width, seed) configuration
as its independent unit, but width is a factor we SET, not a factor we drew.
Clustering on it folds a designed main effect into the between-cluster variance
and narrows the interval. Seed is the unit the sampling design justifies: six
widths are measured per seed, so a seed-clustered analysis pools them.

This module measures both intervals and the variance decomposition from
data/oracle_ci.json, so the prose quotes numbers with a producer rather than
numbers typed from an exploratory script. R9's own figures reproduce here
exactly, which is the reason to trust the rest of the table.

Writes data/oracle_clustered.json.
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
# This module lives in gd/, so the programme root is one level up. (A script at
# the programme root needs the opposite, and getting it backwards fails here.)
PROG = os.path.dirname(HERE)
DATA = os.path.join(PROG, "data")

# Two-sided 95% t critical values for the small degrees of freedom in play.
# A table rather than scipy: the largest df needed here is 17 and an
# approximation would blur a value the prose quotes to four decimals.
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
        6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
        16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086}


def t975(df: int) -> float:
    return T975.get(df, 1.96)


def interval(values):
    n = len(values)
    mean = sum(values) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
    half = t975(n - 1) * sd / math.sqrt(n)
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "half_width": half,
        "ci95": [mean - half, mean + half],
        "values": [round(v, 6) for v in values],
    }


def sums_of_squares(rows, mean):
    by_width, by_seed = {}, {}
    for r in rows:
        by_width.setdefault(r["k"], []).append(r["a"])
        by_seed.setdefault(r["seed"], []).append(r["a"])
    ss_w = sum(len(v) * (sum(v) / len(v) - mean) ** 2 for v in by_width.values())
    ss_s = sum(len(v) * (sum(v) / len(v) - mean) ** 2 for v in by_seed.values())
    ss_t = sum((r["a"] - mean) ** 2 for r in rows)
    return ss_w, ss_s, ss_t - ss_w - ss_s, ss_t


def main() -> int:
    src = json.load(open(os.path.join(DATA, "oracle_ci.json"), encoding="utf-8"))
    rows = [{"tag": r["tag"], "k": int(r["k"]), "seed": int(r["seed"]),
             "a": float(r["A_posterior"]["mean"])} for r in src["rows"]]
    assert len(rows) == 18, len(rows)

    # (a) the cell-clustered interval the draft quoted.
    cell = interval([r["a"] for r in rows])

    # (b) seed-clustered: pool the six widths measured under each seed.
    by_seed = {}
    for r in rows:
        by_seed.setdefault(r["seed"], []).append(r["a"])
    seed_means = [sum(v) / len(v) for _, v in sorted(by_seed.items())]
    seed = interval(seed_means)

    ratio = seed["half_width"] / cell["half_width"]

    # (c) why the two differ: width is a designed factor.
    ss_w, ss_s, ss_i, ss_t = sums_of_squares(rows, cell["mean"])
    share = {"width": ss_w / ss_t, "seed": ss_s / ss_t, "interaction": ss_i / ss_t}

    # (d) the two conventions the prose must keep apart.
    pooled_sd = float(src["pooled_A"]["sd"])

    out = {
        "purpose": (
            "R9: measure the oracle interval under the unit the sampling design "
            "licenses, rather than under the (width, seed) cell which treats a "
            "designed factor as random."
        ),
        "source": "data/oracle_ci.json, A_posterior means over 24 draws per cell",
        "n_cells": len(rows),
        "widths": sorted({r["k"] for r in rows}),
        "seeds": sorted({r["seed"] for r in rows}),
        "cell_clustered": cell,
        "seed_clustered": seed,
        "seed_means": [round(m, 6) for m in seed_means],
        "seed_half_width_over_cell_half_width": ratio,
        "decomposition": {
            "ss_width": ss_w, "ss_seed": ss_s,
            "ss_interaction": ss_i, "ss_total": ss_t,
            "share_width": share["width"],
            "share_seed": share["seed"],
            "share_interaction": share["interaction"],
            "note": (
                "Width is a factor we set, so this decomposition is the reason "
                "the cell-clustered interval is too narrow: it treats an "
                "assigned factor as a random one."
            ),
        },
        "two_conventions": {
            "sd_of_eighteen_cell_means": cell["sd"],
            "pooled_sd_over_432_draws": pooled_sd,
            "note": (
                "The manuscript prints both as 'plus or minus'. They are not the "
                "same quantity and every occurrence must say which it is."
            ),
        },
        "verdict": (
            "SEED_CLUSTERED_INTERVAL_IS_THE_HONEST_ONE"
            if ratio > 1.5 else
            "THE_TWO_UNITS_AGREE_TO_WITHIN_A_HALF"
        ),
        "r9_reproduced": {
            "cell_ci": [round(v, 4) for v in cell["ci95"]],
            "seed_ci": [round(v, 4) for v in seed["ci95"]],
        },
    }

    path = os.path.join(DATA, "oracle_clustered.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True)

    print("cell-clustered  n=%d  mean %.4f  ci [%.4f, %.4f]"
          % (cell["n"], cell["mean"], cell["ci95"][0], cell["ci95"][1]))
    print("seed-clustered  n=%d  mean %.4f  ci [%.4f, %.4f]  %.2fx wider"
          % (seed["n"], seed["mean"], seed["ci95"][0], seed["ci95"][1], ratio))
    print("shares  width %.1f%%  seed %.1f%%  interaction %.1f%%"
          % (100 * share["width"], 100 * share["seed"], 100 * share["interaction"]))
    print("conventions  cell sd %.4f  pooled sd %.4f"
          % (cell["sd"], pooled_sd))
    print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())