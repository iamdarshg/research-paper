"""Measure the family clustering behind the G1 rates (reviewer R3).

`gd/gate_g1.py` evaluates `X[va][:300]`, and `va` is a SORTED index array, so the first 300
held-out shapes are not a random sample of the corpus: they are the 300 lowest corpus indices
in the validation split, and corpus index order follows the source dataset. This script
measures how many geometry families those 300 shapes actually span, and how much wider a
family-clustered interval is than the binomial interval the paper implicitly relies on.
"""

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data")
REPO = os.path.dirname(HERE)

import sys

sys.path.insert(0, os.path.join(REPO, "CLI"))
from aircraft_validity import evaluate_aircraft_validity  # noqa: E402

N_SHAPES = 300
N_BOOT = 4000
SEED = 20261201


def main() -> int:
    fam = np.load(os.path.join(DATA, "families_32.npy"))
    import sys as _sys
    if HERE not in _sys.path:
        _sys.path.insert(0, HERE)
    from gd.splits import load_split  # noqa: E402
    val = load_split("val", 32)
    cache = np.load(os.path.join(DATA, "cache32.npy"))

    # Exactly how gd/gate_g1.py selects and evaluates its cohort.
    cohort = val[:N_SHAPES]
    assert len(cohort) == N_SHAPES, "validation split shorter than the evaluated cohort"
    verdicts = [
        evaluate_aircraft_validity(cache[i])["status"] == "pass" for i in cohort
    ]

    fam_of = fam[cohort]
    uniq, counts = np.unique(fam_of, return_counts=True)
    n_families = int(len(uniq))
    largest = int(counts.max())
    largest_share = float(counts.max() / len(cohort))
    largest_family = int(uniq[np.argmax(counts)])

    # The per-shape verdicts the screen produces for this cohort, recomputed rather than
    # read from gate_g1.json, which stores only aggregate counts.
    hits = np.array([1.0 if v else 0.0 for v in verdicts], dtype=float)
    assert len(hits) == N_SHAPES, "verdict vector does not match the cohort"

    p_hat = float(hits.mean())

    # Naive binomial (what a random-sample reading would quote).
    se = float(np.sqrt(p_hat * (1.0 - p_hat) / len(hits)))
    naive = (max(0.0, p_hat - 1.96 * se), min(1.0, p_hat + 1.96 * se))

    # Family-clustered bootstrap: resample FAMILIES with replacement, carrying all their shapes.
    rng = np.random.default_rng(SEED)
    by_family = {int(f): hits[fam_of == f] for f in uniq}
    keys = list(by_family)
    boots = np.empty(N_BOOT)
    for b in range(N_BOOT):
        pick = rng.choice(len(keys), size=len(keys), replace=True)
        pooled = np.concatenate([by_family[keys[i]] for i in pick])
        boots[b] = pooled.mean()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    cluster = (float(lo), float(hi))
    width_ratio = float((hi - lo) / (naive[1] - naive[0])) if naive[1] > naive[0] else float("nan")

    # Design effect: how many independent shapes the clustered cohort is worth.
    eff_n = float(len(hits) / (width_ratio ** 2)) if width_ratio == width_ratio else float("nan")

    top = sorted(
        (
            {"family": int(f), "shapes": int(c), "share": float(c / len(cohort)),
             "pass_frac": float(by_family[int(f)].mean())}
            for f, c in zip(uniq, counts)
        ),
        key=lambda r: -r["shapes"],
    )

    # Design effect and effective n, two ways. The one-way random-effects ICC weights
    # clusters equally, which understates dependence when one cluster holds most of the
    # shapes; the Kish bound uses the family sizes alone. Both are reported because neither
    # is the right answer on its own.
    sizes = counts.astype(float)
    m_bar = float(sizes.mean())
    grand = p_hat
    between = float(sum(s * (by_family[int(f)].mean() - grand) ** 2
                        for f, s in zip(uniq, sizes))) / (n_families - 1)
    # Each element is a 1-D array of 0/1 verdicts; subtract that family's own mean.
    within = float(sum(((by_family[int(f)] - by_family[int(f)].mean()) ** 2).sum()
                       for f in uniq))
    within /= (len(hits) - n_families)
    m0 = (len(hits) - (sizes ** 2).sum() / len(hits)) / (n_families - 1)
    icc1 = float((between - within) / (between + (m0 - 1.0) * within)) if between + (m0 - 1.0) * within else 0.0
    deff = float(1.0 + (m_bar - 1.0) * icc1)
    kish = float((sizes.sum() ** 2) / (sizes ** 2).sum())

    out = {
        "purpose": "R3: the 300-shape G1 cohort is not a random sample; measure its clustering",
        "cohort_source": "X[va][:300] where va is the sorted validation index array",
        "n": int(len(cohort)),
        "n_shapes": int(len(cohort)),
        "pass": int(hits.sum()),
        "accept_rate": p_hat,
        "n_families": n_families,
        "largest_family": largest_family,
        "largest_family_shapes": largest,
        "largest_family_share": largest_share,
        "top3_share": float(sum(c for c in sorted(counts, reverse=True)[:3]) / len(cohort)),
        "top_three_share": float(sum(c for c in sorted(counts, reverse=True)[:3]) / len(cohort)),
        "pass_frac": p_hat,
        "naive_ci95": [float(naive[0]), float(naive[1])],
        "cluster_ci95": [cluster[0], cluster[1]],
        "width_ratio": width_ratio,
        "icc1": icc1,
        "design_effect": deff,
        "effective_n": eff_n,
        "kish_upper_bound_effective_n": kish,
        "bootstrap": {"unit": "geometry family", "resamples": N_BOOT, "seed": SEED},
        "families": top,
        "why_this_matters": (
            "A binomial interval treats the %d shapes as %d independent trials. They are not: "
            "they fall into %d families and the largest alone supplies %d of them, so the "
            "correlated failures inside a family are counted as independent evidence. The "
            "clustered interval is %0.2f times wider and the cohort is worth about %0.0f "
            "independent shapes (Kish bound from the family sizes alone: %0.0f)."
            % (len(cohort), len(cohort), n_families, largest, width_ratio, eff_n, kish)
        ),
    }
    dest = os.path.join(DATA, "gate_g1_clustered.json")
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=False)

    print("%d shapes, pass %.4f" % (len(cohort), p_hat))
    print("families %d, largest %d (%.1f%%)" % (n_families, largest, 100 * largest_share))
    print("naive   [%.4f, %.4f]" % naive)
    print("cluster [%.4f, %.4f]  %.2fx wider, effective n %.0f" % (lo, hi, width_ratio, eff_n))
    print("wrote %s" % dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())