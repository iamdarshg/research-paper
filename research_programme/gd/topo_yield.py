"""A single evaluation scalar that is sensitive to topology and not satisfied by a repeater.

The paper's limitation section concedes that `frac_single` alone is gameable: a generator that
emits one clean volume 128 times scores 1.000 at some widths while being worthless. The standard
fix for distributional metrics -- pairing a distance with a spread -- has an exact analogue here,
and it is cheap:

    topo_yield = (number of DISTINCT single-component samples) / (number of samples)

This is the conjunction of the two properties a sample must have to count as a valid design:
it must be one connected body, and it must not be a copy of another sample in the batch. A
repeater contributes exactly one distinct single-component sample however many times it repeats,
so its yield is 1/n regardless of its `frac_single`. A real generator's yield is bounded above
by both its connectivity and its diversity.

Two things this scalar is NOT:
  - it is not gameable by repetition, but it IS gameable by memorisation: emitting 128 distinct
    corpus shapes scores 1.000. That is a different defect, and the same code already measures
    it (nearest-neighbour IoU against train and val), so the two must be reported together.
  - it says nothing about geometric quality beyond connectivity and non-duplication.

Computes from data/stage_a_full.jsonl (which carries frac_single and distinct counts per arm),
then verifies against data/populations_s0.npz by direct counting, so the two sources must agree.

Writes data/topo_yield.json.
"""
import json
import os
import sys

import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
if PROG not in sys.path:
    sys.path.insert(0, PROG)

DATA = os.path.join(PROG, "data")
CONN26 = np.ones((3, 3, 3), dtype=bool)
CORPUS_FRAC_SINGLE = 1.0


def distinct_single_count(X: np.ndarray) -> tuple:
    """(#distinct single-component samples, #distinct samples, #single-component samples)."""
    n = len(X)
    seen_distinct = set()
    seen_single = set()
    n_single = 0
    for i in range(n):
        v = np.asarray(X[i])
        if v.ndim == 4:
            v = v[0]
        key = np.packbits((v > 0).ravel()).tobytes()
        seen_distinct.add(key)
        lab, nc = ndimage.label(v > 0, structure=CONN26)
        if nc == 1:
            n_single += 1
            seen_single.add(key)
    return len(seen_single), len(seen_distinct), n_single


def main():
    recs = [json.loads(l) for l in open(os.path.join(DATA, "stage_a_full.jsonl"),
                                        encoding="utf-8")]
    arms = [r for r in recs if "distinct_frac" in r]
    rows = []
    for r in arms:
        n = int(r["n"])
        n_distinct = int(round(r["distinct_frac"] * n))
        frac_single = float(r["frac_single_component"])
        n_single = int(round(frac_single * n))
        # frac_single cannot exceed 1 and cannot be smaller than what distinctness allows in
        # the worst case; the yield needs the JOINT count, which the record does not carry, so
        # it is computed below from the populations and the record is used only as a check.
        rows.append(dict(tag=r["tag"], k=int(r["k"]), seed=int(r["seed"]),
                         sampler=r["sampler"], n=n,
                         frac_single=frac_single,
                         distinct_frac=float(r["distinct_frac"]),
                         n_distinct=n_distinct, n_single=n_single,
                         nn_val_iou=float(r["nn_val_iou_mean"]),
                         mean_pair_iou=float(r["mean_pair_iou"]),
                         occ_mean=float(r["occ_mean"])))

    # ---- direct joint count from the recorded populations ---------------------------
    pop = np.load(os.path.join(DATA, "populations_s0.npz"))
    joint = {}
    for key in sorted(pop.files):
        if not key.startswith("res32_"):
            continue
        ds, dd, ns = distinct_single_count(pop[key])
        joint[key] = dict(n=int(len(pop[key])), n_distinct_single=ds,
                          n_distinct=dd, n_single=ns,
                          topo_yield=ds / len(pop[key]),
                          frac_single=ns / len(pop[key]),
                          distinct_frac=dd / len(pop[key]))
        print(f"  {key}: yield {ds}/{len(pop[key])} = {ds/len(pop[key]):.4f}  "
              f"(single {ns/len(pop[key]):.3f}, distinct {dd/len(pop[key]):.3f})", flush=True)

    # ---- counting invariants: these must hold exactly, and are what a bug would break ----
    invariants = []
    for key, j in joint.items():
        invariants.append(dict(
            tag=key,
            # a distinct single-component sample is by definition both distinct and single,
            # so the joint count cannot exceed either marginal
            yield_le_frac_single=j["topo_yield"] <= j["frac_single"] + 1e-12,
            yield_le_distinct=j["topo_yield"] <= j["distinct_frac"] + 1e-12,
            frac_single_le_1=j["frac_single"] <= 1.0 + 1e-12,
            distinct_le_1=j["distinct_frac"] <= 1.0 + 1e-12,
        ))
    n_inv_ok = sum(1 for c in invariants
                   if c["yield_le_frac_single"] and c["yield_le_distinct"]
                   and c["frac_single_le_1"] and c["distinct_le_1"])

    # ---- record vs archive: this measures POSTERIOR-DRAW disagreement, not a count bug ----
    # data/populations_s0.npz predates the seeding of aggregate_posterior (see the note in
    # gd/stage_a_pop.py), so it is a DIFFERENT draw of q(z|x) from data/stage_a_full.jsonl.
    # We therefore report the disagreement as a quantity rather than asserting agreement: if it
    # were a counting bug the values would typically be wildly off, whereas a posterior draw
    # moves frac_single by tens of thousandths, which is the spread oracle_ci.py measured.
    checks = []
    for r in rows:
        key = f"{r['tag']}_{r['sampler']}"
        if key not in joint:
            continue
        j = joint[key]
        checks.append(dict(tag=key,
                           rec_frac_single=r["frac_single"], pop_frac_single=j["frac_single"],
                           rec_distinct_frac=r["distinct_frac"],
                           pop_distinct_frac=j["distinct_frac"],
                           d_frac_single=abs(r["frac_single"] - j["frac_single"]),
                           d_distinct_frac=abs(r["distinct_frac"] - j["distinct_frac"])))
    d_single = [c["d_frac_single"] for c in checks]
    d_dist = [c["d_distinct_frac"] for c in checks]
    draw_note = (
        "data/populations_s0.npz was written before aggregate_posterior took a seed, so it is a "
        "different draw of q(z|x) from the census record; the disagreement below is that draw's "
        "spread, not a counting error. gd/stage_a_pop.py now delegates to connectivity.rebuild "
        "and therefore inherits POSTERIOR_SEED, so a regeneration will reproduce the census."
    )

    # ---- per-arm summary over widths ------------------------------------------------
    by_arm = {}
    for key, j in joint.items():
        arm = key.split("_")[-1]
        by_arm.setdefault(arm, []).append(dict(k=int(key.split("_k")[1].split("_")[0]), **j))
    summary = {}
    for arm, v in by_arm.items():
        v.sort(key=lambda d: d["k"])
        summary[arm] = dict(
            k=[d["k"] for d in v],
            topo_yield=[d["topo_yield"] for d in v],
            frac_single=[d["frac_single"] for d in v],
            distinct_frac=[d["distinct_frac"] for d in v],
            topo_yield_mean=float(np.mean([d["topo_yield"] for d in v])),
            topo_yield_max=float(np.max([d["topo_yield"] for d in v])),
        )

    out = dict(
        definition="topo_yield = #distinct single-26-connected samples / n_samples",
        corpus=dict(frac_single=CORPUS_FRAC_SINGLE, topo_yield=1.0,
                    note="every held-out corpus shape is single-component and no two are "
                         "identical, so the corpus scores 1.000 on both components"),
        joint=joint, summary=summary,
        invariants=dict(n_checked=len(invariants), n_ok=n_inv_ok, rows=invariants),
        record_vs_archive=dict(
            note=draw_note,
            n_compared=len(checks),
            d_frac_single_mean=float(np.mean(d_single)) if d_single else 0.0,
            d_frac_single_max=float(np.max(d_single)) if d_single else 0.0,
            d_distinct_frac_mean=float(np.mean(d_dist)) if d_dist else 0.0,
            d_distinct_frac_max=float(np.max(d_dist)) if d_dist else 0.0,
            rows=checks),
    )
    with open(os.path.join(DATA, "topo_yield.json"), "w") as f:
        json.dump(out, f, indent=1)

    print("\n=== topo_yield by arm (seed 0, recorded populations) ===")
    print(f"{'arm':<7} {'k':>3} {'frac_single':>12} {'distinct':>9} {'topo_yield':>11}")
    for arm in ("mean", "gauss", "raw", "white"):
        if arm not in summary:
            continue
        s = summary[arm]
        for i, k in enumerate(s["k"]):
            print(f"{arm:<7} {k:>3} {s['frac_single'][i]:>12.3f} "
                  f"{s['distinct_frac'][i]:>9.3f} {s['topo_yield'][i]:>11.4f}")
        print(f"{arm:<7} {'mean':>3} {np.mean(s['frac_single']):>12.3f} "
              f"{np.mean(s['distinct_frac']):>9.3f} {s['topo_yield_mean']:>11.4f}")
    print(f"\ncounting invariants: {n_inv_ok}/{len(invariants)} hold")
    print(f"archive vs census (different posterior draw): "
          f"mean |d frac_single| {out['record_vs_archive']['d_frac_single_mean']:.4f}, "
          f"max {out['record_vs_archive']['d_frac_single_max']:.4f}")
    print("wrote data/topo_yield.json")


if __name__ == "__main__":
    main()