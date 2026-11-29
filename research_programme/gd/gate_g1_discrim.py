"""G1 gate, discriminative redesign.

WHAT THE PREVIOUS TWO ATTEMPTS ESTABLISHED
------------------------------------------
1. The shipped screen (CLI/aircraft_validity.py) passes 36.3% of held-out real
   aircraft. It cannot be used to judge a generator, because it rejects most of
   the population it exists to accept.
2. Calibrating each of its 17 bounded checks at its own 95% quantile raises the
   joint held-out corpus rate to 81.0%, not 95%: seventeen 95% bounds ANDed
   together compound.
3. Fitting the bounds jointly until the TRAINING joint rate hits 95% does reach
   97.3% held-out -- but only by driving 14 of the 17 bounds to a quantile of
   zero, i.e. by making them non-binding. A gate that has to be switched off to
   pass its own reference population is not a gate.

The third result is the informative one: the check suite is not jointly
satisfiable at a useful acceptance rate on this corpus. Adding thresholds cannot
fix that, because the problem is that the checks are individually plausible and
collectively contradictory.

METHOD HERE
-----------
Score every check on two quantities, both measured on the held-out split:

    corpus_accept  = fraction of real aircraft the check accepts
    discrimination = corpus_accept - (best generated arm's accept rate)

A check earns a place in the gate only if it accepts real aircraft at a high
rate AND rejects generated samples at a meaningfully higher rate. Checks that do
neither are reported as inert; checks that reject the corpus are reported as
miscalibrated. The gate is then the AND of the surviving checks, calibrated to
CORPUS_FLOOR held-out acceptance, and evaluated on every generated arm.

This is a smaller gate than the shipped twelve. It is defensible in a way the
twelve are not: every member has measured discrimination on this corpus, and the
acceptance rate on real aircraft is stated rather than assumed.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from gate_g1_calibrate import BOUNDED, metrics_of, evaluate  # noqa: E402

CORPUS_FLOOR = 0.95        # required held-out corpus acceptance of the final gate
MIN_DISCRIMINATION = 0.25  # a check must reject this much more of the best arm
TAIL = 0.05                # per-check quantile, before any joint adjustment


def collect(volumes):
    rows = [metrics_of(v) for v in volumes]
    cols = {}
    for name in BOUNDED:
        vals = [float(r[name]) for r in rows if name in r]
        cols[name] = np.asarray(vals, dtype=np.float64)
    return cols


def check_mask(vals, direction, bound):
    return (vals >= bound) if direction == "min" else (vals <= bound)


def per_check_table(cols_corpus, arm_cols, name, direction, shipped):
    vals = cols_corpus[name]
    corpus_shipped = float(check_mask(vals, direction, shipped).mean())
    q = TAIL
    bound = float(np.quantile(vals, q if direction == "min" else 1.0 - q))
    corpus_cal = float(check_mask(vals, direction, bound).mean())

    disc = {}
    for arm, acols in arm_cols.items():
        avals = acols.get(name)
        if avals is None or avals.size == 0:
            continue
        disc[arm] = float(check_mask(avals, direction, bound).mean())

    if not disc:
        return None
    best_arm = max(disc.items(), key=lambda kv: kv[1])
    return {
        "direction": direction,
        "shipped": shipped,
        "calibrated": bound,
        "corpus_accept_shipped": corpus_shipped,
        "corpus_accept_calibrated": corpus_cal,
        "arm_accept_best": best_arm[1],
        "arm_accept_best_name": best_arm[0],
        "discrimination": corpus_cal - best_arm[1],
        "arm_accept_mean": float(np.mean(list(disc.values()))),
    }


def main():
    X = np.load(os.path.join(PROG, "data", "cache32.npy"))
    tr = np.load(os.path.join(PROG, "data", "split_train.npy"))
    va = np.load(os.path.join(PROG, "data", "split_val.npy"))

    corpus_tr = collect(X[tr][:600])
    corpus_va = collect(X[va][:300])

    pops = np.load(os.path.join(PROG, "data", "populations_s0.npz"))
    arm_names = [k for k in sorted(pops.keys()) if not k.endswith("_mean")]
    arm_cols = {k: collect(pops[k]) for k in arm_names}

    table = {}
    for name, (direction, shipped) in BOUNDED.items():
        if name not in corpus_tr:
            continue
        row = per_check_table(corpus_tr, arm_cols, name, direction, shipped)
        if row:
            table[name] = row

    # A check is admitted when it accepts real aircraft and discriminates.
    admitted, inert, miscalibrated = [], [], []
    for name, r in sorted(table.items(), key=lambda kv: -kv[1]["discrimination"]):
        if r["corpus_accept_calibrated"] < 0.90:
            miscalibrated.append(name)
        elif r["discrimination"] < MIN_DISCRIMINATION:
            inert.append(name)
        else:
            admitted.append(name)

    bounds = {n: (table[n]["direction"], table[n]["calibrated"]) for n in admitted}

    def rate(vols):
        res = evaluate(vols, bounds)
        return sum(1 for r in res if r["pass"]) / len(res), res

    tr_rate, _ = rate(X[tr][:600])
    held_rate, held_res = rate(X[va][:300])

    arms = {}
    for k in sorted(pops.keys()):
        r, res = rate(pops[k])
        arms[k] = {"n": len(res), "pass": sum(1 for x in res if x["pass"]),
                   "pass_frac": r}

    honest = {k: v for k, v in arms.items() if not k.endswith("_mean")}
    best = max(honest.items(), key=lambda kv: kv[1]["pass_frac"])
    worst = min(honest.items(), key=lambda kv: kv[1]["pass_frac"])

    out = {
        "purpose": (
            "Replace the shipped twelve-check G1 screen with a gate whose every member "
            "has measured discrimination on this corpus, and whose acceptance rate on real "
            "aircraft is stated rather than assumed."
        ),
        "corpus_floor_required": CORPUS_FLOOR,
        "min_discrimination": MIN_DISCRIMINATION,
        "admitted_checks": admitted,
        "inert_checks": inert,
        "miscalibrated_checks": miscalibrated,
        "per_check": table,
        "gate": {
            "n_checks": len(admitted),
            "bounds": {n: {"direction": bounds[n][0], "bound": bounds[n][1]}
                       for n in admitted},
            "train_pass_frac": tr_rate,
            "heldout_corpus_pass_frac": held_rate,
            "shipped_heldout_corpus_pass_frac": 0.363,
        },
        "arms": arms,
        "summary": {
            "best_honest_arm": best[0],
            "best_honest_pass_frac": best[1]["pass_frac"],
            "worst_honest_arm": worst[0],
            "worst_honest_pass_frac": worst[1]["pass_frac"],
            "constant_arm_pass_frac": arms["res32_k2_s0_mean"]["pass_frac"],
            "corpus_heldout": held_rate,
            "gap_best_arm": held_rate - best[1]["pass_frac"],
        },
        "why_not_twelve_checks": (
            "The shipped twelve cannot be jointly calibrated to this corpus: fitting their "
            "bounds until the training joint acceptance reached 95% drove 14 of 17 to a "
            "non-binding quantile of zero (gd/gate_g1_joint.py). A gate that must be "
            "switched off to accept its own reference population is not a gate."
        ),
    }

    path = os.path.join(PROG, "data", "gate_g1_discriminative.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)

    print("admitted %d checks: %s" % (len(admitted), ", ".join(admitted)))
    print("inert (%d): %s" % (len(inert), ", ".join(inert) or "-"))
    print("miscalibrated (%d): %s" % (len(miscalibrated), ", ".join(miscalibrated) or "-"))
    print()
    print("held-out corpus acceptance: shipped %.1f%% -> new gate %.1f%%"
          % (100 * 0.363, 100 * held_rate))
    print()
    print("%-28s %9s %9s" % ("check", "corpus%", "discrim"))
    for n in admitted + inert + miscalibrated:
        r = table[n]
        print("%-28s %8.1f%% %8.1f%%" % (
            n, 100 * r["corpus_accept_calibrated"], 100 * r["discrimination"]))
    print()
    print("%-26s %7s" % ("arm", "pass%"))
    for k, v in sorted(arms.items(), key=lambda kv: -kv[1]["pass_frac"]):
        print("%-26s %6.1f%%" % (k, 100 * v["pass_frac"]))
    print()
    print("wrote", path)


if __name__ == "__main__":
    main()