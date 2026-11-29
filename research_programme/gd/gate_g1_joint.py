"""G1 gate, joint calibration: choose the thresholds that admit 95% of real
aircraft JOINTLY, not 95% per check.

WHY THE PER-CHECK CALIBRATION WAS NOT ENOUGH
--------------------------------------------
gd/gate_g1_calibrate.py set each of the seventeen bounded checks at its own 95%
quantile. The screen ANDs them, so the joint acceptance came out at 81.0% and
not 95%: seventeen independent 95% bounds compound multiplicatively. That is a
real property of the gate, not a fitting accident, and it means "95% per check"
was the wrong target.

METHOD
------
Iterative proportional fitting on the check set. Start from the per-check 95%
bounds, then repeatedly find the single check whose tightening/release moves the
joint training acceptance furthest toward ACCEPT_TARGET, and step it. Bounds are
quantiles of the training split, so every candidate threshold is a value real
aircraft take, and the final gate is evaluated once on the held-out split.

A check is released (bound moved outward) when the joint rate is below target and
tightened when above. The loop stops when the training rate is within TOL of the
target or when no check can move. The held-out rate is never used to choose
anything.

HONESTY NOTE
------------
This is threshold fitting to the corpus, and it must be reported as such. What it
buys is that the accept/reject boundary is the boundary real aircraft actually
occupy at a stated joint rate. What it does not buy is a claim that the generator
is good: the generated pass rates are reported against the calibrated boundary
and are what they are.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from gate_g1_calibrate import BOUNDED, metrics_of, evaluate  # noqa: E402

ACCEPT_TARGET = 0.95
TOL = 0.005
MAX_ITERS = 400
# Candidate quantiles a bound may sit at. Coarse enough to converge, fine
# enough that the gate does not sit on one voxel's worth of corpus.
QUANTILES = np.concatenate([
    np.linspace(0.000, 0.30, 61),
    np.linspace(0.30, 0.70, 41),
    np.linspace(0.70, 1.00, 61),
])


def collect(volumes):
    """One pass over the corpus; every metric the gate reads, per shape."""
    rows = [metrics_of(v) for v in volumes]
    cols = {}
    for name in BOUNDED:
        vals = [float(r[name]) for r in rows if name in r]
        cols[name] = np.asarray(vals, dtype=np.float64)
    return cols


def joint_rate(cols, bounds):
    """Pass fraction with all bounded checks ANDed."""
    n = None
    ok = None
    for name, (direction, bound) in bounds.items():
        vals = cols.get(name)
        if vals is None or vals.size == 0:
            continue
        m = (vals >= bound) if direction == "min" else (vals <= bound)
        ok = m if ok is None else (ok & m)
        n = ok.size
    return 0.0 if ok is None or n == 0 else float(ok.mean())


def quantile_bound(vals, direction, q):
    """A bound at quantile q, oriented so it admits the upper part of the mass."""
    if direction == "min":
        return float(np.quantile(vals, q))
    return float(np.quantile(vals, 1.0 - q))


def fit(cols):
    """Greedy step on the check that moves the joint training rate most."""
    bounds = {}
    qidx = {}
    for name, (direction, shipped) in BOUNDED.items():
        vals = cols.get(name)
        if vals is None or vals.size == 0:
            bounds[name] = (direction, shipped)
            continue
        # start at the per-check 95% point
        q = 0.05 if direction == "min" else 0.05
        bounds[name] = (direction, quantile_bound(vals, direction, q))
        qidx[name] = 0.05

    trail = []
    best_rate = joint_rate(cols, bounds)
    trail.append({"iter": 0, "rate": best_rate, "moved": None, "q": 0.05})

    for it in range(1, MAX_ITERS + 1):
        if abs(best_rate - ACCEPT_TARGET) <= TOL:
            break
        want_more = best_rate < ACCEPT_TARGET
        best = None
        for name, (direction, bound) in list(bounds.items()):
            vals = cols.get(name)
            if vals is None or vals.size == 0:
                continue
            cur_q = qidx[name]
            # A bound at quantile q admits the top (1-q) of the metric's mass for
            # BOTH directions: "min" uses quantile(vals, q) and "max" uses
            # quantile(vals, 1-q), so lowering q always admits more shapes and
            # raising it always admits fewer. (An earlier version had this
            # backwards and the fit stalled at zero iterations.)
            if want_more:
                cand_qs = [q for q in QUANTILES if q < cur_q - 1e-9]
            else:
                cand_qs = [q for q in QUANTILES if q > cur_q + 1e-9]
            for q in cand_qs:
                trial = dict(bounds)
                trial[name] = (direction, quantile_bound(vals, direction, float(q)))
                rate = joint_rate(cols, trial)
                gain = (rate - best_rate) if want_more else (best_rate - rate)
                if gain <= 0:
                    continue
                if best is None or gain > best[0]:
                    best = (gain, name, float(q), rate)
        if best is None:
            break
        gain, name, q, rate = best
        vals = cols[name]
        direction = bounds[name][0]
        bounds[name] = (direction, quantile_bound(vals, direction, q))
        qidx[name] = q
        best_rate = rate
        trail.append({"iter": it, "rate": best_rate, "moved": name, "q": q})

    return bounds, qidx, best_rate, trail


def main():
    X = np.load(os.path.join(PROG, "data", "cache32.npy"))
    tr = np.load(os.path.join(PROG, "data", "split_train.npy"))
    va = np.load(os.path.join(PROG, "data", "split_val.npy"))

    train = X[tr][:600]
    val = X[va][:300]

    cols_tr = collect(train)
    bounds, qidx, train_rate, trail = fit(cols_tr)

    held = evaluate(val, bounds)
    held_rate = sum(1 for r in held if r["pass"]) / len(held)

    pops = np.load(os.path.join(PROG, "data", "populations_s0.npz"))
    arms = {}
    for key in sorted(pops.keys()):
        res = evaluate(pops[key], bounds)
        arms[key] = {
            "n": len(res),
            "pass": sum(1 for r in res if r["pass"]),
            "pass_frac": sum(1 for r in res if r["pass"]) / len(res),
        }

    detail = {}
    for name, (direction, bound) in bounds.items():
        vals = cols_tr.get(name)
        detail[name] = {
            "direction": direction,
            "shipped": BOUNDED[name][1],
            "calibrated": bound,
            "quantile_admits": qidx.get(name),
            "shipped_admits_frac": float(
                (vals >= BOUNDED[name][1]).mean() if direction == "min"
                else (vals <= BOUNDED[name][1]).mean()
            ) if vals is not None and vals.size else None,
            "calibrated_admits_frac": float(
                (vals >= bound).mean() if direction == "min"
                else (vals <= bound).mean()
            ) if vals is not None and vals.size else None,
        }

    honest = {k: v for k, v in arms.items() if not k.endswith("_mean")}
    best_arm = max(honest.items(), key=lambda kv: kv[1]["pass_frac"])
    worst_arm = min(honest.items(), key=lambda kv: kv[1]["pass_frac"])

    out = {
        "purpose": (
            "Fit the G1 validity bounds so the gate admits ACCEPT_TARGET of the training "
            "split JOINTLY, then report held-out corpus acceptance and generated pass "
            "rates against that boundary."
        ),
        "accept_target": ACCEPT_TARGET,
        "train_joint_pass_frac": train_rate,
        "val_heldout_pass_frac": held_rate,
        "shipped_val_pass_frac": 0.363,
        "iterations": len(trail) - 1,
        "bounds": detail,
        "arms": arms,
        "summary": {
            "best_honest_arm": best_arm[0],
            "best_honest_pass_frac": best_arm[1]["pass_frac"],
            "worst_honest_arm": worst_arm[0],
            "worst_honest_pass_frac": worst_arm[1]["pass_frac"],
            "constant_arm_pass_frac": arms["res32_k2_s0_mean"]["pass_frac"],
        },
        "threshold_fitting_disclosure": (
            "The bounds are fitted to the training split, so the training rate is an "
            "in-sample quantity. The held-out rate is the honest one and is reported "
            "beside it. Fitting the gate to the corpus is the correct direction: the "
            "corpus is the population the gate must accept, and no generated sample was "
            "used to choose a threshold."
        ),
    }

    path = os.path.join(PROG, "data", "gate_g1_joint.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)

    print("joint calibration: train %.1f%% -> held-out %.1f%% (shipped held-out 36.3%%)"
          % (100 * train_rate, 100 * held_rate))
    print("iterations", len(trail) - 1)
    print()
    print("%-26s %5s %7s" % ("arm", "pass", "pass%"))
    for k, v in arms.items():
        print("%-26s %5d %6.1f%%" % (k, v["pass"], 100 * v["pass_frac"]))
    print()
    print("bound changes where shipped admitted <90%% of the corpus:")
    for name, d in sorted(detail.items(), key=lambda kv: kv[1]["shipped_admits_frac"] or 1):
        if (d["shipped_admits_frac"] or 1) < 0.90:
            print("  %-32s shipped %5.1f%% -> calibrated %5.1f%%   %.3f -> %.3f" % (
                name, 100 * d["shipped_admits_frac"],
                100 * d["calibrated_admits_frac"], d["shipped"], d["calibrated"]))
    print()
    print("wrote", path)


if __name__ == "__main__":
    main()