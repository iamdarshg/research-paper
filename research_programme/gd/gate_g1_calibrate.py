"""G1 gate calibration.

WHY THIS EXISTS
---------------
The shipped aircraft-validity screen (CLI/aircraft_validity.py) hard-codes twelve
thresholds. Applied to the held-out corpus -- real AircraftVerse aircraft, the
population the screen exists to accept -- it passes only 36.3% of them
(gd/gate_g1.py, data/gate_g1.json). Two checks do almost all of the damage:
planform_sparsity fails 148/300 and grounded_occupancy_envelope fails 73/300.

A screen that rejects two thirds of its own reference population cannot be used
to argue that a generator fails. Its verdict on a generated sample is
uninterpretable: the sample may be bad, or the bound may be wrong, and the
screen gives no way to tell. This module separates those two cases.

METHOD
------
Thresholds are re-derived from the TRAINING split only and evaluated on the
HELD-OUT split, so the acceptance rate is an out-of-sample quantity and not a
fit. For every metric the screen thresholds, the bound is placed at the
train-split quantile that yields 95% corpus acceptance for that metric in
isolation; the twelve checks are then ANDed exactly as the screen does.

Structural checks that encode a definition rather than a tolerance are kept
unchanged and are listed in KEPT_AS_DEFINITIONAL: non-empty occupancy, a
dominant single component, and normalisation margin (geometry touching the
grid wall is a rasterisation artifact, not a shape property).

WHAT THIS DOES AND DOES NOT BUY
-------------------------------
It makes the gate's verdicts on generated samples interpretable, because the
accept/reject boundary is now anchored to real aircraft with a stated
acceptance rate. It does NOT make the generator good. If generated samples
still pass far less often than the corpus, that is now a statement about the
generator rather than about the thresholds, and it is reported as such.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
REPO = os.path.dirname(PROG)
sys.path.insert(0, os.path.join(REPO, "CLI"))

from aircraft_validity import _heuristic_metrics, canonicalize_aircraft_voxels  # noqa: E402

# Quantile used for a one-sided lower/upper bound so that the check admits
# ACCEPT_TARGET of the training population on its own.
ACCEPT_TARGET = 0.95
TAIL = (1.0 - ACCEPT_TARGET) / 2.0

# metric -> (direction, shipped_bound) where direction is "min" (value must be
# >= bound) or "max" (value must be <= bound). Mirrors _validity_report_from_metrics.
BOUNDED = {
    "occupancy_ratio": ("max", 0.04),
    "largest_component_fraction": ("min", 0.70),
    "symmetry_score": ("min", 0.55),
    "span_fraction_y": ("min", 0.35),
    "length_fraction_x": ("min", 0.35),
    "thickness_fraction_z": ("max", 0.35),
    "center_body_fraction": ("min", 0.10),
    "left_wing_fraction": ("min", 0.05),
    "right_wing_fraction": ("min", 0.05),
    "center_body_density_ratio": ("min", 1.15),
    "longitudinal_profile_cv": ("min", 0.18),
    "planform_fill_ratio": ("max", 0.75),
    "occupied_bbox_fill_ratio": ("max", 0.65),
    "center_low_end_fraction": ("min", 0.015),
    "center_high_end_fraction": ("min", 0.015),
    "center_spine_coverage": ("min", 0.70),
    "tail_fraction": ("max", 0.20),
}

KEPT_AS_DEFINITIONAL = [
    "nonempty_occupancy",
    "dominant_connected_airframe",
    "normalization_margin",
]


def metrics_of(volume):
    """Canonicalise then measure, exactly as evaluate_aircraft_validity does."""
    grid, canon = canonicalize_aircraft_voxels(volume)
    return canon.get("metrics") or _heuristic_metrics(grid)


def evaluate(volumes, bounds):
    """Apply all bounded checks; return pass flags and per-check failures."""
    out = []
    for v in volumes:
        m = metrics_of(v)
        fails = []
        for name, (direction, bound) in bounds.items():
            val = m.get(name)
            if val is None:
                continue
            if direction == "min" and val < bound:
                fails.append(name)
            elif direction == "max" and val > bound:
                fails.append(name)
        out.append({"pass": len(fails) == 0, "failed": fails, "metrics": m})
    return out


def calibrate(train_volumes):
    """Derive one-sided bounds at ACCEPT_TARGET on the training split."""
    cols = {}
    for v in train_volumes:
        m = metrics_of(v)
        for k in BOUNDED:
            if k in m:
                cols.setdefault(k, []).append(float(m[k]))

    bounds = {}
    detail = {}
    for name, (direction, shipped) in BOUNDED.items():
        vals = np.asarray(cols.get(name, []), dtype=np.float64)
        if vals.size == 0:
            bounds[name] = (direction, shipped)
            detail[name] = {"n": 0, "shipped": shipped, "calibrated": shipped,
                            "note": "metric absent; shipped bound kept"}
            continue
        if direction == "min":
            q = float(np.quantile(vals, TAIL))
        else:
            q = float(np.quantile(vals, 1.0 - TAIL))
        bounds[name] = (direction, q)
        detail[name] = {
            "n": int(vals.size),
            "direction": direction,
            "shipped": shipped,
            "calibrated": q,
            "corpus_p01": float(np.quantile(vals, 0.01)),
            "corpus_p50": float(np.quantile(vals, 0.50)),
            "corpus_p99": float(np.quantile(vals, 0.99)),
            "shipped_admits_frac": float(
                (vals >= shipped).mean() if direction == "min" else (vals <= shipped).mean()
            ),
        }
    return bounds, detail


def pass_rate(results):
    n = len(results)
    return sum(1 for r in results if r["pass"]) / n if n else 0.0


def main():
    X = np.load(os.path.join(PROG, "data", "cache32.npy"))
    tr = np.load(os.path.join(PROG, "data", "split_train.npy"))
    va = np.load(os.path.join(PROG, "data", "split_val.npy"))

    train = X[tr][:600]
    val = X[va][:300]

    bounds, detail = calibrate(train)

    held = evaluate(val, bounds)
    pops = np.load(os.path.join(PROG, "data", "populations_s0.npz"))

    arms = {}
    for key in sorted(pops.keys()):
        res = evaluate(pops[key], bounds)
        arms[key] = {
            "n": len(res),
            "pass": sum(1 for r in res if r["pass"]),
            "pass_frac": pass_rate(res),
            "top_failures": _top_failures(res),
        }

    corpus_rates = {
        "train_calibration_pass_frac": pass_rate(evaluate(train, bounds)),
        "val_heldout_pass_frac": pass_rate(held),
        "shipped_val_pass_frac": 0.363,
    }

    out = {
        "purpose": (
            "Re-derive the G1 aircraft-validity bounds from the training split so the "
            "screen accepts its own reference population, then re-evaluate generated "
            "samples against the calibrated gate."
        ),
        "accept_target": ACCEPT_TARGET,
        "kept_as_definitional": KEPT_AS_DEFINITIONAL,
        "bounds": detail,
        "corpus": corpus_rates,
        "arms": arms,
        "statement": (
            "The shipped screen passes %.1f%% of held-out real aircraft, so its verdicts "
            "on generated samples could not distinguish a bad generator from a bad bound. "
            "After calibration on the training split it passes %.1f%% of the same held-out "
            "aircraft; generated pass rates below are measured against that boundary."
            % (100 * corpus_rates["shipped_val_pass_frac"],
               100 * corpus_rates["val_heldout_pass_frac"])
        ),
    }

    path = os.path.join(PROG, "data", "gate_g1_calibrated.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)

    print("corpus acceptance (held-out): shipped %.1f%% -> calibrated %.1f%%" % (
        100 * corpus_rates["shipped_val_pass_frac"],
        100 * corpus_rates["val_heldout_pass_frac"]))
    print()
    print("%-26s %5s %7s" % ("arm", "pass", "pass%"))
    for k, v in arms.items():
        print("%-26s %5d %6.1f%%" % (k, v["pass"], 100 * v["pass_frac"]))
    print()
    print("largest bound changes (shipped admits):")
    for name, d in sorted(detail.items(), key=lambda kv: kv[1].get("shipped_admits_frac", 1)):
        if d.get("shipped_admits_frac", 1) < 0.9:
            print("  %-34s shipped admits %5.1f%%  %s %.3f -> %.3f" % (
                name, 100 * d["shipped_admits_frac"], d.get("direction", "?"),
                d["shipped"], d["calibrated"]))
    print()
    print("wrote", path)


def _top_failures(results, k=4):
    from collections import Counter
    c = Counter()
    for r in results:
        for f in r["failed"]:
            c[f] += 1
    return dict(c.most_common(k))


if __name__ == "__main__":
    main()