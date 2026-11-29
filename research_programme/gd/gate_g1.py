"""G1 gate audit: does the aircraft-validity screen accept real aircraft?

The screen in CLI/aircraft_validity.py has twelve shape checks. Before treating
its verdicts on generated samples as evidence, the gate has to be shown to
ACCEPT the population it is meant to accept. If the corpus fails its own
screen, the screen is miscalibrated and a generator's failure says nothing.
"""
import json
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
REPO = os.path.dirname(PROG)
sys.path.insert(0, os.path.join(REPO, "CLI"))

from aircraft_validity import evaluate_aircraft_validity  # noqa: E402


def audit(volumes, tag, limit=None):
    n = len(volumes) if limit is None else min(limit, len(volumes))
    status = Counter()
    failed = Counter()
    per_check = Counter()
    for i in range(n):
        r = evaluate_aircraft_validity(volumes[i])
        status[r["status"]] += 1
        for c in r["failed_checks"]:
            failed[c] += 1
        for c, ok in r["checks"].items():
            per_check[c] += 0 if not ok else 1
    return {
        "tag": tag,
        "n": n,
        "pass": status.get("pass", 0),
        "fail": status.get("fail", 0),
        "pass_frac": status.get("pass", 0) / n,
        "failed_check_counts": dict(failed.most_common()),
        "check_pass_frac": {k: round(v / n, 4) for k, v in per_check.items()},
    }


def main():
    rows = []

    X = np.load(os.path.join(PROG, "data", "cache32.npy"))
    va = np.load(os.path.join(PROG, "data", "split_val.npy"))
    corpus = X[va]
    rows.append(audit(corpus, "corpus_val_32", limit=300))

    pops = np.load(os.path.join(PROG, "data", "populations_s0.npz"))
    for key in sorted(pops.keys()):
        rows.append(audit(pops[key], key, limit=64))

    out = os.path.join(PROG, "data", "gate_g1.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"rows": rows}, f, indent=1)

    print(f"{'population':<26} {'n':>4} {'pass':>5} {'pass%':>7}")
    for r in rows:
        print(f"{r['tag']:<26} {r['n']:>4} {r['pass']:>5} {100*r['pass_frac']:>6.1f}%")
    print("\ncorpus failed checks:", rows[0]["failed_check_counts"])
    print("corpus check pass frac:", json.dumps(rows[0]["check_pass_frac"], indent=1))
    print("\nwrote", out)


if __name__ == "__main__":
    main()