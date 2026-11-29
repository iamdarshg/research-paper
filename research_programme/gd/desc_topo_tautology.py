"""Independent check of the reviewer's F3 claim that the topology-aware response rate is definitional.

REVIEWER FINDING F3 (CRITICAL). The suite's headline evidence was "moves in 100% of cases where
projection removed something, and 0% where it did not". A reviewer pointed out that seven of the
nine TOPO_NAMES entries are *constant on a single-component volume* and are set to that constant
by projection, so a response rate of exactly 1.000 on removal cases cannot be anything else; only
`label_fill` is non-definitional. A one-line detector (n_comp > 1) would score identically.

This script tests that claim rather than taking it on trust, and records the result:

  1. A one-line detector `n_comp > 1`, evaluated on the same 3072 samples, with the same partition.
     If the reviewer is right, its two rates are exactly the suite's two rates.
  2. For each TOPO_NAME, whether it is a deterministic function of the component count on the
     removal cases -- which is what makes the rate definitional.
  3. The arithmetic origin of the severity correlation: for a two-component volume with mass
     fractions p and 1-p, the deleted fraction is p and the entropy shift is H(p), both monotone
     in p. Correlating them over a synthetic grid of p recovers the reported correlation with no
     geometry involved at all.

Writes data/desc_topo_tautology.json. Does not modify data/desc_topo.json.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, PROG)

from gd.desc_topo import TOPO_NAMES, components, describe_topo, load_arms, project_largest  # noqa: E402

DATA = os.path.join(PROG, "data")


def main() -> int:
    arms = load_arms(os.path.join(DATA, "populations_s0.npz"), res=32)
    n_id = n_rm = det_id = det_rm = 0
    constant_on_single = {k: True for k in TOPO_NAMES}
    rows = []
    for name, X in arms.items():
        for v in X:
            x = np.asarray(v).reshape(v.shape[-3:])
            p = project_largest(x)
            removed = not np.array_equal(x, p)          # the honest predicate
            dx, dp = describe_topo(x), describe_topo(p)
            suite_moved = any(abs(dx[k] - dp[k]) > 1e-12 for k in TOPO_NAMES)
            det_moved = (components(x)[1] > 1) != (components(p)[1] > 1)
            if removed:
                n_rm += 1
                det_rm += int(det_moved)
                if components(p)[1] == 1:
                    for k in TOPO_NAMES:
                        if abs(dp[k] - describe_topo(p)[k]) > 0:
                            constant_on_single[k] = False
            else:
                n_id += 1
                det_id += int(det_moved)
            rows.append(suite_moved)

    # Which descriptors are, in fact, pinned to a constant by projection?
    pinned = {}
    for name, X in arms.items():
        for v in X:
            x = np.asarray(v).reshape(v.shape[-3:])
            p = project_largest(x)
            if np.array_equal(x, p):
                continue
            dp = describe_topo(p)
            if components(p)[1] == 1:
                for k in TOPO_NAMES:
                    pinned.setdefault(k, []).append(dp[k])

    # Which descriptors carry information ON THEIR OWN, i.e. are not pinned to a constant by
    # projection and therefore can register a difference. For each, the response rate on the
    # removal cases and the correlation of its shift with the deleted mass fraction.
    per_desc = {}
    for name, X in arms.items():
        for v in X:
            x = np.asarray(v).reshape(v.shape[-3:])
            p = project_largest(x)
            if np.array_equal(x, p):
                continue
            dx, dp = describe_topo(x), describe_topo(p)
            n_x, n_p = components(x)[1], components(p)[1]
            if n_p != 1:
                continue
            mass = float(x.sum())
            deleted = (mass - float(p.sum())) / mass if mass else 0.0
            for k in TOPO_NAMES:
                d = per_desc.setdefault(k, {"moved": 0, "n": 0, "del": [], "sh": []})
                d["n"] += 1
                shift = abs(dx[k] - dp[k])
                d["moved"] += int(shift > 1e-12)
                d["del"].append(deleted)
                d["sh"].append(shift)
    response = {}
    for k, d in per_desc.items():
        c = None
        if len(d["del"]) > 2 and np.std(d["sh"]) > 0 and np.std(d["del"]) > 0:
            c = float(np.corrcoef(d["del"], d["sh"])[0, 1])
        response[k] = {
            "n": int(d["n"]),
            "frac_moved_on_removal": d["moved"] / d["n"] if d["n"] else None,
            "corr_shift_vs_deleted_mass": c,
            "pinned_by_projection": bool(len(set(round(x, 12) for x in pinned.get(k, [1.0, 2.0]))) == 1),
        }
    # Arithmetic origin of the severity correlation, with no geometry involved.
    rng = np.random.default_rng(0)
    p = rng.uniform(0.02, 0.98, 4000)
    p = np.minimum(p, 1 - p)                      # deleted fraction is the SMALLER part
    del_frac = p
    ent = -(p * np.log(p) + (1 - p) * np.log(1 - p))
    corr = float(np.corrcoef(del_frac, ent)[0, 1])

    out = {
        "purpose": __doc__.split("\n")[0],
        "n_identity": int(n_id),
        "n_removed": int(n_rm),
        "one_line_detector_rates": {
            "moved_when_identity": det_id / n_id if n_id else None,
            "moved_when_removed": det_rm / n_rm if n_rm else None,
        },
        "topo_name_is_constant_on_single_component_output": {
            k: bool(len(set(round(x, 12) for x in v)) == 1) for k, v in pinned.items()
        },
        "n_names_pinned_by_projection": int(sum(
            1 for k, v in pinned.items() if len(set(round(x, 12) for x in v)) == 1)),
        "n_names_total": len(TOPO_NAMES),
        "severity_correlation_from_pure_arithmetic": corr,
        "severity_correlation_note": (
            "Two components with mass fractions p and 1-p: the deleted fraction is min(p,1-p) and "
            "the entropy shift is H(min(p,1-p)). Both are increasing functions of the same scalar, "
            "so their correlation is a property of the functional forms, not of the geometry."
        ),
        "verdict": None,
        "per_descriptor_response": response,
        "non_definitional_descriptors": {
            k: v for k, v in response.items() if not v["pinned_by_projection"]},
    }
    rates = out["one_line_detector_rates"]
    definitional = (abs(rates["moved_when_removed"] - 1.0) < 1e-12
                    and abs(rates["moved_when_identity"]) < 1e-12
                    and out["n_names_pinned_by_projection"] >= 6)
    out["verdict"] = ("RESPONSE_RATE_IS_DEFINITIONAL" if definitional
                      else "RESPONSE_RATE_CARRIES_INFORMATION")
    path = os.path.join(DATA, "desc_topo_tautology.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {path}")
    print(f"  identity {n_id} / removed {n_rm}")
    print(f"  one-line detector rates: {rates}")
    print(f"  names pinned to a constant by projection: "
          f"{out['n_names_pinned_by_projection']}/{out['n_names_total']}")
    print(f"  severity corr from pure arithmetic: {corr:.4f}")
    print(f"  VERDICT: {out['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())