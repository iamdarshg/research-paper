"""Determine the TRUE generative dimension of the AircraftVerse corpus from its
procedural specification, rather than inferring it from voxels.

Why this matters
----------------
The corpus is not a set of hand-designed aircraft: it was produced by an
AircraftVerse component-assembly generator with a finite parameter set. If the
generator's degrees of freedom can be recovered from the manifest, then the
intrinsic dimension of the design family is *known*, and any kNN estimate can be
checked against it instead of being trusted on its own.

Output: data/manifest_dof.json
"""
from __future__ import annotations

import json
import os
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAN = os.path.join(ROOT, "data", "aircraftverse_2k", "aircraftverse_manifest.jsonl")
OUT = os.path.join(ROOT, "research_programme", "data", "manifest_dof.json")


def main():
    recs = []
    with open(MAN) as fh:
        for line in fh:
            if line.strip():
                recs.append(json.loads(line))
    print("records", len(recs))

    # what top-level keys exist?
    keys = Counter()
    for r in recs:
        keys.update(r.keys())
    print("top-level keys:", dict(keys))

    sample = recs[0]
    for k, v in sample.items():
        if isinstance(v, dict):
            print(f"  {k}: dict keys={list(v.keys())[:12]}")
        elif isinstance(v, list):
            print(f"  {k}: list len={len(v)}")
        else:
            print(f"  {k}: {type(v).__name__} = {str(v)[:120]}")

    # ---- component census -------------------------------------------------
    comp_types = Counter()
    comp_choices = defaultdict(Counter)
    n_components = []
    for r in recs:
        comps = r.get("design_spec", {}).get("components", [])
        n_components.append(len(comps))
        for c in comps:
            ct = c.get("component_type")
            cc = c.get("component_choice")
            comp_types[ct] += 1
            if ct and cc:
                comp_choices[ct][cc] += 1

    print("\ncomponent_type census (total instances):")
    for t, n in comp_types.most_common(40):
        print(f"  {t:26s} {n:6d}   distinct choices={len(comp_choices[t])}")

    # ---- degrees of freedom ----------------------------------------------
    # Each distinct (component_type) present contributes: presence + choice +
    # count + placement. We report the *categorical* freedom exactly, and the
    # continuous placement freedom structurally.
    dof_cat = 0
    detail = {}
    for t, cnt in comp_choices.items():
        n_ch = len(cnt)
        if n_ch > 1:
            dof_cat += n_ch - 1
        detail[t] = {"distinct_choices": n_ch, "instances": comp_types[t],
                     "top": cnt.most_common(3)}

    # arm count is the dominant discrete DoF; read it off the descriptor analysis
    arm_path = os.path.join(ROOT, "research_programme", "data", "arm_histogram.json")
    arm_hist = json.load(open(arm_path)) if os.path.exists(arm_path) else {}

    out = {
        "n_records": len(recs),
        "n_components_mean": float(sum(n_components) / len(n_components)),
        "n_components_min": int(min(n_components)),
        "n_components_max": int(max(n_components)),
        "component_types": dict(comp_types),
        "component_choices": {t: dict(c) for t, c in comp_choices.items()},
        "dof_categorical_variable_choices": dof_cat,
        "dof_detail": detail,
        "arm_histogram": arm_hist,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"\ncategorical DoF (sum over types of choices-1) = {dof_cat}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()