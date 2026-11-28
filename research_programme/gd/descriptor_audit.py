"""Aggregate descriptor shift under largest-component projection.

Purpose: check whether the "semantic destruction" verdict in data/topo_stats.json is
circular. n_comp3d MUST go to ~1 by construction (that is what the operator does), so a
verdict resting on n_comp3d alone is a tautology. This prints per-descriptor shift so the
paper can report which design-relevant descriptors actually move.
"""
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
d = json.loads((ROOT / "data" / "topo_stats.json").read_text())
pa = d["descriptor_shift"]["per_arm"]

agg = collections.defaultdict(list)
chg = collections.defaultdict(list)
for arm, v in pa.items():
    for name, st in v["per_descriptor"].items():
        agg[name].append(abs(st["delta_corpus_sd"]))
        chg[name].append(st["frac_samples_changed"])

print(f"{'descriptor':14s} {'mean|dz|':>9s} {'max|dz|':>9s} {'meanchg':>8s}")
print("-" * 44)
for n in d["descriptor_shift"]["descriptors"]:
    if n in agg:
        print(f"{n:14s} {sum(agg[n])/len(agg[n]):9.3f} {max(agg[n]):9.3f} "
              f"{sum(chg[n])/len(chg[n]):8.3f}")

# The decisive question: do the DESIGN descriptors move?
structural = ["n_arms", "rotor_r", "hub_r", "sym_score", "solidity", "ring_fill",
              "hub_fill", "n_comp3d"]
print("\nstructural descriptors only:")
for n in structural:
    if n in agg:
        print(f"  {n:12s} mean|dz|={sum(agg[n])/len(agg[n]):8.3f}  max|dz|={max(agg[n]):8.3f}"
              f"  arms_moving={sum(1 for x in agg[n] if x > 0.5)}/{len(agg[n])}")

# does ANY arm move a non-n_comp3d structural descriptor by >0.5 sd?
viol = []
for arm, v in pa.items():
    for name, st in v["per_descriptor"].items():
        if name == "n_comp3d":
            continue
        if name in structural and abs(st["delta_corpus_sd"]) > 0.5:
            viol.append((arm, name, st["delta_corpus_sd"]))
print(f"\nnon-tautological structural shifts >0.5 sd: {len(viol)}")
for x in viol:
    print("  ", x)