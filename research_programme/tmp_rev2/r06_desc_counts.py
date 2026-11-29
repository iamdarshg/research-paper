"""PROBE D part 2: exact per-descriptor check of the paper's "ten of the eleven move".

The paper (main.tex:868) says: "With it removed, ten of the eleven move: rotor radius by 1.04
voxels on average ... At both grids all eleven move."  The committed artefact reports
11/11 for all three settings.  Print the exact per-descriptor frac_identical so the
mismatch is quotable.
"""
import json
import os

PROG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = json.load(open(os.path.join(PROG, "data", "descriptor_ablation.json")))
POST = A["post_reduction_names"]
PRE = A["pre_reduction_names"]
print("POST_REDUCTION:", POST)
print("PRE_REDUCTION :", PRE)
for tag, sec in (("arms(32^3,3005)", A["arms"]),
                 ("synth32", A["synthetic"]["res32"]),
                 ("synth48", A["synthetic"]["res48"])):
    print(f"\n=== {tag}  n={sec.get('n_samples', sec.get('n_fragmented'))}")
    print(f"{'descriptor':<12} {'ship id':>8} {'ship mean|d|':>13} {'nr id':>8} {'nr mean|d|':>12} {'nr max|d|':>11}")
    for k in POST + PRE:
        s, r = sec["shipped"][k], sec["no_reduction"][k]
        print(f"{k:<12} {s['frac_identical']:>8.3f} {s['mean_abs_delta']:>13.6f} "
              f"{r['frac_identical']:>8.3f} {r['mean_abs_delta']:>12.6f} {r['max_abs_delta']:>11.6f}")
    moved = [k for k in POST if sec["no_reduction"][k]["frac_identical"] < 1.0]
    print(f"POST descriptors that move without reduction: {len(moved)}/{len(POST)}")
    print("shipped POST descriptors not identical in 100%:",
          [k for k in POST if sec["shipped"][k]["frac_identical"] < 1.0])