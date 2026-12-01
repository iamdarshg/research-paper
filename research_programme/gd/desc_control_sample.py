"""Find a real, quotable per-sample control for C7.

The matrix quotes "when a detached component is the largest part, descriptors do
move (arm count 12->8, rotor radius 2.12->6.40)". Neither half of that sentence
appears in any named artefact, so it cannot be checked and is withdrawn. This
producer replaces it with something a reader can open: an arm name, an index, and
what the shipped and no-reduction descriptors each report for that one volume.

Writes data/desc_control_sample.json.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
sys.path.insert(0, PROG)

from gd import desc_ablation as A  # noqa: E402
from gd.descriptors import describe  # noqa: E402

DATA = os.path.join(PROG, "data")
POST = A.POST_REDUCTION
WANT = 6


def load_arm(pop, arm, limit=120):
    arr = pop[arm]
    out = []
    for i in range(min(arr.shape[0], limit)):
        x = np.squeeze((arr[i] > 0).astype(np.uint8))
        if x.ndim == 3:
            out.append((i, x))
    return out


def main():
    noreduce = A._build_noreduce()
    pop = np.load(os.path.join(DATA, "populations_s0.npz"), allow_pickle=True)
    arms = sorted(k for k in pop.keys() if k.startswith("res32_"))
    print("arms available: %d" % len(arms))

    found = []
    probed = 0
    for arm in arms:
        for idx, x in load_arm(pop, arm):
            xp = A.largest_component(x)
            if np.array_equal(xp, x):
                continue                      # the projection is the identity here
            probed += 1
            ship_a, ship_b = describe(x), describe(xp)
            abl_a, abl_b = noreduce(x), noreduce(xp)
            ship_moved = [k for k in POST
                          if abs(float(ship_a[k]) - float(ship_b[k])) > 1e-9]
            abl_moved = [k for k in POST
                         if abs(float(abl_a[k]) - float(abl_b[k])) > 1e-9]
            if not ship_moved and len(abl_moved) >= 6:
                found.append(dict(
                    arm=arm, index=idx,
                    n_voxels=int(x.sum()), n_voxels_after=int(xp.sum()),
                    shipped_descriptors_that_move=ship_moved,
                    no_reduction_descriptors_that_move=abl_moved,
                    shipped_n_arms=float(ship_a["n_arms"]),
                    no_reduction_n_arms_before=float(abl_a["n_arms"]),
                    no_reduction_n_arms_after=float(abl_b["n_arms"]),
                    shipped_rotor_r=float(ship_a["rotor_r"]),
                    no_reduction_rotor_r_before=float(abl_a["rotor_r"]),
                    no_reduction_rotor_r_after=float(abl_b["rotor_r"]),
                ))
                if len(found) >= WANT:
                    break
        if len(found) >= WANT:
            break

    print("probed %d fragmented samples; %d qualify" % (probed, len(found)))
    for f in found:
        print("\n%s[%d]  %d -> %d voxels" % (f["arm"], f["index"],
                                             f["n_voxels"], f["n_voxels_after"]))
        print("  shipped    : %d of %d descriptors move" %
              (len(f["shipped_descriptors_that_move"]), len(POST)))
        print("  no-reduce  : %d of %d descriptors move -> %s" %
              (len(f["no_reduction_descriptors_that_move"]), len(POST),
               ", ".join(f["no_reduction_descriptors_that_move"])))
        print("  n_arms: shipped %.0f | no-reduce %.0f -> %.0f"
              % (f["shipped_n_arms"], f["no_reduction_n_arms_before"],
                 f["no_reduction_n_arms_after"]))
        print("  rotor_r: shipped %.3f | no-reduce %.3f -> %.3f"
              % (f["shipped_rotor_r"], f["no_reduction_rotor_r_before"],
                 f["no_reduction_rotor_r_after"]))

    rec = {
        "purpose": ("a per-sample control for C7 that can be re-derived: the matrix "
                    "previously quoted an arm count and a rotor radius that appear in "
                    "no named artefact"),
        "method": ("volumes from data/populations_s0.npz (seed 0, res32 arms); the "
                   "projection keeps the largest 26-connected component; both descriptor "
                   "vectors come from the shipped gd/descriptors.py, the second through "
                   "gd/desc_ablation._build_noreduce(), which deletes only the reduction "
                   "block"),
        "post_reduction_descriptors": POST,
        "requirement": ("shipped invariance with at least 6 of 8 design descriptors "
                        "moving when the reduction is removed -- a sample where the "
                        "ablated suite barely moves would not be a control"),
        "n_probed_fragmented": probed,
        "n_found": len(found),
        "samples": found,
    }
    path = os.path.join(DATA, "desc_control_sample.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1)
    print("\nwrote %s" % path)
    return 0 if len(found) >= 3 else 1


if __name__ == "__main__":
    raise SystemExit(main())