"""Decisive test: on REAL generated populations, do the structural descriptors already
measured on the full fragmented volume equal those measured after projection?

If yes, the invariance in the lead's table is not evidence that projection is harmless;
it is evidence that `describe()` was never looking at the deleted part.
"""
import sys

import numpy as np

sys.path.insert(0, ".")
from gd.descriptors import DESC_NAMES, describe

STRUCT = ["n_arms", "rotor_r", "hub_r", "hub_fill", "ring_fill", "arm_width",
          "solidity", "sym_score"]

z = np.load("data/populations_s0.npz", allow_pickle=True)
print("%-22s %10s %s" % ("arm", "n_struct_diff", "details"))
for key in sorted(z.files):
    if not key.endswith("_white"):
        continue
    pop = z[key]
    if pop.ndim == 5:
        pop = pop[:, 0]
    pop = pop.astype(bool)
    n_diff = 0
    example = None
    for b in pop:
        d_full = describe(b.astype(np.float32))
        # the projection describe() itself applies internally, applied explicitly
        from scipy import ndimage
        lab, n = ndimage.label(b, structure=np.ones((3, 3, 3), bool))
        if n > 1:
            sizes = np.bincount(lab.ravel())
            sizes[0] = 0
            b2 = lab == int(np.argmax(sizes))
        else:
            b2 = b
        d_proj = describe(b2.astype(np.float32))
        for nm in STRUCT:
            if abs(float(d_full[nm]) - float(d_proj[nm])) > 1e-9:
                n_diff += 1
                if example is None:
                    example = (nm, d_full[nm], d_proj[nm])
                break
    print("%-22s %10d %s" % (key, n_diff, example if example else "none"))

print("\nCONCLUSION: if n_struct_diff == 0 for every arm, then describe() is")
print("invariant to projection BY CONSTRUCTION on these populations, so the")
print("zero descriptor shift measures the instrument, not the operator.")