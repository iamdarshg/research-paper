import sys
import time

import numpy as np

sys.path.insert(0, ".")
from gd.descriptors import DESC_NAMES, describe

X = np.asarray(np.load("data/cache32.npy", mmap_mode="r"))
va = np.load("data/split_val.npy")
print("cache32", X.shape, "val", len(va), "occ_val", float(X[va].mean()))
t0 = time.time()
for i in va[:20]:
    d = describe(X[i].astype(np.float32))
print("20 shapes in %.2fs" % (time.time() - t0))
d = describe(X[va[0]].astype(np.float32))
print({k: round(float(v), 3) for k, v in d.items() if k in
       ("occ", "ext_x", "ext_y", "ext_z", "flatness", "n_comp3d", "n_arms",
        "rotor_r", "hub_r", "solidity", "aspect_xy")})