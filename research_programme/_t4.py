import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, ".")
from gd.descriptors import DESC_NAMES, describe

C26 = np.ones((3, 3, 3), bool)
z = np.load("data/populations_s0.npz", allow_pickle=True)

# For each sample: is the SECOND component disc-like (a rotor) or sparse junk?
print("Deleted-component geometry: planform fill of a real disc is ~0.785")
print("%-22s %6s %8s %8s %8s %8s" % ("arm", "n", "fill_p50", "fill_p90",
                                     "ext_p50", "size_p50"))
for key in sorted(z.files):
    if not key.endswith("_white"):
        continue
    pop = z[key]
    if pop.ndim == 5:
        pop = pop[:, 0]
    fills, exts, sizes = [], [], []
    for b in pop.astype(bool):
        if b.sum() == 0:
            continue
        lab, n = ndimage.label(b, structure=C26)
        if n < 2:
            continue
        sz = np.bincount(lab.ravel())
        sz[0] = 0
        order = np.argsort(sz)[::-1]
        m = lab == order[1]
        top = m.max(axis=2)
        fills.append(float(m.sum() / max(1, top.sum())))   # 3D vol / 2D footprint
        exts.append(int(max(m.any(axis=a).sum() for a in range(3))))
        sizes.append(int(m.sum()))
    if fills:
        print("%-22s %6d %8.3f %8.3f %8.0f %8.0f"
              % (key, len(fills), np.median(fills), np.percentile(fills, 90),
                 np.median(exts), np.median(sizes)))

print("\nReference: a solid disc of radius r and thickness t has")
print("  vol/footprint = t  (2 -> 2.0);  a thin curved shell has vol/footprint << 1")
print("  a rotor disc 2 voxels thick, r=4.5: vol=%d footprint=%d ratio=%.2f"
      % (int(np.pi * 4.5 ** 2 * 2), int(np.pi * 4.5 ** 2),
         (np.pi * 4.5 ** 2 * 2) / (np.pi * 4.5 ** 2)))

# Does the CORPUS even contain multi-component shapes? (it is 1.0 frac_single)
X = np.asarray(np.load("data/cache32.npy", mmap_mode="r"))
va = np.load("data/split_val.npy")
sample = X[va][:200].astype(bool)
ncs = [ndimage.label(b, structure=C26)[1] for b in sample if b.sum() > 0]
print(f"\ncorpus val ncomp over 200 shapes: min={min(ncs)} max={max(ncs)} "
      f"frac>1={np.mean([n > 1 for n in ncs]):.4f}")