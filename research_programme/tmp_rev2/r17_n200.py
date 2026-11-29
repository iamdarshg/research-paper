"""Is the paper's '96^3 (raw files, n=200, max c = 1)' claim reproducible for ANY n=200
subset, or is it a stale number?

Also: the internal contradiction with the paper's own 2307/2313 disclosure.
"""
import glob
import os

import numpy as np
from scipy import ndimage

ROOT = r"D:\CodeProjects\research-paper\data\aircraftverse_2k"
CONN26 = np.ones((3, 3, 3), dtype=bool)
files = sorted(glob.glob(os.path.join(ROOT, "voxels", "*.npy")))


def census(idxs):
    nc = []
    for i in idxs:
        b = np.load(files[i]) > 0.5
        nc.append(int(ndimage.label(b, structure=CONN26)[1]))
    return np.array(nc)


# known multi-component indices from the full census
multi = {57, 760, 761, 1555, 1721, 1761}
print("multi-component file indices:", sorted(multi))

print("\nfirst-200 in sorted name order:")
nc = census(range(200))
print(f"  frac_single {(nc == 1).mean():.4f}  max {nc.max()}  multi {(nc > 1).sum()}")

print("\n200 shapes excluding the known multi-component files ('clean subset'):")
ok = [i for i in range(len(files)) if i not in multi][:200]
nc = census(ok)
print(f"  frac_single {(nc == 1).mean():.4f}  max {nc.max()}")

print("\n100 random n=200 draws WITHOUT excluding them:")
rng = np.random.default_rng(0)
hits = 0
for _ in range(100):
    idx = rng.choice(len(files), 200, replace=False)
    nc = census(idx)
    if (nc == 1).all():
        hits += 1
print(f"  draws with frac_single == 1.000 and max c == 1: {hits}/100")

print("\nHow many random n=200 draws would be needed on average? (expected #multi = 200*6/2313"
      f" = {200*6/2313:.2f})")
print("P(no multi in 200) ~ (1-6/2313)^200 =", (1 - 6 / 2313) ** 200)

print("\n=> the paper's line-279 sentence '96^3 (raw files, n=200, max c = 1)' is a stale"
      " 200-shape convenience sample, not a property of the corpus; the same paper discloses"
      " 2307/2313 = 99.74% at line 420. The two sentences are 140 lines apart and disagree.")