import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, ".")
from gd.descriptors import DESC_NAMES, describe

C26 = np.ones((3, 3, 3), bool)

# Build an airframe: a big hub, and a genuinely large detached ROTOR disc.
hub = np.zeros((32, 32, 32), bool)
hub[12:22, 12:22, 14:19] = True            # hub block
rot = np.zeros((32, 32, 32), bool)
yy, xx = np.meshgrid(np.arange(32), np.arange(32), indexing="ij")
disc = (yy - 5) ** 2 + (xx - 26) ** 2 <= 4.5 ** 2
rot[disc, 16:18] = True                    # a real rotor disc, radius 4.5, 2 thick

for label, vol in (("hub_only", hub), ("hub+rotor", hub | rot),
                   ("rotor only (largest=itself)", rot)):
    lab, n = ndimage.label(vol, structure=C26)
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    print(f"{label:30s} ncomp={n:2d} sizes_desc={np.sort(sizes)[::-1][:4].tolist()} "
          f"total={int(vol.sum())}")

print("\nKEY TEST: does describe() change when a LARGE detached rotor is present?")
d_hub = describe(hub.astype(np.float32))
d_both = describe((hub | rot).astype(np.float32))
diff = [n for n in DESC_NAMES if abs(float(d_hub[n]) - float(d_both[n])) > 1e-9]
print(f"  descriptors that differ: {diff}")
print(f"  n_arms  hub={d_hub['n_arms']:.3f}  hub+rotor={d_both['n_arms']:.3f}")
print(f"  rotor_r hub={d_hub['rotor_r']:.4f}  hub+rotor={d_both['rotor_r']:.4f}")
print(f"  n_vox   hub={d_hub['n_vox']:.1f}  hub+rotor={d_both['n_vox']:.1f}")
print(f"  n_comp3d hub={d_hub['n_comp3d']:.0f}  hub+rotor={d_both['n_comp3d']:.0f}")

print("\nSame test but the ROTOR is the largest component (hub is smaller):")
small_hub = np.zeros((32, 32, 32), bool)
small_hub[14:18, 14:18, 15:18] = True
big_rot = np.zeros((32, 32, 32), bool)
disc2 = (yy - 6) ** 2 + (xx - 25) ** 2 <= 6.5 ** 2
big_rot[disc2, 15:19] = True
d_s = describe(small_hub.astype(np.float32))
d_b = describe((small_hub | big_rot).astype(np.float32))
print(f"  small_hub n_vox={d_s['n_vox']:.0f} rotor_r={d_s['rotor_r']:.2f} "
      f"n_arms={d_s['n_arms']:.0f}")
print(f"  +big_rot  n_vox={d_b['n_vox']:.0f} rotor_r={d_b['rotor_r']:.2f} "
      f"n_arms={d_b['n_arms']:.0f}")
print(f"  differ: {[n for n in DESC_NAMES if abs(float(d_s[n])-float(d_b[n]))>1e-9]}")