"""Probe I/G: verify the topo_yield 'corpus scores 1.000 on both components' claim."""
import json, os, numpy as np

D = os.path.join(os.path.dirname(__file__), "..", "data")
X = np.load(os.path.join(D, "cache32.npy"), mmap_mode="r")
if X.ndim == 5:
    X = X[:, 0]
va = np.load(os.path.join(D, "split_val.npy"))
say = print
say("cache32 shape", X.shape, "val n", len(va))

from scipy import ndimage
CONN26 = np.ones((3, 3, 3), bool)

def ncomp(v):
    return ndimage.label(v > 0, structure=CONN26)[1]

vs = np.asarray(X[va])
n = len(vs)
single = np.array([ncomp(v) == 1 for v in vs])
say("held-out n=%d single-component=%d frac=%.6f" % (n, single.sum(), single.mean()))

# distinctness on raw bytes
seen = {}
dups = []
for i, v in enumerate(vs):
    key = np.packbits(v > 0).tobytes()
    if key in seen:
        dups.append((seen[key], i))
    else:
        seen[key] = i
say("distinct arrays = %d / %d -> distinct_frac = %.6f" % (len(seen), n, len(seen) / n))
say("duplicate index pairs:", dups)
distinct_single = len({np.packbits(v > 0).tobytes() for v in vs if ncomp(v) == 1})
say("distinct single-component = %d -> topo_yield = %.6f" % (distinct_single, distinct_single / n))
say("")
say("CLAIM in data/topo_yield.json corpus row: frac_single 1.0, topo_yield 1.0,")
say("note 'every held-out corpus shape is single-component and no two are identical, so the corpus scores 1.000 on both components'")
say("MEASURED: topo_yield = %.6f (%d/%d)" % (distinct_single / n, distinct_single, n))