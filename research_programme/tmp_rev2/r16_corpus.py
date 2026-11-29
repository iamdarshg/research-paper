"""PROBE G: independent verification of the corpus census and the manifest gap.

1. Recount the manifest gap from the files on disk (not from the artefact).
2. Recompute the 96^3 component census on a random sample and on ALL 6 shapes the artefact
   claims are multi-component (verify they are).
3. Check the claim 'At 32^3 all 2,313 single-component' against cache32.npy.
4. Check the paper's line 279 claim '96^3 (raw files, n=200, max c = 1)'.
"""
import glob
import json
import os
import random

import numpy as np
from scipy import ndimage

ROOT = r"D:\CodeProjects\research-paper\data\aircraftverse_2k"
PROG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(PROG, "data")
CONN26 = np.ones((3, 3, 3), dtype=bool)
A = json.load(open(os.path.join(DATA, "corpus96_census.json")))

files = sorted(glob.glob(os.path.join(ROOT, "voxels", "*.npy")))
print(f"files on disk: {len(files)}   artefact n: {A['n']}")

# --- manifest gap, recomputed ---
man_names = set()
nl = 0
with open(os.path.join(ROOT, "aircraftverse_manifest.jsonl"), encoding="utf-8") as fh:
    for line in fh:
        line = line.strip()
        if not line:
            continue
        nl += 1
        d = json.loads(line)
        gp = d.get("geometry_path") or d.get("path") or d.get("mesh_path") or ""
        if gp:
            man_names.add(os.path.splitext(os.path.basename(str(gp)))[0])
stems = [os.path.splitext(os.path.basename(f))[0] for f in files]
unman = [s for s in stems if s not in man_names]
print(f"manifest lines {nl}   stems collected {len(man_names)}   unmanifested {len(unman)} "
      f"({len(unman)/len(files):.5f})")
print("artefact says:", A["manifest"]["manifest_lines"], A["manifest"]["manifest_stems_collected"],
      A["manifest"]["voxel_files_not_in_manifest"],
      A["manifest"]["frac_voxel_files_not_in_manifest"])

# --- full 96^3 census (all 2313) ---
print("\nfull 96^3 census ...", flush=True)
ncs = np.zeros(len(files), dtype=np.int32)
vols = np.zeros(len(files), dtype=np.int64)
for i, f in enumerate(files):
    v = np.load(f)
    b = v > 0.5
    vols[i] = int(b.sum())
    ncs[i] = 0 if vols[i] == 0 else int(ndimage.label(b, structure=CONN26)[1])
    del v, b
    if (i + 1) % 500 == 0:
        print(f"  {i+1}/{len(files)}", flush=True)
print(f"frac_single { (ncs==1).mean():.10f}  multi {(ncs>1).sum()}  max {ncs.max()}  "
      f"empty {(ncs==0).sum()}  occ_mean {vols.mean()/96**3:.9f}")
print("artefact  :", A["frac_single"], A["n_multi_component"], A["ncomp_max"],
      A["occ_mean"])
print("multi-component indices:", np.nonzero(ncs > 1)[0].tolist())
print("their ncomps:", ncs[ncs > 1].tolist())
print("their voxels:", vols[ncs > 1].tolist())

# --- 32^3 cache claim ---
print("\ncache32 census ...", flush=True)
C = np.asarray(np.load(os.path.join(DATA, "cache32.npy"), mmap_mode="r"))
if C.ndim == 5:
    C = C[:, 0]
print("cache32 shape", C.shape)
n32 = np.array([0 if (C[i] > 0).sum() == 0 else
                int(ndimage.label(C[i] > 0, structure=CONN26)[1]) for i in range(len(C))])
print(f"cache32 frac_single {(n32==1).mean():.10f}  multi {(n32>1).sum()}  max {n32.max()}")

# --- the paper's n=200 96^3 claim ---
random.seed(0)
idx = random.sample(range(len(files)), 200)
n200 = np.array([int(ndimage.label(np.load(files[i]) > 0.5, structure=CONN26)[1]) for i in idx])
print(f"\nrandom n=200 at 96^3: frac_single {(n200==1).mean():.6f} max {n200.max()}")

# do those 6 appear inside cache32's index space?  compare occupancy
print("\nlibrary index check: is cache32 row i the same design as voxels file i?")
for i in range(3):
    print("  ", os.path.basename(files[i]), "occ96", (np.load(files[i]) > 0.5).mean(),
          "occ32row_i", (C[i] > 0).mean())