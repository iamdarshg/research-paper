"""Exact 96^3 connectivity census of the full corpus, plus manifest-coverage audit.

Reviewer finding M8 asks two separate questions, and they are answered separately here:

1. **Connectivity at source resolution.** The manuscript reports the corpus as 100%
   single-component, but that is measured at 32^3 after block-max pooling. Pooling can only
   *join* components, never split them, so the 32^3 figure is an upper bound on the 96^3 one.
   This script measures 96^3 exactly so the claim can be stated at the resolution it is true for.

2. **Manifest coverage.** `corpus_report.json` says `accepted: 2000` and the manifest has 2000
   lines, but `voxels/` holds more files. Any voxel with no manifest row has no recorded
   `design_spec`, `performance`, `source_id` or `voxel_hash`, which matters for provenance even
   though it does not change the connectivity measurement.

Memory discipline: the corpus is ~2313 volumes of 96^3 float32 (3.38 MiB each, ~7.8 GB if all
were resident at once). Every file is loaded, reduced to four scalars, and released in the same
iteration, so peak RSS is one volume regardless of corpus size -- a previous version of this
script accumulated arrays and died with a MemoryError raised by numpy.
"""
from __future__ import annotations

import gc
import glob
import json
import os
import sys

import numpy as np
from scipy import ndimage

CONN26 = np.ones((3, 3, 3), dtype=bool)
ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "aircraftverse_2k")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "data", "corpus96_census.json")


def main():
    files = sorted(glob.glob(os.path.join(ROOT, "voxels", "*.npy")))
    n = len(files)
    print(f"n files {n}", flush=True)

    ncs = np.zeros(n, dtype=np.int32)
    vols = np.zeros(n, dtype=np.float64)
    dims = set()
    empty = 0

    for i, f in enumerate(files):
        v = np.load(f)
        dims.add(tuple(v.shape))
        b = v > 0.5
        k = int(b.sum())
        vols[i] = k
        if k == 0:
            empty += 1
            ncs[i] = 0
        else:
            ncs[i] = ndimage.label(b, structure=CONN26)[1]
        del v, b
        if (i + 1) % 250 == 0:
            gc.collect()
            print(f"  {i + 1}/{n}  single so far {(ncs[:i + 1] == 1).mean():.5f}", flush=True)

    res = {
        "res": 96,
        "n": int(n),
        "array_shapes_seen": [list(s) for s in dims],
        "frac_single": float((ncs == 1).mean()),
        "frac_single_nonempty": float((ncs[vols > 0] == 1).mean()),
        "frac_empty": float(empty / n),
        "ncomp_mean": float(ncs.mean()),
        "ncomp_max": int(ncs.max()),
        "n_multi_component": int((ncs > 1).sum()),
        "ncomp_histogram": {str(int(k)): int((ncs == k).sum())
                            for k in np.unique(ncs)},
        "occ_mean": float(vols.mean() / (96 ** 3)),
        "voxels_mean": float(vols.mean()),
        "frac_single_note": ("Measured at 96^3 directly. The 32^3 figure used in the paper is "
                             "after block-max pooling, which can only merge components, so the "
                             "32^3 value is an upper bound on this one."),
    }

    # --- manifest coverage -------------------------------------------------------------
    man = os.path.join(ROOT, "aircraftverse_manifest.jsonl")
    rep = os.path.join(ROOT, "corpus_report.json")
    man_names = set()
    man_lines = 0
    if os.path.exists(man):
        with open(man, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                man_lines += 1
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                gp = d.get("geometry_path") or d.get("path") or d.get("mesh_path") or ""
                if gp:
                    # store the stem so voxel file names can be matched on it
                    base = os.path.basename(str(gp))
                    man_names.add(os.path.splitext(base)[0])

    voxel_stems = [os.path.splitext(os.path.basename(f))[0] for f in files]
    unman = [s for s in voxel_stems if s not in man_names]
    res["manifest"] = {
        "manifest_lines": man_lines,
        "voxel_files": n,
        "manifest_stems_collected": len(man_names),
        "voxel_files_not_in_manifest": len(unman),
        "frac_voxel_files_not_in_manifest": len(unman) / n if n else None,
        "example_unmanifested": unman[:10],
    }
    if os.path.exists(rep):
        with open(rep, encoding="utf-8") as fh:
            res["manifest"]["corpus_report"] = json.load(fh)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "ncomp_histogram"}, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()