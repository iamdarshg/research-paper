"""Scan all aircraftverse_2k voxel arrays -> dataset_stats.json (read-only)."""
import glob
import json
import os
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VOX = os.path.join(ROOT, "data", "aircraftverse_2k", "voxels")
OUT = os.path.join(ROOT, "research_programme", "recon", "dataset_stats.json")

files = sorted(glob.glob(os.path.join(VOX, "*.npy")))
t0 = time.time()

n = len(files)
counts = np.zeros(n, dtype=np.int64)
fracs = np.zeros(n, dtype=np.float64)
mins = np.zeros(n, dtype=np.float64)
maxs = np.zeros(n, dtype=np.float64)
nunique = np.zeros(n, dtype=np.int64)
file_dtypes = []
dtypes = {}
shapes = {}
nonbinary = []
degrees = np.zeros((n, 3), dtype=np.int64)  # nonzero extent per axis
bbox_vol = np.zeros(n, dtype=np.int64)

for i, f in enumerate(files):
    a = np.load(f)
    file_dtypes.append(str(a.dtype))
    dtypes[str(a.dtype)] = dtypes.get(str(a.dtype), 0) + 1
    shapes[str(a.shape)] = shapes.get(str(a.shape), 0) + 1
    u = np.unique(a)
    nunique[i] = len(u)
    mins[i] = float(a.min())
    maxs[i] = float(a.max())
    if len(u) > 2:
        nonbinary.append({"file": os.path.basename(f), "nunique": int(len(u))})
    m = a > 0
    c = int(m.sum())
    counts[i] = c
    fracs[i] = c / a.size
    if c > 0:
        idx = np.nonzero(m)
        ext = [int(idx[d].max() - idx[d].min() + 1) for d in range(3)]
        degrees[i] = ext
        bbox_vol[i] = ext[0] * ext[1] * ext[2]
    if (i + 1) % 400 == 0:
        print(f"{i+1}/{n} {time.time()-t0:.1f}s", flush=True)

def pct(x, q):
    return float(np.percentile(x, q))

summary = {
    "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "root": ROOT,
    "voxel_dir": VOX,
    "n_files": n,
    "elapsed_s": round(time.time() - t0, 2),
    "dtypes": dtypes,
    "shapes": shapes,
    "global_value_range": {"min": float(mins.min()), "max": float(maxs.max())},
    "distinct_value_counts": {
        "min": int(nunique.min()),
        "max": int(nunique.max()),
        "histogram": {str(k): int(v) for k, v in zip(*np.unique(nunique, return_counts=True))},
    },
    "nonbinary_files": nonbinary[:50],
    "nonbinary_files_count": len(nonbinary),
    "binary_verdict": "binary {0,1} in every file" if not nonbinary else "NOT uniformly binary",
    "occupied_voxels": {
        "lattice_size": 96 ** 3,
        "min": int(counts.min()),
        "max": int(counts.max()),
        "mean": float(counts.mean()),
        "median": float(np.median(counts)),
        "std": float(counts.std()),
        "p01": pct(counts, 1),
        "p05": pct(counts, 5),
        "p25": pct(counts, 25),
        "p75": pct(counts, 75),
        "p95": pct(counts, 95),
        "p99": pct(counts, 99),
        "sum": int(counts.sum()),
        "zero_occupancy_files": int((counts == 0).sum()),
    },
    "occupancy_fraction": {
        "min": float(fracs.min()),
        "max": float(fracs.max()),
        "mean": float(fracs.mean()),
        "median": float(np.median(fracs)),
        "p05": pct(fracs, 5),
        "p95": pct(fracs, 95),
        "below_0.002_gate": int((fracs < 0.002).sum()),
        "below_0.005_older_gate": int((fracs < 0.005).sum()),
    },
    "bbox_extent_voxels": {
        "x": {"min": int(degrees[:, 0].min()), "max": int(degrees[:, 0].max()), "mean": float(degrees[:, 0].mean())},
        "y": {"min": int(degrees[:, 1].min()), "max": int(degrees[:, 1].max()), "mean": float(degrees[:, 1].mean())},
        "z": {"min": int(degrees[:, 2].min()), "max": int(degrees[:, 2].max()), "mean": float(degrees[:, 2].mean())},
    },
    "bbox_fill_ratio": {
        "mean": float(np.mean(np.where(bbox_vol > 0, counts / np.maximum(bbox_vol, 1), 0))),
        "median": float(np.median(counts / np.maximum(bbox_vol, 1))),
    },
    "per_file": [
        {
            "file": os.path.basename(f),
            "occupied": int(counts[i]),
            "frac": float(fracs[i]),
            "dtype": file_dtypes[i],
            "extent": [int(x) for x in degrees[i]],
        }
        for i, f in enumerate(files)
    ],
}

with open(OUT, "w", encoding="utf-8") as fh:
    json.dump(summary, fh, indent=2)
print("WROTE", OUT, os.path.getsize(OUT), "bytes", flush=True)
print(json.dumps({k: v for k, v in summary.items() if k != "per_file"}, indent=2)[:3000], flush=True)