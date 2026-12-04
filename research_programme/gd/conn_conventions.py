"""Connectivity-convention sensitivity of the corpus reference.

`frac_single` is defined with respect to a structuring element, and the paper quotes
`1.000000` at 32^3. That number is convention-dependent: under 6-connectivity the corpus
fraction is 0.999568. This script measures both conventions on the committed cache and the
committed splits and records **which shapes** differ, because the difference turns out to be
one shape of 2313 and a proportion is the wrong instrument for that.

The 48^3 row is measured too when its cache is present, so the "and the two-way figure at
48^3 moves correspondingly" claim is a measurement rather than an extrapolation.

Output: data/connectivity_conventions.json
"""
import json
import os
import sys

import numpy as np
from scipy import ndimage

PROG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROG not in sys.path:
    sys.path.insert(0, PROG)

from gd.splits import load_split  # noqa: E402

DATA = os.path.join(PROG, "data")
CONN6 = ndimage.generate_binary_structure(3, 1)
CONN26 = ndimage.generate_binary_structure(3, 3)


def census(vols, structure):
    ncomp = np.empty(len(vols), dtype=np.int32)
    largest = np.empty(len(vols), dtype=np.float64)
    empty = np.empty(len(vols), dtype=bool)
    for i, v in enumerate(vols):
        b = np.asarray(v) > 0
        tot = int(b.sum())
        empty[i] = tot == 0
        if tot == 0:
            ncomp[i] = 0
            largest[i] = 0.0
            continue
        lab, n = ndimage.label(b, structure=structure)
        ncomp[i] = n
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        largest[i] = sizes.max() / tot
    keep = ~empty
    return {
        "n": int(len(vols)),
        "ncomp_mean": float(ncomp.mean()),
        "ncomp_max": int(ncomp.max()),
        "frac_single_component": float((ncomp == 1).mean()),
        "frac_ncomp_gt1": float((ncomp > 1).mean()),
        "largest_frac_mean": float(largest[keep].mean()) if keep.any() else 0.0,
        "frac_largest_lt_0p9": float((largest[keep] < 0.9).mean()) if keep.any() else 0.0,
        "empty_frac": float(empty.mean()),
        "occ_mean": float(np.mean([float((np.asarray(v) > 0).mean()) for v in vols])),
    }


def load_bin(path):
    z = np.load(path)
    if z.ndim == 5:
        z = z[:, 0]
    if z.ndim != 4:
        raise SystemExit("unexpected shape %r for %s" % (z.shape, path))
    return [z[i] for i in range(len(z))]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    res = 32
    if "--res" in argv:
        res = int(argv[argv.index("--res") + 1])

    cache = os.path.join(DATA, "cache%d.npy" % res)
    if not os.path.exists(cache):
        raise SystemExit("missing %s; gd/prepare_corpus.py rebuilds it" % cache)

    vols = load_bin(cache)
    tr = load_split("train", res)
    va = load_split("val", res)

    out = {"res": res, "conventions": {"conn6": "6-connectivity (face neighbours)",
                                       "conn26": "26-connectivity (face, edge, corner)"},
           "n_total": len(vols)}

    for name, idx in (("train", tr), ("val", va), ("all", np.arange(len(vols)))):
        sub = [vols[i] for i in idx]
        out[name] = {"conn6": census(sub, CONN6), "conn26": census(sub, CONN26)}
        a, b = out[name]["conn6"], out[name]["conn26"]
        print("%-5s n=%4d  conn6 %.6f (max ncomp %d) | conn26 %.6f (max ncomp %d)"
              % (name, a["n"], a["frac_single_component"], a["ncomp_max"],
                 b["frac_single_component"], b["ncomp_max"]))

    # Integer counts, not float deltas: the whole difference is one shape, and a float delta
    # reads like a small systematic effect when it is a single corner contact.
    splits = []
    for i, v in enumerate(vols):
        b = np.asarray(v) > 0
        if b.sum() == 0:
            continue
        lab6, n6 = ndimage.label(b, structure=CONN6)
        if n6 > 1:
            _, n26 = ndimage.label(b, structure=CONN26)
            splits.append({
                "index": int(i),
                "in_train": bool(i in set(np.asarray(tr).tolist())),
                "in_val": bool(i in set(np.asarray(va).tolist())),
                "n_voxels": int(b.sum()),
                "ncomp_conn6": int(n6),
                "component_sizes_conn6": sorted(int(s) for s in
                                                np.bincount(lab6.ravel())[1:]),
                "ncomp_conn26": int(n26),
                "occupancy": float(b.mean()),
            })
    out["single_under_26_but_split_under_6"] = splits
    print("shapes single under 26-connectivity but split under 6: %d of %d"
          % (len(splits), len(vols)))
    for s in splits:
        print("  index %d (train=%s val=%s) %d voxels -> sizes %s under 6, %d under 26"
              % (s["index"], s["in_train"], s["in_val"], s["n_voxels"],
                 s["component_sizes_conn6"], s["ncomp_conn26"]))

    # The claim the paper makes, stated as a checkable equality.
    out["claims"] = {
        "corpus_conn26_frac_single": out["all"]["conn26"]["frac_single_component"],
        "corpus_conn6_frac_single": out["all"]["conn6"]["frac_single_component"],
        "n_shapes_that_differ": len(splits),
        "all_2313_single_under_26":
            out["all"]["conn26"]["frac_single_component"] == 1.0,
        "difference_is_an_integer_count":
            abs(len(splits) / len(vols) - (1.0 - out["all"]["conn6"]["frac_single_component"]))
            < 1e-12,
    }

    dest = os.path.join(DATA, "connectivity_conventions%s.json"
                        % ("" if res == 32 else "_r%d" % res))
    with open(dest, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
    print("wrote %s" % os.path.relpath(dest, PROG))
    return 0


if __name__ == "__main__":
    sys.exit(main())