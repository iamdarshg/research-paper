"""Is the saved split still a FAMILY split, even though its balance differs from the code's?

Two independent facts are now established:
  - family_split() as committed produces 1966/347 on cache48 (15% of SHAPES held out);
  - data/split_{train,val}.npy holds 1482/831, i.e. 35.9% held out.

The committed code's own comment (stage_a.py:112-115) says an earlier version held out 15% of
FAMILIES and that this was replaced because family sizes vary by an order of magnitude. A
15%-of-families split over families of unequal size lands well above 15% of shapes -- which is
exactly the signature of the saved arrays. So the saved split is most likely the OLD balance,
and the question that actually matters is not "which code wrote it" but:

    is the saved split still LEAKAGE-FREE under the CURRENT family definition?

That is a membership question, answerable without knowing the writer: cluster the corpus with
the current rule, then count families that straddle the saved boundary. A split is family
disjoint iff no family contains both a train and a val member. Zero straddling families means
the arrays are usable and only the balance needs documenting; any straddling family means
near-duplicates leak across the boundary and the arrays must be replaced.

Also reports the balance the old rule would have produced, so the provenance story is complete.

Writes data/split_audit.json. Exits 2 if any family straddles the saved boundary.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
sys.path.insert(0, PROG)

DATA = os.path.join(PROG, "data")


def families(X, size=12, thr=0.90, seed=0):
    """The current family rule: greedy centroid cosine clustering on a max-pooled signature."""
    n, r = len(X), X.shape[1]
    t = torch.from_numpy(np.ascontiguousarray(np.asarray(X), dtype=np.float32))
    s = F.adaptive_max_pool3d(t.reshape(n, 1, r, r, r), size).reshape(n, -1).numpy()
    s /= np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-9)
    order = np.random.default_rng(seed).permutation(n)
    cent, assign = [], np.full(n, -1, dtype=np.int64)
    for i in order:
        v = s[i]
        if cent:
            C = np.stack(cent)
            sim = C @ v
            j = int(np.argmax(sim))
            if sim[j] >= thr:
                assign[i] = j
                cent[j] = 0.9 * cent[j] + 0.1 * v
                continue
        assign[i] = len(cent)
        cent.append(v.copy())
    return assign, len(cent)


def main() -> int:
    X = np.load(os.path.join(DATA, "cache48.npy"), mmap_mode="r")
    tr = np.load(os.path.join(DATA, "split_train.npy"))
    va = np.load(os.path.join(DATA, "split_val.npy"))
    n = len(X)
    assert len(tr) + len(va) == n, (len(tr), len(va), n)

    assign, n_fam = families(np.asarray(X), 12, 0.90, 0)
    is_tr = np.zeros(n, bool)
    is_tr[tr] = True

    fam_in_train = np.zeros(n_fam, bool)
    fam_in_val = np.zeros(n_fam, bool)
    np.logical_or.at(fam_in_train, assign[is_tr], True)
    np.logical_or.at(fam_in_val, assign[~is_tr], True)
    straddle = fam_in_train & fam_in_val

    sizes = np.bincount(assign, minlength=n_fam)
    out = {
        "n_rows": int(n), "n_families": int(n_fam),
        "saved": {"train": int(is_tr.sum()), "val": int((~is_tr).sum()),
                  "val_fraction": float((~is_tr).mean())},
        "straddling_families": int(straddle.sum()),
        "straddling_rows": int(sizes[straddle].sum()) if straddle.any() else 0,
        "family_disjoint": bool(not straddle.any()),
        "largest_family": int(sizes.max()),
        "family_size_percentiles": {
            "p50": int(np.percentile(sizes, 50)), "p90": int(np.percentile(sizes, 90)),
            "p99": int(np.percentile(sizes, 99)), "max": int(sizes.max())},
    }
    # what the OLD rule (15% of families) would produce, for the provenance story
    rng = np.random.default_rng(1)
    fams = rng.permutation(n_fam)
    k = max(1, int(round(0.15 * n_fam)))
    old_val_rows = int(sizes[fams[:k]].sum())
    out["fifteen_pct_of_families"] = {
        "n_families_held_out": int(k),
        "val_rows": old_val_rows,
        "val_fraction": old_val_rows / n,
        "matches_saved_balance": bool(abs(old_val_rows - (~is_tr).sum()) <= 0.01 * n),
    }

    print("n %d, families %d (max size %d, p99 %d)"
          % (n, n_fam, sizes.max(), np.percentile(sizes, 99)))
    print("saved split: train %d / val %d (val %.1f%%)"
          % (is_tr.sum(), (~is_tr).sum(), 100 * (~is_tr).mean()))
    print("families straddling the saved boundary: %d (rows involved: %d)"
          % (out["straddling_families"], out["straddling_rows"]))
    print("15%%-of-families would hold out %d rows (%.1f%%) -- saved is %.1f%%"
          % (old_val_rows, 100 * old_val_rows / n, 100 * (~is_tr).mean()))
    print("FAMILY DISJOINT:", out["family_disjoint"])
    json.dump(out, open(os.path.join(DATA, "split_audit.json"), "w"), indent=1)
    return 0 if out["family_disjoint"] else 2


if __name__ == "__main__":
    sys.exit(main())
