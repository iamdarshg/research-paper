"""Where did data/split_train.npy come from?

family_split(cache48, seed=0) yields 1966/347 but the saved arrays hold 1482/831, so the
saved split was produced by different code or different input than the committed function.
This script tries every cheap candidate and reports which (if any) reproduces the saved
membership exactly:

  - family_split on cache48 / cache32 / cache16, seeds 0..3
  - the greedy cosine threshold at 0.85 / 0.90 / 0.95, on a 12^3 and an 8^3 signature
  - a plain random row split at the saved ratio

It also reports the split's own statistics (val fraction, family count implied by the
saved membership), so a mismatch is diagnosable from the numbers alone.

Writes data/split_provenance.json. Exits 2 when the origin cannot be reproduced -- which
is the honest outcome if the arrays are orphans, and which forces a retrain.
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

import gd.stage_a as S  # noqa: E402

DATA = os.path.join(PROG, "data")


def greedy_split(sig, thr, val_frac=0.15, seed=0):
    """The same greedy family clustering as family_split, with signature and threshold free."""
    n = sig.shape[0]
    order = np.random.default_rng(seed).permutation(n)
    cent, assign = [], np.full(n, -1, dtype=np.int64)
    for i in order:
        v = sig[i]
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
    n_fam = len(cent)
    rng = np.random.default_rng(seed + 1)
    fams = rng.permutation(n_fam)
    sizes = np.bincount(assign, minlength=n_fam)
    target = val_frac * n
    val_fams, got = set(), 0
    for f in fams:
        if got >= target:
            break
        val_fams.add(int(f))
        got += int(sizes[f])
    val = np.array([i for i in range(n) if assign[i] in val_fams], dtype=np.int64)
    tr = np.array([i for i in range(n) if assign[i] not in val_fams], dtype=np.int64)
    return tr, val, n_fam, assign


def signature(X, size):
    t = torch.from_numpy(np.ascontiguousarray(np.asarray(X), dtype=np.float32))
    t = t.reshape(len(X), 1, X.shape[1], X.shape[2], X.shape[3])
    s = F.adaptive_max_pool3d(t, size).reshape(len(X), -1).numpy()
    s /= np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-9)
    return s


def main() -> int:
    saved_tr = set(np.load(os.path.join(DATA, "split_train.npy")).tolist())
    saved_va = set(np.load(os.path.join(DATA, "split_val.npy")).tolist())
    n = len(saved_tr) + len(saved_va)
    out = {
        "saved": {"train": len(saved_tr), "val": len(saved_va), "n": n,
                  "val_fraction": len(saved_va) / n,
                  "partition_complete": bool(saved_tr | saved_va == set(range(n))
                                             and not (saved_tr & saved_va))},
        "candidates": [],
    }

    caches = {}
    for res in (48, 32, 16):
        p = os.path.join(DATA, f"cache{res}.npy")
        if os.path.exists(p):
            caches[res] = np.load(p, mmap_mode="r")

    found = None
    for res, X in caches.items():
        for size in (12, 8):
            sig = signature(np.asarray(X[: n]), size)
            for seed in (0, 1, 2, 3):
                for thr in (0.85, 0.90, 0.95):
                    tr, va, n_fam, _ = greedy_split(sig, thr, seed=seed)
                    hit = set(tr.tolist()) == saved_tr
                    rec = {"res": res, "sig": size, "seed": seed, "thr": thr,
                           "train": len(tr), "val": len(va), "n_fam": int(n_fam),
                           "match": bool(hit),
                           "jaccard_train": len(set(tr.tolist()) & saved_tr)
                           / len(set(tr.tolist()) | saved_tr)}
                    out["candidates"].append(rec)
                    if hit and found is None:
                        found = rec

    # the committed function on its own cache, for the record
    for res, X in caches.items():
        tr, va, n_fam, _ = S.family_split(np.asarray(X[: n]), seed=0)
        out["candidates"].append({
            "res": res, "sig": "family_split", "seed": 0, "thr": 0.90,
            "train": len(tr), "val": len(va), "n_fam": int(n_fam),
            "match": bool(set(tr.tolist()) == saved_tr),
            "jaccard_train": len(set(tr.tolist()) & saved_tr)
            / len(set(tr.tolist()) | saved_tr)})

    # is it just a random split at the saved ratio?
    rng = np.random.default_rng(0)
    perm = rng.permutation(n)
    k = len(saved_tr)
    rnd = set(perm[:k].tolist())
    out["random_split_jaccard"] = len(rnd & saved_tr) / len(rnd | saved_tr)

    best = max(out["candidates"], key=lambda r: r["jaccard_train"])
    out["best_candidate"] = best
    out["reproduced"] = bool(found)
    out["verdict"] = (
        "the saved split is reproduced by a candidate" if found else
        "NO candidate reproduces the saved split; best Jaccard %.3f (res %s, sig %s, thr %.2f). "
        "A random split at the same ratio would score %.3f, so the saved membership carries "
        "family structure but was not produced by any committed code path on the available "
        "caches." % (best["jaccard_train"], best["res"], best["sig"], best["thr"],
                     out["random_split_jaccard"]))

    print("saved %d/%d (val %.1f%%) partition_complete=%s"
          % (len(saved_tr), len(saved_va), 100 * len(saved_va) / n,
             out["saved"]["partition_complete"]))
    print("best candidate:", json.dumps(best))
    print("random-split jaccard: %.3f" % out["random_split_jaccard"])
    print("reproduced:", out["reproduced"])
    json.dump(out, open(os.path.join(DATA, "split_provenance.json"), "w"), indent=1)
    return 0 if found else 2


if __name__ == "__main__":
    sys.exit(main())
