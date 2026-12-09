"""Is the saved split the split the frozen VAE was actually trained on?

The frozen res48 VAE reconstructs the rows labelled "train" worse than the rows labelled
"val", at matched sparsity (train sparse-half IoU 0.140 vs val sparse-half 0.577). No
training procedure produces that: a model fits what it saw. There are three ways to get it
by accident, and this script resolves all three:

  A. the saved split arrays are not the split used at training time  -> compare against
     gd.stage_a.family_split(), which is what train_vae() was actually called with;
  B. the split arrays are swapped relative to their names;
  C. the row ordering is misaligned between cache48.npy and the split arrays.

Test:
  1. recompute family_split(X, seed=0) and compare its member sets with split_train.npy;
  2. IoU for EVERY row in corpus order, then the IoU distribution over four candidate
     groupings: saved-train, saved-val, recomputed-train, recomputed-val;
  3. the swap test: does "the VAE fits the recomputed train set better" hold?
  4. per-row alignment: if the ordering were shifted, high-IoU rows would cluster in runs;
     report the run-length structure of the high-IoU set.

Writes data/split_alignment.json. Exits 2 if the saved split and the trained split disagree.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
sys.path.insert(0, PROG)

from gd.model import VAE  # noqa: E402
import gd.stage_a as S  # noqa: E402

DATA = os.path.join(PROG, "data")


def iou_all(model, X, bs=64):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            t = torch.from_numpy(np.asarray(X[i:i + bs], dtype=np.float32))[:, None]
            m, _ = model.enc(t)
            p = (model.dec(m) > 0).float()
            inter = (p * t).sum(dim=(1, 2, 3, 4))
            union = ((p + t) > 0).float().sum(dim=(1, 2, 3, 4))
            out.append((inter / union.clamp(min=1)).numpy())
    return np.concatenate(out)


def summarize(name, v):
    return {
        "name": name, "n": int(len(v)),
        "mean": float(v.mean()) if len(v) else None,
        "median": float(np.median(v)) if len(v) else None,
        "p05": float(np.percentile(v, 5)) if len(v) else None,
    }


def main() -> int:
    ck = torch.load(os.path.join(PROG, "runs", "res48_k16_s0", "vae.pt"), map_location="cpu")
    model = VAE(res=ck["res"], base=ck["base"], latent=ck["k"])
    model.load_state_dict(ck["sd"])
    model.eval()

    X = np.load(os.path.join(DATA, "cache48.npy"))
    saved_tr = np.load(os.path.join(DATA, "split_train.npy"))
    saved_va = np.load(os.path.join(DATA, "split_val.npy"))

    # 1. what split does the training code itself produce?
    #    family_split returns (tr, val, n_fam, assign) -- NOT (n_fam, assign, tr, val).
    rec_tr, rec_va, n_fam, assign = S.family_split(X, seed=0)
    rec_tr = np.asarray(rec_tr, dtype=np.int64)
    rec_va = np.asarray(rec_va, dtype=np.int64)
    out_n_fam = int(n_fam)

    out = {
        "n_rows": int(len(X)),
        "saved": {"train": int(len(saved_tr)), "val": int(len(saved_va))},
        "recomputed": {"train": int(len(rec_tr)), "val": int(len(rec_va))},
        "n_families": out_n_fam,
        "identical": bool(set(saved_tr.tolist()) == set(rec_tr.tolist())
                          and set(saved_va.tolist()) == set(rec_va.tolist())),
        "saved_train_eq_recomputed_val": bool(
            set(saved_tr.tolist()) == set(rec_va.tolist())),
    }

    # 2. per-row IoU in corpus order
    iou = iou_all(model, X)
    out["overall"] = summarize("all", iou)
    for nm, idx in (("saved_train", saved_tr), ("saved_val", saved_va),
                    ("rec_train", rec_tr), ("rec_val", rec_va)):
        out[nm] = summarize(nm, iou[idx])

    # 3. the swap test
    out["fits_recomputed_train_better"] = bool(
        iou[rec_tr].mean() > iou[rec_va].mean())

    # 4. run structure of the high-IoU set, to rule out a shifted ordering
    hi = iou > np.median(iou)
    runs = np.diff(np.concatenate([[0], hi.astype(np.int8), [0]]))
    starts, ends = np.where(runs == 1)[0], np.where(runs == -1)[0]
    out["high_iou_runs"] = {
        "n_runs": int(len(starts)),
        "longest": int((ends - starts).max()) if len(starts) else 0,
        "expected_runs_if_random": float(hi.sum() * (len(hi) - hi.sum()) / len(hi)),
        "note": ("a shifted or block-permuted ordering would show a few enormous runs; "
                 "random labelling gives about n_runs ~ p*(1-p)*N"),
    }

    ok = out["identical"] or out["saved_train_eq_recomputed_val"]
    print("saved train %d / val %d | recomputed train %d / val %d"
          % (out["saved"]["train"], out["saved"]["val"],
             out["recomputed"]["train"], out["recomputed"]["val"]))
    print("identical:", out["identical"],
          "| saved_train == recomputed_val:", out["saved_train_eq_recomputed_val"])
    for nm in ("saved_train", "saved_val", "rec_train", "rec_val"):
        print("  %-12s mean IoU %.4f  median %.4f  p05 %.4f  n %d"
              % (nm, out[nm]["mean"], out[nm]["median"], out[nm]["p05"], out[nm]["n"]))
    print("fits recomputed train better:", out["fits_recomputed_train_better"])
    print("high-IoU runs: %(n_runs)d (expected %(expected_runs_if_random).0f) "
          "longest %(longest)d" % out["high_iou_runs"])
    print("ALIGNED:", ok)
    json.dump(out, open(os.path.join(DATA, "split_alignment.json"), "w"), indent=1)
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
