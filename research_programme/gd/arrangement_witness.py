"""Constructive witness for Proposition 1 (arrangement-invariance of confusion-matrix metrics).

The proposition is proved abstractly: TP/FP/FN/TN are inner products of indicator vectors, so
every metric that factors through them depends only on the multiset of voxel labels, while
component count is not of that form.  A proof is not a demonstration, though, and a reviewer is
entitled to ask for two concrete volumes that a standard evaluation would score as identical
and that differ topologically.

Construction
------------
Take a ground-truth volume ``GT`` consisting of two blobs separated by a one-voxel gap.
Then

  * ``X = GT + {g}`` where ``g`` is the single gap voxel that bridges the two blobs,
  * ``Y = GT + {h}`` where ``h`` is a voxel attached to one blob but not bridging.

Both are one voxel larger than ``GT`` and both add exactly one false positive, so

    TP_X = TP_Y = |GT| + 1,  FP_X = FP_Y = 1,  FN_X = FN_Y = 0,  TN_X = TN_Y = N - |GT| - 1

and therefore accuracy, IoU, Dice, precision, recall, specificity, balanced accuracy and F1
are all *exactly* equal.  But ``g`` closes the only connection between the blobs while ``h``
does not, so ``ncomp(X) = 1`` and ``ncomp(Y) = 2``.

Every metric in the standard battery gives the same number to a single object and to two
objects.  This is what the paper means by blindness being structural rather than a matter of
threshold calibration, and it is checkable in milliseconds.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

CONN26 = np.ones((3, 3, 3), dtype=bool)


def ncomp(v: np.ndarray) -> int:
    """Number of 26-connected components of the occupied set."""
    return int(ndimage.label(np.asarray(v) > 0, structure=CONN26)[1])


def confusion(pred: np.ndarray, gt: np.ndarray) -> dict:
    """Binary confusion matrix as integer counts."""
    p = np.asarray(pred) > 0
    g = np.asarray(gt) > 0
    tp = int(np.sum(p & g))
    fp = int(np.sum(p & ~g))
    fn = int(np.sum(~p & g))
    tn = int(np.sum(~p & ~g))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def battery(c: dict) -> dict:
    """Every confusion-matrix metric the paper discusses, computed from the counts alone."""
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    total = tp + fp + fn + tn
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        "accuracy": (tp + tn) / total if total else 0.0,
        "iou": tp / (tp + fp + fn) if (tp + fp + fn) else 0.0,
        "dice": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "balanced_accuracy": 0.5 * (recall + specificity),
        "f1": 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0,
    }


def build(res: int = 32) -> tuple:
    """Return (gt, X, Y, name_of_bridge, name_of_decoy) on a res^3 grid.

    Two solid slabs with a one-voxel gap. The gap voxel is the only place where adding a
    single voxel can connect them, which is what makes the comparison minimal rather than
    merely different.
    """
    gt = np.zeros((res, res, res), dtype=np.uint8)
    lo, hi = res // 4, 3 * res // 4          # 8 .. 23 on a 32-grid
    mid = res // 2                           # 16 = the single-voxel gap column

    # Two solid blocks separated by exactly one empty x-slice at x == mid.
    gt[lo:mid, lo:hi, lo:hi] = 1
    gt[mid + 1:hi, lo:hi, lo:hi] = 1

    assert ncomp(gt) == 2, f"GT should have exactly two components, got {ncomp(gt)}"

    bridge = gt.copy()
    bridge[mid, mid, mid] = 1                # fills the gap column: 2 components -> 1

    decoy = gt.copy()
    decoy[lo - 1, mid, mid] = 1              # touches the left block, bridges nothing

    return gt, bridge, decoy, "gap voxel (bridges)", "face voxel (decorates)"


def permutation_witness(res: int = 32, seed: int = 0) -> dict:
    """The proposition's strong form, at full scale: same counts, different topology.

    Reviewer finding F18 pointed out that the two-blob witness above is weaker than the
    proposition's own proof, which says the metrics depend only on the multiset of labels and
    are therefore invariant under any re-arrangement of the same voxels. The strong form is
    therefore not "relocating a shape keeps its metrics" -- it does not, because the relocated
    voxels overlap the ground truth differently -- but "two volumes with the same counts have
    the same metrics however differently they are arranged". So we build that at the scale of a
    real shape: a held-out 644-voxel aircraft, and two 644-voxel predictions that are both
    disjoint from it, one a scattered cloud and one a single contiguous slab. Both have
    tp=0, fp=644, fn=644, so every metric is identical to the last bit, while the component
    counts differ by hundreds.
    """
    from gd.splits import load_split

    X = np.asarray(np.load(os.path.join(DATA, "cache32.npy"), mmap_mode="r"))
    if X.ndim == 5:
        X = X[:, 0]
    va = load_split("val", res)
    shape = None
    for idx in va:
        v = (X[idx] > 0)
        if v.any() and int(v.sum()) >= 400:
            shape = np.argwhere(v)
            break
    if shape is None:
        raise SystemExit("no held-out shape with >= 400 voxels; cannot build the witness")

    gt = np.zeros((res, res, res), dtype=np.uint8)
    gt[shape[:, 0], shape[:, 1], shape[:, 2]] = 1
    n = int(gt.sum())

    rng = np.random.default_rng(seed)
    free = np.flatnonzero(gt.ravel() == 0)
    scattered = np.zeros(res ** 3, dtype=np.uint8)
    scattered[rng.choice(free, n, replace=False)] = 1
    scattered = scattered.reshape(res, res, res)

    # one contiguous slab of exactly n voxels, also disjoint from gt
    slab = np.zeros((res, res, res), dtype=np.uint8)
    side = int(np.ceil(n ** (1.0 / 3.0))) + 1
    slab[:side, :side, :side] = 1
    placed = np.argwhere(slab == 1)          # (M, 3) index tuples, not flat offsets
    keep = placed[:n]
    slab = np.zeros((res, res, res), dtype=np.uint8)
    slab[keep[:, 0], keep[:, 1], keep[:, 2]] = 1

    c_scat = confusion(scattered, gt)
    c_slab = confusion(slab, gt)
    m_scat, m_slab = battery(c_scat), battery(c_slab)
    identical = all(abs(m_scat[k] - m_slab[k]) < 1e-15 for k in m_scat)

    return {
        "voxels": n,
        "counts_scattered": c_scat,
        "counts_slab": c_slab,
        "ncomp_scattered": int(ncomp(scattered)),
        "ncomp_slab": int(ncomp(slab)),
        "every_metric_bit_identical": bool(identical),
        "accuracy": m_scat["accuracy"],
        "iou": m_scat["iou"],
        "dice": m_scat["dice"],
        "statement": (
            f"Two {n}-voxel predictions, both disjoint from a real held-out aircraft, one a "
            f"scattered cloud with {int(ncomp(scattered))} components and one a single "
            f"contiguous slab, have identical confusion counts and therefore identical "
            "accuracy, IoU, Dice, precision, recall and F1 to the last bit. This is the strong "
            "form of Proposition 1: the metrics see the multiset, not the arrangement."
        ),
    }


def main() -> int:
    gt, X, Y, label_x, label_y = build(32)

    rows = []
    for name, vol, label in (("bridged", X, label_x), ("decorated", Y, label_y)):
        c = confusion(vol, gt)
        rows.append({"name": name, "added_voxel": label, "ncomp": ncomp(vol),
                     "ncomp_gt": ncomp(gt), "counts": c, "metrics": battery(c)})

    same_counts = rows[0]["counts"] == rows[1]["counts"]
    same_metrics = all(abs(rows[0]["metrics"][k] - rows[1]["metrics"][k]) < 1e-12
                       for k in rows[0]["metrics"])
    topological_difference = rows[0]["ncomp"] != rows[1]["ncomp"]

    # A control the proposition does NOT forbid: a volume whose counts differ must be allowed
    # to score differently. If even this were equal, the witness would be an artefact of the
    # construction rather than a demonstration of arrangement-invariance. Note the control
    # must change the COUNT by an amount that moves a metric -- my first attempt added a
    # detached debris voxel, which adds exactly one false positive and therefore reproduces
    # the same confusion matrix as the bridged volume. My second attempt removed one true
    # positive, which changes the counts but leaves accuracy at (tp+tn)/N untouched: a
    # reviewer pointed out that the control row then printed the SAME accuracy as the main
    # rows, so it demonstrated nothing about accuracy tracking counts. It now adds FIVE false
    # positives, which no metric can absorb.
    far = gt.copy()
    lo, mid = 32 // 4, 32 // 2                # same anchors build() used
    far[lo - 1, mid, mid] = 1                        # one false positive ... then four more
    far[lo - 2, mid, mid] = 1
    far[lo - 3, mid, mid] = 1
    far[lo - 4, mid, mid] = 1
    far[lo - 5, mid, mid] = 1
    c_far = confusion(far, gt)
    counts_differ = c_far != rows[0]["counts"]
    accuracy_differs = (abs(battery(c_far)["accuracy"] - rows[0]["metrics"]["accuracy"]) > 1e-12)

    out = {
        "res": 32,
        "ground_truth": {"ncomp": ncomp(gt), "occupied": int(gt.sum())},
        "rows": rows,
        "checks": {
            "confusion_counts_identical": bool(same_counts),
            "every_metric_identical": bool(same_metrics),
            "component_count_differs": bool(topological_difference),
            "control_counts_differ_for_a_different_volume": bool(counts_differ),
            "control_accuracy_also_differs": bool(accuracy_differs),
        },
        "control": {"name": "five decorating voxels (false positives)", "ncomp": ncomp(far),
                    "counts": c_far, "metrics": battery(c_far)},
        "statement": (
            "Two volumes whose confusion matrix against the same ground truth is identical "
            "(hence whose accuracy, IoU, Dice, precision, recall and F1 are identical) can "
            "differ in component count. Arrangement-invariance is therefore not a defect of "
            "calibration and cannot be repaired by thresholding."
        ),
    }

    os.makedirs(DATA, exist_ok=True)
    out["permutation"] = permutation_witness(32, seed=0)
    path = os.path.join(DATA, "arrangement_witness.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"wrote {path}")
    for r in rows:
        m = r["metrics"]
        print(f"  {r['name']:10s} ncomp={r['ncomp']}  acc={m['accuracy']:.6f}  "
              f"iou={m['iou']:.6f}  dice={m['dice']:.6f}  f1={m['f1']:.6f}  "
              f"prec={m['precision']:.6f}  rec={m['recall']:.6f}")
    print(f"  control    ncomp={ncomp(far)}  acc={battery(c_far)['accuracy']:.6f}")
    p = out["permutation"]
    print(f"  permutation ncomp {p['ncomp_scattered']} vs {p['ncomp_slab']}  "
          f"metrics identical={p['every_metric_bit_identical']}  acc={p['accuracy']:.6f}")
    ok = all(out["checks"].values()) and p["every_metric_bit_identical"]
    print("checks:", out["checks"])
    print("WITNESS OK" if ok else "WITNESS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())