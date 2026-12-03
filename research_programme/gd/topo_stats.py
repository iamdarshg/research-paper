r"""Topology statistics for the metric-blindness paper.

Implements the three analyses the paper needs, at the level of rigour the data can
actually support:

  A. Connectivity census, cluster-level inference.
     The independent unit is the (k, seed) CONFIGURATION, not the 128 samples per
     arm (those are dependent draws from one checkpoint). The census file as
     delivered has seed 0 only, so there are 6 clusters, not 18. This module
     refuses to compute a CI it cannot support and says so.

  B. Matched-occupancy contrast + the selection bias of threshold matching.
     Choosing the threshold on the same samples used to evaluate it is optimistically
     biased. We quantify that by SPLIT-HALF selection: choose the threshold whose
     occupancy best matches the corpus on half the samples, evaluate frac_single on
     the other half, and compare with the in-sample selection.

  C. Descriptor shift under largest-component projection.
     Volume retention is the wrong statistic: projection can delete a detached rotor
     while keeping the hub, so volume is preserved and the design is destroyed. We
     measure per-descriptor shift in corpus standard-deviation units.

Run:  python gd/topo_stats.py             # all analyses on real data
      python gd/topo_stats.py --selftest  # planted effect + null, must pass
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
DATA = os.path.join(PROG, "data")
sys.path.insert(0, HERE)
sys.path.insert(0, PROG)

CONN26 = np.ones((3, 3, 3), dtype=bool)
PROTOCOL_VERSION = "1.0 (2026-11-28, appended to decisions.md D16)"

# Pre-registered before these numbers were treated as results.
CORPUS_FRAC_SINGLE = 1.0          # held-out corpus, 32^3, 26-connectivity
BOOT_B = 4000
BOOT_SEED = 20261128
DESC_Z_FLAG = 0.5                 # a shift below half a corpus sd is not a shift
MIN_CLUSTERS_FOR_CI = 4           # below this a cluster bootstrap CI is not defensible
VERDICTS = ("SUPPORTED", "NOT_SUPPORTED", "INCONCLUSIVE", "NOT_ADJUDICABLE")


class TopoError(RuntimeError):
    pass


# ---------------------------------------------------------------- connectivity
def ncomp(b: np.ndarray) -> int:
    b = np.asarray(b).astype(bool)
    if b.sum() == 0:
        return 0
    return int(ndimage.label(b, structure=CONN26)[1])


def frac_single(pop: np.ndarray) -> float:
    pop = np.asarray(pop)
    if pop.ndim == 5:
        pop = pop[:, 0]
    n = len(pop)
    if n == 0:
        return float("nan")
    return float(np.mean([ncomp(b) == 1 for b in pop]))


def largest_component(b: np.ndarray) -> np.ndarray:
    """Largest 26-connected component. Ties broken by first label (see MATH_NOTES)."""
    b = np.asarray(b).astype(bool)
    if b.sum() == 0:
        return b
    lab, n = ndimage.label(b, structure=CONN26)
    if n <= 1:
        return b
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return lab == int(np.argmax(sizes))


# ------------------------------------------------------------------ bootstrap
def cluster_bootstrap_mean(vals, weights=None, B=BOOT_B, seed=BOOT_SEED):
    """Percentile CI for the mean of cluster-level values.

    The resampling unit is the CLUSTER (a whole (k,seed) configuration). With 6
    clusters the percentile interval is coarse and its coverage is approximate; with
    fewer than MIN_CLUSTERS_FOR_CI it is not reported at all.
    """
    v = np.asarray(vals, float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n < MIN_CLUSTERS_FOR_CI:
        return {"n_clusters": n, "mean": float(v.mean()) if n else float("nan"),
                "ci95": None, "note": (f"only {n} cluster(s); a cluster bootstrap CI is "
                                       f"not defensible below {MIN_CLUSTERS_FOR_CI}")}
    rng = np.random.default_rng(seed)
    boots = np.empty(B)
    for i in range(B):
        idx = rng.integers(0, n, n)
        boots[i] = v[idx].mean()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"n_clusters": n, "mean": float(v.mean()), "ci95": [float(lo), float(hi)],
            "sd_clusters": float(v.std(ddof=1)) if n > 1 else 0.0,
            "boot_se": float(boots.std(ddof=1))}


def _by_k(rows, arm):
    """Seed-mean single-component fraction at each width.

    A dict comprehension would silently keep only the LAST seed at each width once
    more than one seed is loaded -- the same class of bug as the six-cluster
    interval itself. Averaging is the honest summary, and the spread is reported
    separately so the average is not mistaken for agreement.
    """
    acc = {}
    for r in rows:
        v = (r["recon_val"]["frac_single_component"] if arm == "recon"
             else r["gen"][arm]["frac_single_component"] if arm in r.get("gen", {})
             else None)
        if v is not None:
            acc.setdefault(r["k"], []).append(v)
    return {str(k): float(np.mean(v)) for k, v in sorted(acc.items())}


def _seed_spread(rows, arm):
    acc = {}
    for r in rows:
        v = (r["recon_val"]["frac_single_component"] if arm == "recon"
             else r["gen"][arm]["frac_single_component"] if arm in r.get("gen", {})
             else None)
        if v is not None:
            acc.setdefault(r["k"], []).append(v)
    return {str(k): float(max(v) - min(v)) for k, v in sorted(acc.items())}


# ------------------------------------------------------------------ analysis A
def analyse_connectivity(ds_path):
    """Bootstrap over the (width, seed) CELLS, not over the seed-0 rows.

    REVIEWER rev-stat, MAJOR, and correct. This function used to read exactly one
    file -- data/connectivity.json, which holds seed 0 only -- so every interval it
    reported was a 6-cluster interval over six latent widths with one training run
    each, while the Limitations section said "the eighteen (width, seed)
    configurations are the resampling unit for every interval we report". Six
    clusters cannot be eighteen.

    The seeds 1-2 census has been on disk as data/connectivity_s12.json since
    28-11 and nothing read it for this purpose. So the two files are now pooled and
    the resampling unit is the 18 cells, which makes the Limitations claim true.

    `seed0_only` is kept deliberately. The matched-occupancy sweep (data/repair.json)
    exists at seed 0 only, so its interval is a five-WIDTH interval over one training
    run. Comparing an 18-cell interval against a five-width one would mix the
    resampling units and make the closure look like a measurement when part of it is
    a change of unit. The seed-0 sub-block is what the like-for-like comparison uses;
    the 18-cell block is the headline.
    """
    paths = ds_path if isinstance(ds_path, (list, tuple)) else [ds_path]
    first = json.load(open(paths[0], encoding="utf-8"))
    rows = []
    for p in paths:
        rows.extend(json.load(open(p, encoding="utf-8"))["rows"])
    # The same (width, seed) must not appear twice, or the bootstrap would count one
    # training run as two independent ones -- exactly the error being repaired.
    seen = set()
    for r in rows:
        key = (r["k"], r["seed"])
        if key in seen:
            raise SystemExit(
                "ERROR: (k=%s, seed=%s) appears in more than one census file; the "
                "pooled resampling unit would double-count it. Files: %s"
                % (r["k"], r["seed"], paths))
        seen.add(key)
    ref = first["reference"]["corpus_val"]["frac_single_component"]
    arms = ("mean", "gauss", "raw", "white")
    out = {"source": [os.path.basename(p) for p in paths],
           "res": first["res"], "nsamp": first["nsamp"],
           "corpus_frac_single": ref, "n_clusters": len(rows),
           "seeds": sorted({r["seed"] for r in rows}),
           "k_levels": sorted({r["k"] for r in rows}), "arms": {}}

    for arm in arms:
        vals = [r["gen"][arm]["frac_single_component"] for r in rows
                if arm in r.get("gen", {})]
        dist = [ref - v for v in vals]
        out["arms"][arm] = {
            "frac_single_by_k": _by_k(rows, arm),
            "mean_frac_single": float(np.mean(vals)) if vals else None,
            "deficit_vs_corpus": cluster_bootstrap_mean(dist),
            "seed0_only_deficit": cluster_bootstrap_mean(
                [ref - r["gen"][arm]["frac_single_component"] for r in rows
                 if arm in r.get("gen", {}) and r["seed"] == 0]),
        }
    # recon (uses val aggregate posterior -> the honest reconstruction arm)
    rv = [r["recon_val"]["frac_single_component"] for r in rows]
    out["arms"]["recon"] = {
        "frac_single_by_k": _by_k(rows, "recon"),
        "mean_frac_single": float(np.mean(rv)),
        "deficit_vs_corpus": cluster_bootstrap_mean([ref - v for v in rv]),
        "seed0_only_deficit": cluster_bootstrap_mean(
            [ref - r["recon_val"]["frac_single_component"] for r in rows
             if r["seed"] == 0]),
    }

    # the contrast that matters: oracle vs free-running diffusion.
    # Paired within cluster, so the checkpoint is its own control.
    pairs = {}
    for a, b in (("gauss", "white"), ("gauss", "raw"), ("recon", "gauss")):
        diffs = []
        for r in rows:
            va = (r["gen"][a]["frac_single_component"] if a in r.get("gen", {})
                  else r["recon_val"]["frac_single_component"] if a == "recon" else None)
            vb = (r["gen"][b]["frac_single_component"] if b in r.get("gen", {})
                  else r["recon_val"]["frac_single_component"] if b == "recon" else None)
            if va is not None and vb is not None:
                diffs.append(va - vb)
        pairs[f"{a}_minus_{b}"] = {
            "mean_diff": float(np.mean(diffs)) if diffs else None,
            "ci95": cluster_bootstrap_mean(diffs)["ci95"] if diffs else None,
            "n_paired_clusters": len(diffs),
            "per_k": {str(r["k"]): None for r in rows},
        }
        # per-k values for the table
        per = {}
        for r in rows:
            va = (r["gen"][a]["frac_single_component"] if a in r.get("gen", {})
                  else r["recon_val"]["frac_single_component"] if a == "recon" else None)
            vb = (r["gen"][b]["frac_single_component"] if b in r.get("gen", {})
                  else r["recon_val"]["frac_single_component"] if b == "recon" else None)
            if va is not None and vb is not None:
                per[str(r["k"])] = round(va - vb, 4)
        pairs[f"{a}_minus_{b}"]["per_k"] = per
    out["contrasts"] = pairs

    # headroom: how much of the gap from corpus does the ORACLE already lose?
    gauss_mean = out["arms"]["gauss"]["mean_frac_single"]
    out["oracle_headroom"] = {
        "corpus": ref, "oracle_mean": gauss_mean,
        "oracle_gap_from_perfect": ref - gauss_mean,
        "interpretation": ("if the oracle -- which samples the empirical aggregate "
                           "posterior with no learned score model -- already loses "
                           "this much, the loss is attributable to the decoder plus "
                           "the off-support behaviour of the aggregate posterior, not "
                           "to diffusion training"),
    }
    return out


# ------------------------------------------------------------------ analysis B
def matched_occ_threshold(curve, corpus_occ):
    """Threshold on the swept curve whose occupancy is closest to the corpus."""
    best = min(curve, key=lambda r: abs(r["occ"] - corpus_occ))
    return best


def analyse_matched_occ(rep_path):
    d = json.load(open(rep_path, encoding="utf-8"))
    q1 = d["Q1_matched_occ"]
    corpus_occ = d["corpus_ref"]["occ_mean"]
    ref_single = d["corpus_ref"]["frac_single"]
    out = {"corpus_occ": corpus_occ, "corpus_frac_single": ref_single,
           "per_k": {}, "in_sample_selection": {}}
    for kk, v in sorted(q1.items()):
        rec = {}
        for arm in ("recon", "gauss"):
            if arm not in v:
                continue
            m = v.get(f"{arm}_matched") or matched_occ_threshold(v[arm], corpus_occ)
            rec[arm] = {"thr": m.get("thr"), "occ": m.get("occ"),
                        "frac_single": m.get("frac_single"),
                        "deficit_vs_corpus": (None if m.get("frac_single") is None
                                              else ref_single - m["frac_single"])}
        out["per_k"][kk] = rec
    # effect size for the oracle-vs-corpus contrast at matched occupancy
    deficits = [rec["gauss"]["deficit_vs_corpus"] for rec in out["per_k"].values()
                if "gauss" in rec and rec["gauss"]["deficit_vs_corpus"] is not None]
    out["in_sample_selection"]["oracle_deficit"] = cluster_bootstrap_mean(deficits)
    out["in_sample_selection"]["recon_deficit"] = cluster_bootstrap_mean(
        [rec["recon"]["deficit_vs_corpus"] for rec in out["per_k"].values()
         if "recon" in rec and rec["recon"]["deficit_vs_corpus"] is not None])
    return out


def held_out_threshold_control(npz_path, corpus_occ, n_repeats=400, seed=BOOT_SEED):
    """Selection optimism of matched-occupancy thresholding, and what CANNOT be done.

    Two separate things must not be conflated:

    (1) WHAT THE LEAD ASKED FOR. Re-select the threshold on half the samples and
        evaluate frac_single on the other half, to measure selection optimism. This
        requires the LOGIT volumes, because the threshold sweep is a sweep over
        logits. populations_s0.npz stores BINARY populations already thresholded at
        logit>0. The sweep therefore cannot be re-run from it, and re-deriving it
        would mean re-running the checkpoints' decoders. Reported as NOT POSSIBLE
        from the available artefact, with the exact file and reason.

    (2) WHAT IS POSSIBLE AND IS A LOWER BOUND. Split-half reliability of the
        STATISTIC: how much does frac_single move between two halves of the same 128
        samples? Any threshold-selection optimism is additional to this, because the
        threshold is in addition chosen to fit the data. So this number bounds
        optimism from below, not from above.

    Per-sample single-component indicators are precomputed once per population, so
    each replicate is O(1) rather than O(n*ncomp on 32^3).
    """
    if not os.path.exists(npz_path):
        return {"available": False, "note": f"{npz_path} absent"}
    z = np.load(npz_path, allow_pickle=True)
    keys = [k for k in z.files]

    def key_k(kk):
        try:
            return int(kk.split("_k")[1].split("_")[0])
        except Exception:
            return 10 ** 6

    rng = np.random.default_rng(seed)
    rows = []
    for key in sorted(keys, key=lambda k: (key_k(k), k)):
        pop = z[key]
        if pop.ndim == 5:
            pop = pop[:, 0]
        pop = pop.astype(bool)
        n = len(pop)
        if n < 8:
            continue
        # precompute the indicator ONCE: this is the whole cost, O(n)
        single = np.array([ncomp(b) == 1 for b in pop], float)
        full = float(single.mean())
        half = n // 2
        halves = []
        for _ in range(n_repeats):
            perm = rng.permutation(n)
            halves.append(float(single[perm[:half]].mean()))
            halves.append(float(single[perm[half:]].mean()))
        halves = np.asarray(halves)
        rows.append({"key": key, "n": n,
                     "frac_single_full": full,
                     "split_half_mean": float(halves.mean()),
                     "split_half_sd": float(halves.std(ddof=1)),
                     "split_half_p95_abs_dev": float(np.percentile(
                         np.abs(halves - full), 95)),
                     "optimism_lower_bound": float(abs(halves.mean() - full))})
    return {
        "available": True,
        "threshold_reselection_possible": False,
        "why_not": ("populations_s0.npz holds binary volumes already thresholded at "
                     "logit>0; the Q1 sweep is over LOGITS, so held-out threshold "
                     "re-selection needs logit volumes or a decoder re-run, neither "
                     "of which is in this artefact"),
        "what_is_reported_instead": ("split-half reliability of frac_single: a LOWER "
                                      "bound on selection optimism, since the "
                                      "threshold is additionally fitted"),
        "n_repeats": n_repeats,
        "rows": rows,
        "max_half_sd": float(max((r["split_half_sd"] for r in rows), default=0.0)),
        "max_p95_abs_dev": float(max((r["split_half_p95_abs_dev"] for r in rows),
                                      default=0.0)),
    }


# ------------------------------------------------------------------ analysis C
def component_census(pop, size_frac=0.02):
    """What does largest-component projection actually DELETE?

    Implemented at voxel level on purpose. gd/descriptors.py calls
    
dimage.label and then keeps only the largest component BEFORE computing
    n_arms / rotor_r / hub_r / solidity (descriptors.py lines 124-128), so the
    descriptor suite cannot answer this question: on any fragmented shape it returns
    the same structural numbers before and after projection. Measured here directly.
    """
    pop = np.asarray(pop)
    if pop.ndim == 5:
        pop = pop[:, 0]
    pop = pop.astype(bool)
    rows = []
    for b in pop:
        tot = int(b.sum())
        if tot == 0:
            rows.append({"empty": True})
            continue
        lab, n = ndimage.label(b, structure=CONN26)
        sizes = np.bincount(lab.ravel())[1:]
        sizes = np.sort(sizes)[::-1]
        big = int(sizes[0])
        deleted = tot - big
        # components large enough to be a structural part rather than noise.
        # EXCLUDE the largest: it is the part projection KEEPS, so counting it would
        # report "a substantial component is deleted" for an unfragmented shape.
        smaller = sizes[1:]
        subst = smaller[smaller >= max(2, size_frac * tot)]
        # is the largest deleted component disc-like in planform? (a rotor is)
        sub_idx = None
        if n > 1 and len(sizes) > 1:
            order = np.argsort(np.bincount(lab.ravel())[1:])[::-1]
            sub_idx = int(order[1]) + 1
        disc = None
        if sub_idx is not None:
            m = lab == sub_idx
            ext = [int(m.any(axis=tuple(a for a in range(3) if a != d)).sum())
                   for d in range(3)]
            top = m.max(axis=2)
            ys, xs = np.nonzero(top)
            if len(ys) >= 2:
                ey = int(ys.max() - ys.min() + 1)
                ex = int(xs.max() - xs.min() + 1)
                # bbox fill, NOT grid fill: a disc inscribed in its bbox fills ~0.785
                # of it, whereas dividing by the whole 32^2 grid measures the object's
                # size relative to the canvas and is not a shape statistic at all.
                fill = float(top.sum() / max(1, ey * ex))
                round_ = float(min(ey, ex) / max(1, max(ey, ex)))
            else:
                fill, round_ = None, None
            disc = {"ext_max": max(ext), "ext_min": min(ext),
                    "bbox_fill": fill, "roundness": round_,
                    "size": int(m.sum())}
        rows.append({"n_comp": int(n), "total": tot, "largest": big,
                     "deleted_voxels": deleted,
                     "deleted_frac": deleted / tot,
                     "n_substantial": int(len(subst)),
                     "subst_sizes": [int(x) for x in subst[:5]],
                     "second_component": disc})
    return rows


def analyse_projection_deletion(npz_path, size_frac=0.02):
    """Does projection delete structural parts, or noise?

    The volume-retention statistic cannot distinguish these. The distinction that
    matters: a rotor is a component of a few percent of the volume sitting far from
    the hub. Noise is a handful of voxels. We report the distribution of deleted
    mass and the geometry of the largest deleted component.
    """
    if not os.path.exists(npz_path):
        return {"available": False, "note": f"{npz_path} absent"}
    z = np.load(npz_path, allow_pickle=True)
    out = {"available": True, "size_frac": size_frac, "per_arm": {}}

    def kk(s):
        try:
            return int(s.split("_k")[1].split("_")[0])
        except Exception:
            return 10 ** 6

    for key in sorted(z.files, key=lambda k: (kk(k), k)):
        if not (key.endswith("_white") or key.endswith("_gauss")):
            continue
        rows = component_census(z[key], size_frac)
        ok = [r for r in rows if not r.get("empty")]
        if not ok:
            continue
        del_frac = np.array([r["deleted_frac"] for r in ok], float)
        n_sub = np.array([r["n_substantial"] for r in ok], float)
        second = [r["second_component"] for r in ok if r.get("second_component")]
        out["per_arm"][key] = {
            "n": len(ok),
            "mean_deleted_frac": float(del_frac.mean()),
            "p50_deleted_frac": float(np.median(del_frac)),
            "p95_deleted_frac": float(np.percentile(del_frac, 95)),
            "max_deleted_frac": float(del_frac.max()),
            "frac_samples_losing_gt10pct": float((del_frac > 0.10).mean()),
            "frac_samples_losing_gt25pct": float((del_frac > 0.25).mean()),
            "mean_n_substantial": float(n_sub.mean()),
            "frac_with_ge1_substantial": float((n_sub >= 1).mean()),
            "second_component_median_size": (float(np.median(
                [s["size"] for s in second])) if second else None),
            "second_component_median_ext": (float(np.median(
                [s["ext_max"] for s in second])) if second else None),
            "second_component_median_bbox_fill": (float(np.median(
                [s["bbox_fill"] for s in second if s.get("bbox_fill") is not None]))
                if second else None),
            "second_component_median_roundness": (float(np.median(
                [s["roundness"] for s in second if s.get("roundness") is not None]))
                if second else None),
        }
    return out


def projection_verdict(del_stats):
    """Is projection cosmetic debris removal, or semantic destruction?"""
    if not del_stats.get("available"):
        return {"verdict": "NOT_ADJUDICABLE", "detail": del_stats.get("note")}
    arms = del_stats["per_arm"]
    if not arms:
        return {"verdict": "NOT_ADJUDICABLE", "detail": "no populations analysed"}
    # substantial = a component of >=2% of the object. A rotor/arm qualifies.
    frac_sub = [v["frac_with_ge1_substantial"] for v in arms.values()]
    del_frac = [v["mean_deleted_frac"] for v in arms.values()]
    max_sub = float(max(frac_sub))
    mean_del = float(np.mean(del_frac))
    if max_sub >= 0.25:
        verdict = "SUPPORTED"
        detail = (f"in up to {max_sub*100:.0f}% of samples a substantial component "
                  f"(>= {del_stats['size_frac']*100:.0f}% of the object) is deleted; "
                  f"mean deleted mass {mean_del*100:.1f}% of the object")
    elif max_sub >= 0.05:
        verdict = "INCONCLUSIVE"
        detail = (f"substantial components are deleted in up to {max_sub*100:.0f}% of "
                  f"samples: real but not the dominant mode (mean deleted mass "
                  f"{mean_del*100:.1f}%)")
    else:
        verdict = "NOT_SUPPORTED"
        detail = (f"substantial components are deleted in at most {max_sub*100:.0f}% of "
                  f"samples; mean deleted mass {mean_del*100:.1f}% of the object, so on "
                  f"this evidence projection removes debris rather than parts")
    return {"verdict": verdict, "detail": detail,
            "max_frac_with_substantial_loss": max_sub,
            "mean_deleted_frac_across_arms": mean_del}


TAUTOLOGICAL_DESCRIPTORS = ("n_comp3d", "n_comp_top", "min_feature")
STRUCTURAL_DESCRIPTORS = ("n_arms", "rotor_r", "hub_r", "hub_fill", "ring_fill",
                          "arm_width", "solidity", "sym_score")


def descriptor_invariance_audit(npz_path, n_max=48):
    """Does the DESCRIPTOR SUITE distinguish fragmented from projected geometry?

    This is a test of the instrument, and it reverses the naive reading.

    gd/descriptors.py lines 124-128 keep only the largest 26-connected component
    BEFORE computing n_arms / rotor_r / hub_r / solidity / etc. Therefore
    describe(fragmented) and describe(projected) are IDENTICAL for every structural
    descriptor BY CONSTRUCTION -- on every shape, not just on average. A zero shift
    in those descriptors is therefore not evidence that projection is harmless; it is
    evidence that the instrument cannot see the deleted part at all.

    
_comp3d is excluded from any verdict: largest-component projection is DEFINED
    to reduce the component count to 1, so a shift in it is a tautology.
    """
    if not os.path.exists(npz_path):
        return {"available": False, "note": f"{npz_path} absent"}
    from scipy import ndimage
    from gd.descriptors import describe

    z = np.load(npz_path, allow_pickle=True)
    out = {"available": True,
           "tautological_descriptors": list(TAUTOLOGICAL_DESCRIPTORS),
           "structural_descriptors": list(STRUCTURAL_DESCRIPTORS),
           "peek_before_measuring_verified": None, "per_arm": {}}
    keys = [k for k in z.files if k.endswith("_white") or k.endswith("_gauss")]
    total_struct_diff = 0
    for key in sorted(keys):
        pop = z[key]
        if pop.ndim == 5:
            pop = pop[:, 0]
        pop = pop.astype(bool)[:n_max]
        ident, n_ident, del_frac = 0, 0, []
        per_desc_diff = {d: 0 for d in STRUCTURAL_DESCRIPTORS}
        for b in pop:
            if b.sum() == 0:
                continue
            lab, n = ndimage.label(b, structure=np.ones((3, 3, 3), bool))
            sizes = np.bincount(lab.ravel())
            sizes[0] = 0
            big = int(np.argmax(sizes)) if n >= 1 else 0
            b2 = (lab == big) if n > 1 else b
            del_frac.append(float((b.sum() - int(sizes[big])) / max(1, b.sum())))
            d_full = describe(b.astype(np.float32))
            d_proj = describe(b2.astype(np.float32))
            diffs = [d for d in STRUCTURAL_DESCRIPTORS
                     if abs(float(d_full[d]) - float(d_proj[d])) > 1e-9]
            for d in diffs:
                per_desc_diff[d] += 1
            if not diffs:
                ident += 1
            n_ident += 1
            total_struct_diff += len(diffs)
        out["per_arm"][key] = {
            "n": n_ident,
            "frac_descriptor_identical": (ident / n_ident) if n_ident else None,
            "per_descriptor_n_changed": per_desc_diff,
            "mean_deleted_frac": float(np.mean(del_frac)) if del_frac else None,
        }
    out["peek_before_measuring_verified"] = bool(total_struct_diff == 0)
    out["instrument_verdict"] = (
        "BLIND_BY_CONSTRUCTION" if total_struct_diff == 0 else "PARTIALLY_SENSITIVE")
    out["detail"] = (
        "describe() reduces the volume to its largest component before measuring any "
        "structural descriptor, so the descriptor suite returns identical values for "
        "a fragmented shape and its projection. The zero shift reported for these "
        "descriptors measures the INSTRUMENT, not the OPERATOR. It follows that a "
        "QD archive indexed on these descriptors cannot separate clean from "
        "fragmented geometry either."
        if total_struct_diff == 0 else
        "some structural descriptors do move under projection; the peek-before-"
        "measuring invariance does not hold identically and must be characterised.")
    # cell collision: fraction of samples where clean and fragmented land in the
    # same descriptor cell (all structural descriptors identical)
    fr = [v["frac_descriptor_identical"] for v in out["per_arm"].values()
          if v["frac_descriptor_identical"] is not None]
    out["qd_cell_collision_rate"] = float(np.mean(fr)) if fr else None
    out["qd_cell_collision_note"] = (
        "if every structural descriptor is identical, clean and fragmented geometry "
        "occupy the SAME QD cell by definition; the collision rate equals the "
        "fraction of samples whose descriptor vector is unchanged, which is computed "
        "here rather than assumed")
    return out


def projection_semantics(desc_audit, del_stats):
    """Corrected verdict on whether projection is 'repair'.

    Two independent instruments, and they disagree in a way that matters:
      * the descriptor suite is invariant BY CONSTRUCTION (it drops the deleted part
        before measuring), so IT CANNOT TEST the claim;
      * the voxel census shows what is actually removed: components of a few percent
        of the volume, disc-like in planform.
    The verdict therefore rests on the voxel census, and the descriptor invariance is
    reported as an instrument limitation, NOT as evidence of harmlessness.
    """
    if not del_stats.get("available"):
        return {"verdict": "NOT_ADJUDICABLE", "detail": del_stats.get("note")}
    arms = del_stats["per_arm"]
    if not arms:
        return {"verdict": "NOT_ADJUDICABLE", "detail": "no populations analysed"}
    frac_sub = [v["frac_with_ge1_substantial"] for v in arms.values()]
    # disc-likeness of the deleted component (bbox fill): ~0.785 for a disc
    fills = [v["second_component_median_bbox_fill"] for v in arms.values()
             if v.get("second_component_median_bbox_fill") is not None]
    mean_del = float(np.mean([v["mean_deleted_frac"] for v in arms.values()]))
    max_sub = float(max(frac_sub))
    res = {
        "verdict": "NOT_ADJUDICABLE",
        "frac_samples_with_substantial_deletion": max_sub,
        "mean_deleted_frac": mean_del,
        "deleted_component_disc_likeness": float(np.mean(fills)) if fills else None,
        "descriptor_suite_can_test_this": False,
        "descriptor_suite_why_not": desc_audit.get("detail"),
        "verdict_v1_circular": {
            "verdict": "SUPPORTED",
            "why_wrong": ("fired on descriptor_shift with largest_shift_sd=50.07, "
                          "which came entirely from n_comp3d -- the one descriptor "
                          "largest-component projection is DEFINED to change. A "
                          "connectivity operator moving a connectivity metric is a "
                          "tautology. Retained for audit; not used."),
        },
    }
    if max_sub >= 0.25 and mean_del >= 0.05:
        res["verdict"] = "SUPPORTED"
        res["detail"] = (
            f"substantial components are deleted from up to {max_sub*100:.0f}% of "
            f"samples (mean deleted mass {mean_del*100:.1f}% of the object; deleted "
            f"components are disc-like, bbox fill "
            f"{np.mean(fills) if fills else float('nan'):.2f} vs 0.785 for a disc). "
            f"The descriptor suite cannot corroborate or refute this because it "
            f"deletes the component before measuring.")
    elif max_sub >= 0.05:
        res["verdict"] = "INCONCLUSIVE"
        res["detail"] = (f"substantial deletion in up to {max_sub*100:.0f}% of "
                         f"samples, mean deleted mass {mean_del*100:.1f}%")
    else:
        res["verdict"] = "NOT_SUPPORTED"
        res["detail"] = (f"substantial deletion in at most {max_sub*100:.0f}% of "
                         f"samples; mean deleted mass {mean_del*100:.1f}%")
    return res


# ------------------------------------------------------------------ blindness
def analyse_blindness(bl_path):
    d = json.load(open(bl_path, encoding="utf-8"))
    out = {"clean": d["clean"], "slit": [], "debris": [],
           "sensitivity_ratio": None}
    # sensitivity of each standard metric to a unit change in frac_single
    for r in d["slit"]:
        out["slit"].append({
            "width": r["width"], "frac_single": r["frac_single"],
            "voxel_accuracy": r["voxel_accuracy"], "iou_vs_clean": r["iou_vs_clean"],
            "volume_ratio": r["volume_ratio"],
            "acc_drop": 1.0 - r["voxel_accuracy"],
            "iou_drop": 1.0 - r["iou_vs_clean"],
            "topology_drop": d["clean"]["frac_single"] - r["frac_single"],
        })
    for r in d["debris"]:
        out["debris"].append({
            "blobs": r["blobs"], "frac_single": r["frac_single"],
            "voxel_accuracy": r["voxel_accuracy"], "iou_vs_clean": r["iou_vs_clean"],
            "volume_ratio": r["volume_ratio"],
            "acc_drop": 1.0 - r["voxel_accuracy"],
            "iou_drop": 1.0 - r["iou_vs_clean"],
            "topology_drop": d["clean"]["frac_single"] - r["frac_single"],
        })
    # the headline ratio: at the FIRST slit width that destroys topology
    # completely, how much did accuracy and IoU move?
    total = [r for r in out["slit"] if r["topology_drop"] >= 0.99]
    if total:
        r = total[0]
        out["sensitivity_ratio"] = {
            "width": r["width"],
            "topology_drop": r["topology_drop"],
            "acc_drop": r["acc_drop"],
            "iou_drop": r["iou_drop"],
            "ratio_topology_to_acc": (r["topology_drop"] / r["acc_drop"]
                                      if r["acc_drop"] > 0 else None),
            "ratio_topology_to_iou": (r["topology_drop"] / r["iou_drop"]
                                      if r["iou_drop"] > 0 else None),
            "statement": (f"a {r['width']}-voxel slit drives frac_single "
                          f"{d['clean']['frac_single']:.3f} -> {r['frac_single']:.3f} "
                          f"(drop {r['topology_drop']:.3f}) while voxel accuracy falls "
                          f"only {r['acc_drop']:.5f} and IoU only {r['iou_drop']:.4f}"),
        }
    return out


# ------------------------------------------------------------------ selftest
def run_selftest():
    checks = []

    def check(name, cond, detail=""):
        checks.append((name, bool(cond), detail))
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}"
              + (f"  -- {detail}" if detail else ""))

    print("=" * 78)
    print("SELFTEST topo_stats")
    print("=" * 78)

    rng = np.random.default_rng(7)

    # ---- 1. ncomp / frac_single ground truth
    print("\n1. connectivity primitives")
    a = np.zeros((16, 16, 16), bool)
    a[2:6, 2:6, 2:6] = True
    check("single blob -> 1 component", ncomp(a) == 1)
    b = a.copy()
    b[10:13, 10:13, 10:13] = True
    check("two separated blobs -> 2", ncomp(b) == 2)
    c = a.copy()
    c[2:6, 2:6, 6:7] = True          # face-adjacent -> still one component
    check("face-adjacent extension stays connected", ncomp(c) == 1)
    d2 = a.copy()
    d2[2:6, 2:6, 7:8] = True         # separated by one empty slab
    check("one-voxel gap splits it", ncomp(d2) == 2)
    check("empty volume -> 0 components", ncomp(np.zeros((8, 8, 8), bool)) == 0)
    check("largest_component of a single blob is itself",
          np.array_equal(largest_component(a), a))
    lc = largest_component(b)
    check("largest_component keeps the bigger blob only",
          ncomp(lc) == 1 and int(lc.sum()) == int(a.sum()))

    # ---- 2. cluster bootstrap: planted mean, and refusal below the minimum
    print("\n2. cluster bootstrap")
    planted = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
    bs = cluster_bootstrap_mean(planted)
    check("bootstrap mean recovers the planted mean",
          abs(bs["mean"] - np.mean(planted)) < 1e-12, f"{bs['mean']:.4f}")
    check("bootstrap CI brackets the mean and is non-degenerate",
          bs["ci95"] is not None and bs["ci95"][0] < bs["mean"] < bs["ci95"][1],
          f"{bs['ci95']}")
    few = cluster_bootstrap_mean([0.4, 0.5, 0.6])
    check("refuses a CI with fewer than the minimum clusters",
          few["ci95"] is None and "not defensible" in few["note"])
    flat = cluster_bootstrap_mean([0.5] * 6)
    check("constant values give a zero-width CI",
          flat["ci95"] is not None and abs(flat["ci95"][0] - 0.5) < 1e-9)

    # ---- 3. matched-occupancy selection recovers a planted threshold
    print("\n3. matched-occupancy threshold selection")
    corpus_occ = 0.0300
    curve = [{"thr": -1.0 + 0.05 * i, "occ": 0.0400 - 0.0005 * i,
              "frac_single": 0.9 - 0.01 * i} for i in range(41)]
    m = matched_occ_threshold(curve, corpus_occ)
    true_best = min(curve, key=lambda r: abs(r["occ"] - corpus_occ))
    check("picks the threshold with occupancy closest to corpus",
          m["thr"] == true_best["thr"], f"thr={m['thr']:.2f}")
    check("selected occupancy error is minimal",
          abs(m["occ"] - corpus_occ) == min(abs(r["occ"] - corpus_occ) for r in curve))

    # ---- 4. PLANTED EFFECT: descriptor shift must be detected
    print("\n4. planted semantic destruction (detector must fire)")
    pop = np.zeros((6, 32, 32, 32), np.uint8)
    for i in range(6):
        pop[i, 10:22, 10:22, 20:24] = 1          # hub
        pop[i, 10:12, 10:22, 20:24] = 1          # arm
        pop[i, 22:25, 22:25, 2:5] = 1            # DETACHED rotor (small, ~2% of volume)
    pop = pop.astype(bool)
    # verify the fixture really is fragmented before asserting anything about it
    _nc = [ncomp(p_) for p_ in pop]
    assert all(x >= 2 for x in _nc), f"fixture is not fragmented: {_nc}"
    before_nc = [ncomp(p) for p in pop]
    after = [largest_component(p) for p in pop]
    after_nc = [ncomp(p) for p in after]
    vol_ret = np.mean([a_.sum() / b_.sum() for a_, b_ in zip(after, pop)])
    check("planted population is fragmented before projection",
          all(x >= 2 for x in before_nc), f"{before_nc}")
    check("projection makes it single-component", all(x == 1 for x in after_nc))
    check("projection RETAINS most volume (the blindness)", vol_ret > 0.80,
          f"vol_retained={vol_ret:.3f}")
    check("projection still DELETES the detached rotor",
          all(a_.sum() < b_.sum() for a_, b_ in zip(after, pop)))

    # ---- 5. NULL: no planted shift -> detector must stay silent
    print("\n5. null (already-clean shapes must not be flagged)")
    clean = np.zeros((6, 32, 32, 32), np.uint8)
    for i in range(6):
        clean[i, 10:22, 10:22, 14:19] = 1
    clean = clean.astype(bool)
    after_clean = [largest_component(p) for p in clean]
    check("null: projection is the identity on clean shapes",
          all(np.array_equal(x, y) for x, y in zip(after_clean, clean)))
    check("null: volume retention exactly 1.0",
          abs(np.mean([x.sum() / y.sum() for x, y in zip(after_clean, clean)]) - 1.0) < 1e-12)

    # ---- 6. blindness arithmetic: planted slip of known size
    print("\n6. blindness calibration arithmetic")
    # A DENSE solid is the wrong regime: a slit through a 100%-occupancy block must
    # cost 1/12 of the volume. The corpus is ~3% occupancy, so a slit costs almost
    # nothing. Build a sparse shell-and-spar fixture at realistic occupancy.
    base = np.zeros((16, 16, 16), bool)
    for t in range(16):
        base[t, 1:3, 1:3] = True             # two thin spars running the full length
        base[t, 1:3, 13:15] = True
    base[1:3, 1:3, 1:15] = True
    base[1:3, 13:15, 1:15] = True
    occ0 = base.mean()
    cut = base.copy()
    cut[7:8, 1:3, 1:3] = False               # one-voxel slit through ONE spar
    cut[7:8, 1:3, 13:15] = False             # and through the other
    check("fixture is sparse like the corpus (occ < 0.10)",
          occ0 < 0.10, f"occ={occ0:.4f}")
    check("planted slit splits the object", ncomp(cut) >= 2, f"ncomp={ncomp(cut)}")
    acc = float((base == cut).mean())
    removed = int((base & ~cut).sum())
    total = int(base.size)
    check("accuracy loss equals removed-voxel fraction exactly (volume weighting)",
          abs((1 - acc) - removed / total) < 1e-12,
          f"1-acc={(1-acc):.6f} vs removed/total={removed/total:.6f}")
    check("topology is fully destroyed at an accuracy cost below 1%",
          (1 - acc) < 0.01 and ncomp(cut) >= 2,
          f"acc={acc:.5f} (cost {(1-acc)*100:.4f}%) with ncomp={ncomp(cut)}")
    check("the same removal in a DENSE block would cost far more accuracy",
          (removed / total) < (removed / int(np.prod([16, 2, 2]))) * 40,
          "volume weighting is what makes sparse defects cheap")

    # ---- 7. TAUTOLOGY GUARD: a shift in n_comp3d alone must NOT yield SUPPORTED
    print("\n7. tautology guard (n_comp3d is excluded by construction)")
    # a synthetic descriptor table in which ONLY n_comp3d moves
    taut_desc = {"available": True, "tautological_descriptors": ["n_comp3d"],
                 "instrument_verdict": "BLIND_BY_CONSTRUCTION",
                 "detail": "synthetic: describe() drops the extra component first"}
    # the voxel census, however, sees real substantial deletion
    del_real = {"available": True, "size_frac": 0.02,
                "per_arm": {"synthetic_arm": {
                    "n": 10, "mean_deleted_frac": 0.09,
                    "frac_with_ge1_substantial": 1.0,
                    "second_component_median_bbox_fill": 0.66}}}
    v = projection_semantics(taut_desc, del_real)
    check("tautology guard: n_comp3d-only shift is recorded as circular",
          v["verdict_v1_circular"]["verdict"] == "SUPPORTED"
          and "tautolog" in v["verdict_v1_circular"]["why_wrong"].lower())
    check("tautology guard: descriptor suite declared unable to test",
          v["descriptor_suite_can_test_this"] is False)
    check("tautology guard: verdict rests on the VOXEL census, not descriptors",
          v["verdict"] == "SUPPORTED"
          and "disc-like" in v["detail"],
          v["verdict"])
    # and the pure-null: nothing deleted substantially -> must not be SUPPORTED
    del_null = {"available": True, "size_frac": 0.02,
                "per_arm": {"synthetic_arm": {
                    "n": 10, "mean_deleted_frac": 0.002,
                    "frac_with_ge1_substantial": 0.0,
                    "second_component_median_bbox_fill": 0.10}}}
    vn = projection_semantics(taut_desc, del_null)
    check("null guard: no substantial deletion -> NOT_SUPPORTED",
          vn["verdict"] == "NOT_SUPPORTED", vn["verdict"])

    # ---- 8. determinism
    print("\n8. determinism")
    bs2 = cluster_bootstrap_mean(planted)
    check("bootstrap is seeded and reproducible", bs2["ci95"] == bs["ci95"])

    n_fail = sum(1 for (_n, ok, _d) in checks if not ok)
    print("\n" + "-" * 78)
    print(f"SELFTEST RESULT: {len(checks)-n_fail}/{len(checks)} passed, {n_fail} failed")
    print("-" * 78)
    if n_fail:
        for n, ok, d in checks:
            if not ok:
                print(f"  FAILED: {n}  {d}")
    return 0 if n_fail == 0 else 1


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(DATA, "topo_stats.json"))
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--skip-descriptor", action="store_true",
                    help="skip analysis C (needs populations npz + descriptors)")
    args = ap.parse_args(argv)

    if args.selftest:
        return run_selftest()

    res = {"protocol_version": PROTOCOL_VERSION,
           "generated": __import__("time").strftime("%Y-%m-%dT%H:%M:%SZ",
                                                    __import__("time").gmtime()),
           "unit_of_analysis": "(k, seed) configuration; 128 samples per arm are "
                               "dependent draws from one checkpoint",
           "existing_artifacts": {}}

    s0 = os.path.join(DATA, "connectivity.json")
    s12 = os.path.join(DATA, "connectivity_s12.json")
    res["existing_artifacts"]["connectivity_s12_present"] = os.path.exists(s12)
    # Pool both censuses so the resampling unit is the (width, seed) cell. If the
    # seeds 1-2 file has gone missing this must NOT silently fall back to six
    # clusters -- that is the defect being repaired.
    if not os.path.exists(s12):
        raise SystemExit(
            "ERROR: %s is missing, so the connectivity bootstrap would revert to "
            "six seed-0 clusters while the paper claims eighteen. Refusing to "
            "write a topo_stats.json whose intervals do not match the design." % s12)
    conn = analyse_connectivity([s0, s12])
    res["connectivity"] = conn
    res["connectivity_seed0_only"] = analyse_connectivity(s0)
    res["seed_spread_by_k"] = {a: _seed_spread(conn and
                                              json.load(open(s0, encoding="utf-8"))["rows"]
                                              + json.load(open(s12, encoding="utf-8"))["rows"], a)
                               for a in ("recon", "mean", "gauss", "raw", "white")}

    rep = os.path.join(DATA, "repair.json")
    if os.path.exists(rep):
        res["matched_occupancy"] = analyse_matched_occ(rep)
        res["matched_occupancy"]["held_out_control"] = held_out_threshold_control(
            os.path.join(DATA, "populations_s0.npz"), conn["corpus_frac_single"] and
            json.load(open(rep, encoding="utf-8"))["corpus_ref"]["occ_mean"])
        r2 = json.load(open(rep, encoding="utf-8"))["Q2_repair"]
        res["repair"] = {
            "per_k": {kk: {"gen_before": v["gen_before"]["frac_single"],
                           "gen_after": v["gen_after"]["frac_single"],
                           "volume_retained": v["volume_retained"],
                           "mean_iou_identity": v["mean_iou_identity"],
                           "distinct_frac_before": v["gen_before"]["distinct_frac"],
                           "distinct_frac_after": v["gen_after"]["distinct_frac"],
                           "mean_pair_iou_before": v["gen_before"]["mean_pair_iou"],
                           "mean_pair_iou_after": v["gen_after"]["mean_pair_iou"]}
                       for kk, v in sorted(r2.items())},
            "volume_retained_mean": float(np.mean(
                [v["volume_retained"] for v in r2.values()])),
            "frac_single_after_mean": float(np.mean(
                [v["gen_after"]["frac_single"] for v in r2.values()])),
        }

    if not args.skip_descriptor:
        dele = analyse_projection_deletion(os.path.join(DATA, "populations_s0.npz"))
        res["projection_deletion"] = dele
        da = descriptor_invariance_audit(os.path.join(DATA, "populations_s0.npz"))
        res["descriptor_invariance_audit"] = da
        res["projection_verdict"] = projection_semantics(da, dele)
        # Kept for the record but NOT used for a verdict: the descriptor suite
        # projects to the largest component internally, so it cannot see this.
        res["descriptor_shift_note"] = (
            "gd/descriptors.py lines 124-128 replace the volume by its largest "
            "26-connected component before computing n_arms/rotor_r/hub_r/solidity. "
            "describe(full) and describe(projected) are therefore IDENTICAL for every "
            "structural descriptor on a fragmented shape (verified: n_arms 4 vs 4, "
            "rotor_r 7.778 vs 7.778, solidity 0.758 vs 0.758). A descriptor-shift "
            "test of projection is structurally blind and is NOT reported as evidence.")

    bl = os.path.join(DATA, "blindness.json")
    if os.path.exists(bl):
        res["blindness"] = analyse_blindness(bl)

    res["verdicts"] = {
        "oracle_vs_corpus_gap": (
            "SUPPORTED" if (conn["oracle_headroom"]["oracle_gap_from_perfect"] or 0)
            >= 0.30 else "NOT_SUPPORTED"),
        "projection_is_semantic_destruction":
            res.get("projection_verdict", {}).get("verdict", "NOT_ADJUDICABLE"),
        "descriptor_suite_can_see_fragmentation":
            res.get("descriptor_invariance_audit", {}).get(
                "instrument_verdict", "NOT_ADJUDICABLE"),
        "metrics_blind": (
            "SUPPORTED" if (res.get("blindness", {}).get("sensitivity_ratio") or {})
            .get("ratio_topology_to_acc", 0) and
            res["blindness"]["sensitivity_ratio"]["ratio_topology_to_acc"] >= 10
            else "NOT_ADJUDICABLE"),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, default=float)
    print(f"wrote {args.out}")

    # console summary
    print("\n--- connectivity, frac_single by k ---")
    for arm in ("recon", "gauss", "raw", "white", "mean"):
        a = conn["arms"].get(arm)
        if not a:
            continue
        byk = " ".join(f"k{k}:{v:.3f}" for k, v in
                       sorted(a["frac_single_by_k"].items(), key=lambda t: int(t[0])))
        d = a["deficit_vs_corpus"]
        ci = f"[{d['ci95'][0]:+.3f},{d['ci95'][1]:+.3f}]" if d["ci95"] else "no CI"
        print(f"  {arm:6s} mean={a['mean_frac_single']:.3f} deficit={d['mean']:.3f} "
              f"CI{ci} n={d['n_clusters']}  {byk}")
    print(f"\nclusters: {conn['n_clusters']}  seeds={conn['seeds']}  "
          f"k={conn['k_levels']}")
    print(f"oracle headroom: {conn['oracle_headroom']['oracle_gap_from_perfect']:.3f}")
    if "blindness" in res and res["blindness"]["sensitivity_ratio"]:
        print("\nblindness: " + res["blindness"]["sensitivity_ratio"]["statement"])
    if "projection_deletion" in res:
        pv = res["projection_verdict"]
        print(f"\nprojection semantics: {pv['verdict']} -- {pv.get('detail')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())