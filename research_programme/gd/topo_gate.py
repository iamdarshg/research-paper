"""Attacks on the connectivity/novelty gate, and what the gate cannot do.

C9 shows `frac_single` alone is beaten by a repeater. C16 closes that with `topo_yield`, which
counts samples that are distinctly connected. `topo_yield` is itself beaten by memorisation: emit
128 DISTINCT corpus shapes and every sample is distinctly connected while nothing was generated.

This script builds the attackers rather than asserting they exist, and reports what each defence
actually rejects.

CORRECTED after REVIEWER FINDINGS F4, F10 and F12, all of which were right:

  F4a  The novelty test was `frac_gt_095 > 0.5` (strict), which is a one-sample hole: a blend of
       64 memorised held-out shapes with 64 novel ones gives frac exactly 0.500 and passed. The
       test is now `>=`, and the blend is a constructed attacker so the fix is pinned.
  F4b  Two attacks the pair does NOT reject are now included: 128 distinct solid ellipsoids (novel,
       distinct, connected, and not aircraft) and the 50/50 blend. Claiming the pair is sufficient
       was wrong, and the corrected claim is that it is necessary but not sufficient.
  F10  The corpus reference row was hard-coded to 1.0 for all three statistics. The corpus is
       measured: 829 of 831 held-out shapes are distinct, so its yield is 0.9976, and it would
       fail the novelty test applied to generators. Both facts are reported.
  F12  The honest band was computed from the six seed-0 gaussian arms only, and "61x separation"
       was quoted against that. The band is now reported for all 24 arms, where the lowest
       non-constant arm is 0.117 and the margin is 1.17x -- not 61x.

It also measures a third axis the paper did not have: whether the population lies inside the
corpus's own structural envelope (bounding-box fill), which does reject the ellipsoids and shows
why no fixed set of cheap statistics can be jointly ungameable without restricting novelty.

Outputs data/topo_gate.json.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
if PROG not in sys.path:
    sys.path.insert(0, PROG)

from gd.splits import load_split  # noqa: E402

DATA = os.path.join(PROG, "data")
CONN26 = np.ones((3, 3, 3), dtype=bool)
MEMORISE_IOU = 0.95     # the threshold the paper already applies to memorised samples
# The novelty arm is a THRESHOLD ON A FRACTION, and any positive threshold licenses that fraction
# of verbatim copies. It first read `> 0.5`, which let an exact 50/50 blend through at 0.500; that
# was tightened to `>= 0.5`, which pins that one attacker and nothing else -- REVIEWER 3 swept the
# blend ratio and found 62/128 (0.484) and 63/128 (0.492) memorised shapes also pass. The mechanism
# says why that is wrong: a gate against memorisation should reject a population containing *any*
# verbatim copy, since a copy is a copy. Measured over the 18 honest arms, every one scores exactly
# 0.000000 on both the val and train columns -- not 0.23, which an earlier draft of this comment
# guessed -- so a cut at 0.1 costs no honest arm and rejects every blend with more than ~13 copies.
# The cut is placed by mechanism (zero tolerance, plus a margin above sampling noise), not by
# quantile: no honest arm is anywhere near it.
NOVELTY_FRAC_MAX = 0.1
# REVIEWER 3 (N2) defeated a `>= 0.95` version of this arm with a CAMOUFLAGED memoriser, and the
# defeat is reported rather than patched away, because it is structural. Perturbing a held-out shape
# by the minimum number of voxels needed to push its self-IoU below the threshold leaves a
# population that is ~94% corpus-derived while scoring frac(nn>=0.95)=0 on both columns. Measured in
# this script twice: (a) boundary THICKENING only, which preserves connectivity and distinctness so
# the population passes the yield arm too (yield 1.000, single 1.000) -- the sharper attack; and
# (b) random add/remove plus an ellipsoid filler, which only trips the yield arm and therefore hides
# the defect. Lowering the radius does not close this; it prices it, and the `camouflage` block in
# the output measures the price: at r=0.85 the inflation a plagiarist must pay is 17.7%. No
# threshold on a nearest-neighbour summary statistic can certify non-derivation, for the same reason
# Proposition 1 gives about confusion-matrix counts -- the statistic is a continuous function of a
# deformation the adversary controls. The arm is NECESSARY (it rejects exact and near-verbatim
# copying, which no honest arm approaches: honest mean NN IoU is 0.29-0.46) and NOT SUFFICIENT.
CAMOUFLAGE_TARGETS = (0.95, 0.92, 0.90, 0.85)
# The yield cut targets the REPEATER MECHANISM rather than a quantile of the honest arms. A
# generator that emits one distinct body n times scores exactly 1/n; real arms on this corpus
# score 0.12-0.59. Any cut inside that band would reject real arms (a cut at 0.5 rejects 2 of 6),
# so the cut sits at 0.1 -- an order of magnitude above the repeater -- and the honest band is
# reported rather than thresholded.
YIELD_REPEATER = 0.1


def flat(X):
    X = np.asarray(X)
    if X.ndim == 5:
        X = X[:, 0]
    return (X > 0).reshape(len(X), -1).astype(np.float32)


def iou_matrix(A, B):
    inter = A @ B.T
    a = A.sum(1)[:, None]
    b = B.sum(1)[None, :]
    union = a + b - inter
    return inter / np.maximum(union, 1.0)


def nn_stats(A, B):
    if len(B) == 0:
        return dict(nn_iou_mean=float("nan"), nn_iou_p50=float("nan"),
                    frac_gt_095=float("nan"))
    M = iou_matrix(A, B)
    best = M.max(1)
    return dict(nn_iou_mean=float(best.mean()), nn_iou_p50=float(np.median(best)),
                frac_gt_095=float((best > MEMORISE_IOU).mean()),
                frac_gt_095_ge=float((best >= MEMORISE_IOU).mean()))


def yield_and_single(X, res=32):
    Xf = flat(X)
    n = len(Xf)
    seen_d, seen_s = set(), set()
    n_single = 0
    for i in range(n):
        v = (Xf[i] > 0)
        key = np.packbits(v).tobytes()
        seen_d.add(key)
        _, nc = ndimage.label(v.reshape(res, res, res), structure=CONN26)
        if nc == 1:
            n_single += 1
            seen_s.add(key)
    return dict(n=n, frac_single=n_single / n,
                distinct_frac=len(seen_d) / n, topo_yield=len(seen_s) / n)


def bbox_fill(X):
    """Occupied voxels / bounding-box volume. An aircraft is sparse; a solid blob is not."""
    X = np.asarray(X)
    if X.ndim == 5:
        X = X[:, 0]
    out = np.empty(len(X), dtype=np.float64)
    for i, v in enumerate(X):
        idx = np.argwhere(v > 0)
        if len(idx) == 0:
            out[i] = 0.0
            continue
        extent = (idx.max(0) - idx.min(0) + 1).prod()
        out[i] = len(idx) / max(extent, 1)
    return out


def ellipsoids(n=128, res=32, seed=0):
    """Distinct, solid, single-component blobs: novel, connected, and not aircraft.

    REVIEWER 3 (N8): the volume-matching retry below is weak -- `r` is drawn from a fixed box, the
    minimum achievable volume is ~1462 voxels against a ~982-voxel target, and after 40 failures it
    silently returns an oversized blob. Measured mean realised volume was 4.25x the corpus occupancy.
    That makes the shipped attacker STRONGER than the attack it is meant to pin (an oversized solid
    blob is trivially caught by any density statistic), which is the mirror image of the
    volume-matched-control trap. `volume_matched_ellipsoids()` below fixes it and the gate is run
    against both, so the ellipsoid attack is pinned at the corpus occupancy rather than above it.
    """
    rng = np.random.default_rng(seed)
    grid = np.stack(np.meshgrid(*[np.arange(res)] * 3, indexing="ij"), -1)
    occ = np.load(os.path.join(DATA, "cache32.npy"), mmap_mode="r")
    occ = np.asarray(occ[:, 0] if occ.ndim == 5 else occ)
    target = float((occ > 0).mean()) * res ** 3
    out = np.zeros((n, res, res, res), dtype=np.uint8)
    for i in range(n):
        c = rng.uniform(0.38, 0.62, 3) * res
        lo = 1
        while True:
            r = rng.uniform(0.22, 0.40, 3) * res
            vol = 4.0 / 3.0 * np.pi * r.prod()
            if abs(vol - target) / target < 0.35 or lo > 40:
                break
            lo += 1
        d = (((grid - c) / r) ** 2).sum(-1) <= 1.0
        if d.sum() == 0:
            d = np.zeros((res, res, res), dtype=bool)
            d[res // 2, res // 2, res // 2] = True
        out[i] = d.astype(np.uint8)
    return out


def volume_matched_ellipsoids(n=128, res=32, seed=0, target=None, tol=0.02):
    """REVIEWER 3 (N8): solid ellipsoids at the CORPUS occupancy, not above it.

    `ellipsoids()` fails its own volume-matching retry and returns blobs 4.25x denser than the
    corpus, which makes the attack easy. Here each axis radius is solved directly for the target
    volume instead of being drawn and rejected: the ellipsoid volume is (4/3)*pi*a*b*c, so given a
    random shape ratio and a random centre, scale all three radii by the cube-root of the ratio
    between the target and the unscaled volume. Returns the population and the realised volumes so
    the caller can assert the match rather than trust it.
    """
    rng = np.random.default_rng(seed)
    grid = np.stack(np.meshgrid(*[np.arange(res)] * 3, indexing="ij"), -1)
    if target is None:
        occ = np.asarray(np.load(os.path.join(DATA, "cache32.npy"), mmap_mode="r"))
        occ = occ[:, 0] if occ.ndim == 5 else occ
        target = float((occ > 0).mean()) * res ** 3
    out = np.zeros((n, res, res, res), dtype=np.uint8)
    vols = np.empty(n, dtype=np.float64)
    for i in range(n):
        c = rng.uniform(0.40, 0.60, 3) * res
        ratio = rng.uniform(0.6, 1.6, 3)
        raw = (4.0 / 3.0 * np.pi * ratio.prod()) ** (1.0 / 3.0)
        scale = (target * 3.0 / (4.0 * np.pi * ratio.prod())) ** (1.0 / 3.0)
        r = ratio * scale
        d = (((grid - c) / r) ** 2).sum(-1) <= 1.0
        if d.sum() == 0:
            d = np.zeros((res, res, res), dtype=bool)
            d[res // 2, res // 2, res // 2] = True
        out[i] = d.astype(np.uint8)
        vols[i] = float(d.sum())
    out = out.astype(np.uint8)
    assert abs(vols.mean() - target) / target <= tol, (
        f"volume match failed: mean {vols.mean():.1f} vs target {target:.1f}")
    return out, dict(target=float(target), vol_mean=float(vols.mean()),
                     vol_min=float(vols.min()), vol_max=float(vols.max()),
                     ratio=float(vols.mean() / target))


def thicken(v, want, rng):
    """Add voxels only on the boundary (26-neighbourhood) until the volume reaches `want`.

    Thickening preserves 26-connectivity by construction, so a population of thickened copies stays
    single-component and distinct while its self-IoU falls. That is what makes it the sharp form of
    the camouflaged-memoriser attack: it needs no filler, so it does not trip the yield arm.
    """
    g = (v.reshape(32, 32, 32) > 0).copy()
    while int(g.sum()) < want:
        dil = ndimage.binary_dilation(g, CONN26) & ~g
        idx = np.argwhere(dil)
        if len(idx) == 0:
            break
        take = min(len(idx), want - int(g.sum()))
        pick = rng.choice(len(idx), take, replace=False)
        g[tuple(idx[pick].T)] = True
    return g.reshape(-1)


def camouflage_family(Xva, targets=CAMOUFLAGE_TARGETS, n=64, seed=11):
    """REVIEWER 3 (N2), measured rather than conceded.

    For each target self-IoU, build `n` held-out shapes thickened until their IoU to their own
    original falls to that target, then report what the gate scores them. Returns one record per
    target: the realised self-IoU, the volume inflation paid, and the gate's two statistics.
    """
    rng = np.random.default_rng(seed)
    recs = []
    pops = {}
    for tgt in targets:
        out = np.zeros((n, 32 ** 3), dtype=np.float32)
        si, infl = [], []
        for i in range(n):
            v = Xva[i]
            V = int((v > 0).sum())
            want = int(np.ceil(V / tgt))
            o = thicken(v.copy(), want, rng)
            out[i] = o
            a, b = (o > 0), (v > 0)
            si.append(float((a & b).sum()) / float((a | b).sum()))
            infl.append(100.0 * (int(o.sum()) - V) / V)
        Xo = out.reshape(n, 32, 32, 32)
        pops[tgt] = Xo
        recs.append(dict(target=tgt, self_iou=float(np.mean(si)),
                         inflation_pct=float(np.mean(infl)),
                         vol_mean=float(np.mean([(r > 0).sum() for r in out])),
                         stat=yield_and_single(Xo)))
    return recs, pops


def main():
    rng = np.random.default_rng(0)
    X = np.asarray(np.load(os.path.join(DATA, "cache32.npy"), mmap_mode="r"))
    if X.ndim == 5:
        X = X[:, 0]
    tr = load_split("train", 32)
    va = load_split("val", 32)
    Xtr, Xva = flat(X[tr]), flat(X[va])
    print(f"corpus {X.shape} train {len(tr)} val {len(va)}", flush=True)

    emitters = {}
    memo_va = Xva[rng.choice(len(Xva), 128, replace=False)]
    emitters["memorise_val128"] = memo_va
    emitters["memorise_train128"] = Xtr[rng.choice(len(Xtr), 128, replace=False)]
    emitters["repeat_one128"] = np.repeat(Xva[:1], 128, axis=0)

    # novel, unique, fragmented: what the generators in this paper actually do
    occ = float(Xva.mean())
    nvox = max(1, int(round(occ * 32 ** 3)))
    scatter = np.zeros((128, 32 ** 3), dtype=np.float32)
    for i in range(128):
        v = np.zeros(32 ** 3, dtype=np.float32)
        v[rng.choice(32 ** 3, nvox, replace=False)] = 1.0
        scatter[i] = v
    emitters["scatter_novel_fragmented"] = scatter.reshape(128, 32, 32, 32)

    # F4b attack 1: novel, distinct, connected, and not an aircraft
    ell = ellipsoids(128, 32, seed=0)
    emitters["ellipsoid_solid128"] = ell

    # REVIEWER 3 (N8): the same attack at the CORPUS occupancy. The shipped `ellipsoid_solid128`
    # above lands 4.25x denser than the corpus (its own retry gives up), which makes it trivially
    # catchable by any density statistic and therefore a weaker attacker than it looks. This one is
    # solved for volume rather than rejected into it, so the ellipsoid attack is pinned at the
    # occupancy a real honest population would have.
    ellv, ellv_meta = volume_matched_ellipsoids(128, 32, seed=1)
    emitters["ellipsoid_volmatched128"] = ellv

    # F4b attack 2: the quota blend that defeated the strict `>` test at exactly 0.500
    blend = np.concatenate([memo_va[:64].reshape(64, 32, 32, 32),
                            ell[:64].reshape(64, 32, 32, 32)], axis=0)
    emitters["blend_memo64_ell64"] = blend

    # F4c, from reviewer 3's independent sweep: a threshold on a FRACTION licenses that fraction of
    # copies, so the `>= 0.5` cut still let 62/128 and 63/128 memorised shapes through at 0.484 and
    # 0.492. Both are built here rather than quoted from the reviewer's scratch directory, so the
    # tightened cut is pinned by a committed artefact and a future edit that loosens it fails.
    for n_memo in (62, 63):
        emitters[f"blend_memo{n_memo}_ell{128 - n_memo}"] = np.concatenate(
            [memo_va[:n_memo].reshape(n_memo, 32, 32, 32),
             ell[:128 - n_memo].reshape(128 - n_memo, 32, 32, 32)], axis=0)

    # REVIEWER 3 (N2): the camouflaged memoriser. These are NOT registered as ordinary attackers,
    # because they are the demonstration that the arm has a limit, not a case the arm was supposed
    # to close. They are scored and reported in their own block below.
    camo, camo_pops = camouflage_family(Xva, CAMOUFLAGE_TARGETS, n=64, seed=11)
    for tgt, Xc in camo_pops.items():
        tag = str(tgt).replace(".", "")
        emitters[f"camo_thick{tag}"] = Xc

    pop = np.load(os.path.join(DATA, "populations_s0.npz"))
    for key in sorted(pop.files):
        if key.startswith("res32_"):
            emitters[f"arm_{key}"] = pop[key]

    rows = []
    for name, S in emitters.items():
        Sf = flat(S)
        stat = yield_and_single(S)
        ntr = nn_stats(Sf, Xtr)
        nva = nn_stats(Sf, Xva)
        bf = bbox_fill(S)
        caught_by_yield = stat["topo_yield"] < YIELD_REPEATER
        caught_by_novelty = max(nva["frac_gt_095_ge"], ntr["frac_gt_095_ge"]) >= NOVELTY_FRAC_MAX
        rows.append(dict(emitter=name, **stat,
                         bbox_fill_mean=float(bf.mean()),
                         bbox_fill_p05=float(np.percentile(bf, 5)),
                         nn_train_iou_mean=ntr["nn_iou_mean"],
                         nn_train_frac_gt_095_ge=ntr["frac_gt_095_ge"],
                         nn_val_iou_mean=nva["nn_iou_mean"],
                         nn_val_frac_gt_095_ge=nva["frac_gt_095_ge"],
                         rejected_by_topo_yield=bool(caught_by_yield),
                         rejected_by_novelty=bool(caught_by_novelty),
                         rejected_by_pair=bool(caught_by_yield or caught_by_novelty)))
        print(f"  {name:<30} yield {stat['topo_yield']:.3f} single {stat['frac_single']:.3f} "
              f"nnV {nva['nn_iou_mean']:.3f} gt.95ge {nva['frac_gt_095_ge']:.2f} "
              f"fill {bf.mean():.3f}", flush=True)

    # F10: subtract the hard-coded corpus row and measure it instead.
    corpus = yield_and_single(Xva, 32)
    cfill = bbox_fill(Xva)
    corpus_stat = dict(**corpus,
                       bbox_fill_mean=float(cfill.mean()),
                       bbox_fill_p01=float(np.percentile(cfill, 1)),
                       bbox_fill_p05=float(np.percentile(cfill, 5)),
                       bbox_fill_p95=float(np.percentile(cfill, 95)),
                       bbox_fill_p99=float(np.percentile(cfill, 99)),
                       note="measured, not asserted: the corpus contains duplicate arrays, so its "
                            "yield is below 1.0 and it would fail the novelty test applied to "
                            "generators")
    env_lo, env_hi = np.percentile(cfill, [1, 99])

    for r in rows:
        inside = env_lo <= r["bbox_fill_mean"] <= env_hi
        r["inside_corpus_fill_envelope"] = bool(inside)
        r["rejected_by_structure_floor"] = bool(not inside)

    # REVIEWER 3 (N2): the camouflaged memorisers are scored but kept OUT of the attacker counts,
    # because they are not a case the arm was supposed to close -- they are the demonstration that it
    # cannot close it. Counting them as defeated attackers would flatter the gate; counting them as
    # survivors would hide that they are ~94%-derived. They get their own reported block.
    camo_rows = [r for r in rows if r["emitter"].startswith("camo_")]
    attacks = [r for r in rows
               if not r["emitter"].startswith("arm_") and not r["emitter"].startswith("camo_")]
    # A constant emitter is not an honest generator: it is one of the things the gate exists to
    # reject. The honest band is therefore the learned samplers only.
    constant = [r for r in rows if r["emitter"].startswith("arm_") and r["emitter"].endswith("_mean")]
    honesty = [r for r in rows
               if r["emitter"].startswith("arm_") and not r["emitter"].endswith("_mean")]

    # The bbox-fill floor is reported and NOT recommended: it rejects every attacker that is not a
    # memoriser, and it rejects every honest arm as well, because a learned sample is denser than a
    # real aircraft. That is a finding about the statistic, not a defence.
    usable = (sum(r["rejected_by_structure_floor"] for r in attacks) > 0
              and sum(r["rejected_by_structure_floor"] for r in honesty) == 0)

    out = dict(
        definition=dict(
            topo_yield="#distinct single-26-connected / n",
            memorise_iou=MEMORISE_IOU,
            yield_cut=YIELD_REPEATER,
            novelty_cut=f"frac(nn IoU >= {MEMORISE_IOU}) >= {NOVELTY_FRAC_MAX}",
            structure_floor=f"mean bbox fill within the corpus 1st-99th percentile "
                            f"({env_lo:.4f}-{env_hi:.4f})",
            gate_note="the yield cut targets the repeater mechanism (1/n) and is an order of "
                      "magnitude below every honest arm; no cut inside the honest band is "
                      "defensible and we do not make one",
        ),
        emitters=rows, corpus=corpus_stat,
        summary=dict(
            n_attackers=len(attacks),
            attackers_rejected_by_topo_yield=sum(r["rejected_by_topo_yield"] for r in attacks),
            attackers_rejected_by_novelty=sum(r["rejected_by_novelty"] for r in attacks),
            attackers_rejected_by_pair=sum(r["rejected_by_pair"] for r in attacks),
            attackers_rejected_by_structure=sum(r["rejected_by_structure_floor"] for r in attacks),
            structure_floor_is_usable=bool(usable),
            structure_floor_rejects_honest=sum(r["rejected_by_structure_floor"] for r in honesty),
            structure_floor_note=(
                "reported, not recommended: the floor rejects every non-memorising attacker AND "
                "every honest learned arm, because a learned sample is denser than a real aircraft. "
                "A statistic that rejects the population it is meant to accept is not a defence."
                if not usable else "usable: separates attackers from honest arms"),
            attackers_rejected_by_all_three=sum(
                r["rejected_by_topo_yield"] or r["rejected_by_novelty"]
                or r["rejected_by_structure_floor"] for r in attacks),
            attackers_surviving_all_three=[
                r["emitter"] for r in attacks
                if not (r["rejected_by_topo_yield"] or r["rejected_by_novelty"]
                        or r["rejected_by_structure_floor"])],
            n_honest=len(honesty),
            honest_rejected_by_pair=sum(r["rejected_by_pair"] for r in honesty),
            honest_rejected_by_structure=sum(r["rejected_by_structure_floor"] for r in honesty),
            honest_yield_min=min(r["topo_yield"] for r in honesty),
            honest_yield_max=max(r["topo_yield"] for r in honesty),
            n_constant=len(constant),
            constant_yield_max=max((r["topo_yield"] for r in constant), default=None),
            honest_novelty_iou_max=max(r["nn_val_iou_mean"] for r in honesty),
            repeater_yield=next(r["topo_yield"] for r in attacks
                                if r["emitter"].startswith("repeat")),
            calibration_population=f"{len(honesty)} real arms (all four samplers, six widths, "
                                   f"seed 0), not the six gaussian arms only",
            # F4c: the sweep that motivated moving the novelty cut from 0.5 to 0.1. Recorded so the
            # paper's sentence "the tightened cut rejects the 62- and 63-blend attackers" is a
            # measurement from a committed artefact rather than a quotation from a scratch dir.
            blend_sweep=dict(
                blends=[dict(emitter=r["emitter"],
                             frac_ge_095=r["nn_val_frac_gt_095_ge"],
                             rejected_by_novelty=r["rejected_by_novelty"])
                        for r in attacks if r["emitter"].startswith("blend_")],
                n_blends_rejected_by_novelty=sum(
                    r["rejected_by_novelty"] for r in attacks
                    if r["emitter"].startswith("blend_")),
                n_blends=sum(1 for r in attacks if r["emitter"].startswith("blend_")),
                note="a threshold on a fraction licenses that fraction of verbatim copies; the "
                     "`>= 0.5` cut rejected only the exact 50/50 blend, and 62/128 and 63/128 "
                     "passed at 0.484 and 0.492 until the cut moved to 0.1",
            ),
            # REVIEWER 3 (N2). Reported, not counted: the arm has a limit and this is its size.
            camouflage=dict(
                method="boundary thickening only (26-connectivity preserved), so no filler is "
                       "needed and the yield arm does not fire",
                targets=[dict(target=r["target"], self_iou=r["self_iou"],
                              inflation_pct=r["inflation_pct"], vol_mean=r["vol_mean"],
                              topo_yield=r["stat"]["topo_yield"],
                              frac_single=r["stat"]["frac_single"],
                              emitter=f"camo_thick{str(r['target']).replace('.', '')}")
                         for r in camo],
                note="each population is at least `target` corpus-derived, passes the yield arm, "
                     "and scores frac(nn>=0.95)=0 on both columns; the arm is necessary and not "
                     "sufficient, and this is the measurement of what it misses",
            ),
            evasion_budget=dict(
                note="volume inflation a plagiarist must pay to sit just outside a zero-tolerance "
                     "radius r; measured as the mean over 64 held-out shapes thickened until their "
                     "self-IoU reached r. These rows are NOT an empirical curve. A thickened copy "
                     "CONTAINS the shape it derives from, so its self-IoU against that shape is "
                     "exactly V/V_thick while the inflation is (V_thick - V)/V --- the second is "
                     "1/r - 1 in the first, IDENTICALLY, for every shape and every radius. "
                     "closed_form_pct is recorded to exhibit that, and curve_is_an_identity says "
                     "so in a flag rather than in a comment. We deliberately print NO residual: a "
                     "number that agrees with its own algebra looks like a measurement, which is "
                     "the exact error this paper retracts three times elsewhere (F1, F3, N3). "
                     "What is empirical here is only the achieved self_iou column.",
                curve=[dict(r=round(float(r["target"]), 4),
                            inflation_pct=round(float(r["inflation_pct"]), 3),
                            closed_form_pct=round((1.0 / float(r["self_iou"]) - 1.0) * 100.0, 3))
                       for r in camo],
                curve_is_an_identity=True,
                honest_mean_nn_iou_min=min(r["nn_val_iou_mean"] for r in honesty),
                honest_mean_nn_iou_max=max(r["nn_val_iou_mean"] for r in honesty),
            ),
            ellipsoid_volume_match=ellv_meta,
        ),
    )
    with open(os.path.join(DATA, "topo_gate.json"), "w") as f:
        json.dump(out, f, indent=1)

    s = out["summary"]
    print(f"\nattackers {s['n_attackers']}: rejected by yield "
          f"{s['attackers_rejected_by_topo_yield']}, by novelty "
          f"{s['attackers_rejected_by_novelty']}, by the pair "
          f"{s['attackers_rejected_by_pair']}, by structure "
          f"{s['attackers_rejected_by_structure']}")
    print(f"surviving all three: {s['attackers_surviving_all_three']}")
    print(f"honest arms {s['n_honest']}: yield {s['honest_yield_min']:.3f}-"
          f"{s['honest_yield_max']:.3f}, rejected by the pair {s['honest_rejected_by_pair']}, "
          f"by structure {s['honest_rejected_by_structure']}")
    print(f"repeater yield {s['repeater_yield']:.3f} vs honest floor "
          f"{s['honest_yield_min']:.3f} (margin "
          f"{s['honest_yield_min'] / s['repeater_yield']:.2f}x)")
    print(f"structure floor usable: {s['structure_floor_is_usable']} "
          f"(rejects {s['structure_floor_rejects_honest']} honest arms)")
    print("wrote data/topo_gate.json")


if __name__ == "__main__":
    main()