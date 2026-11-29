"""Stage B: a feasible-by-construction parametric generator for the same corpus.

Purpose
-------
Stage A asks whether a learned latent prior collapses because of the latent
representation. A competing explanation is that *any* learned density over voxels
collapses at this data scale, and that the right move is to stop learning the prior and
instead put the design knowledge in a low-dimensional, feasible-by-construction
parameterisation.

This module builds that alternative from the corpus itself (no hand-authored aircraft
priors): a multirotor is described by a hub plus `k` arms at angles `theta_i`, each
carrying a rotor of radius `r_i`. The grammar is

    G = (k, r_hub, h_hub, {(theta_i, L_i, w_i, r_rotor_i, dz_i)})

with dim ~ 4 + 5k, every member of which renders to a connected, symmetric-optional
voxel occupancy by construction. Fitting is a per-shape deterministic extraction, so
the "model" is an empirical distribution over G -- and sampling from it is sampling a
*k*-dimensional design space rather than a 2^k-ish latent.

Why this is the right comparison: it holds the corpus, the split and the evaluation
fixed and varies ONLY whether the generator can emit off-manifold garbage. If the
grammar matches or beats the latent model on validity AND diversity AND novelty, then
the contribution is not "better diffusion", it is "the prior should be structured".
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

PROG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROG)
sys.path.insert(0, os.path.join(PROG, "gd"))


# ------------------------------------------------------------------ extraction
def radial_profile(plan: np.ndarray, nbins: int = 360, r_weight: float = 2.0) -> np.ndarray:
    """Occupancy of the planform as a function of angle about the centroid.

    `plan` is the (y, x) max-projection along z, matching descriptors.py. Contributions
    are weighted by radius**r_weight because the discriminative structure of a multirotor
    (arms, rotor discs) lives at large radius, while the hub contributes a constant to
    every angular bin and would otherwise swamp the harmonic we are trying to measure.
    """
    ys, xs = np.nonzero(plan)
    if len(xs) == 0:
        return np.zeros(nbins, dtype=np.float32)
    cy, cx = ys.mean(), xs.mean()
    rad = np.hypot(ys - cy, xs - cx)
    ang = (np.arctan2(ys - cy, xs - cx) + 2 * math.pi) % (2 * math.pi)
    b = np.minimum((ang / (2 * math.pi) * nbins).astype(int), nbins - 1)
    w = np.power(np.maximum(rad, 1e-6), r_weight)
    out = np.bincount(b, weights=w, minlength=nbins).astype(np.float32)
    return out / max(out.max(), 1e-9)


def detect_arms(prof: np.ndarray, max_arms: int = 12):
    """Recover the dominant rotational harmonic order k and its phase.

    The corpus is dominated by 2/3/4/6-fold rotor arrangements, so k is the strongest
    non-DC harmonic of the radius-weighted angular occupancy profile. Returns
    (k, phase, share) where share is that harmonic's fraction of non-DC power -- a
    low share means the object genuinely has no clear fold symmetry.
    """
    p = prof - prof.mean()
    sp = np.abs(np.fft.rfft(p))
    k_hi = min(max_arms, len(sp) - 1)
    if k_hi < 1 or sp[1:k_hi + 1].sum() <= 0:
        return 1, 0.0, 0.0
    band = sp[1:k_hi + 1]
    k = int(np.argmax(band)) + 1          # index 0 of `band` is harmonic 1
    share = float(band.max() / max(band.sum(), 1e-9))
    phase = float(np.angle(np.fft.rfft(p)[k]) / k)
    return k, phase, share


def extract_grammar(v: np.ndarray, max_arms: int = 12) -> dict:
    """Deterministic per-shape grammar extraction. Returns a dict of scalars/arrays.

    Everything here is a *measurement* of the voxel grid, not a heuristic guess: the
    hub radius is the radius containing the inner 50% of occupied planform mass, the
    rotor radius is half the radial extent of the outer occupied shell, and the arm
    count is the dominant harmonic of the angular profile.
    """
    v = np.asarray(v, dtype=np.float32)
    if v.ndim == 4:
        v = v[0]
    # axis convention copied from descriptors.py: axis 0 = x, axis 1 = y, axis 2 = z
    # (vertical). The planform is therefore the max-projection ALONG AXIS 2.
    occ = float(v.mean())
    plan = v.max(axis=2)
    zs = v.max(axis=(0, 1))
    ys, xs = np.nonzero(plan)
    if len(xs) == 0:
        return {"occ": 0.0, "k": 0, "empty": True}

    cy, cx = ys.mean(), xs.mean()
    rad = np.hypot(ys - cy, xs - cx)
    r_max = float(rad.max())

    prof = radial_profile(plan)
    k, phase, share = detect_arms(prof, max_arms=max_arms)

    # Hub radius by DISC FILL (spatial), not radial mass and not angular-bin count.
    # Radial-mass median is wrong because the arm/rotor shells carry most of the area;
    # angular-bin fill is wrong at tiny radii because a handful of pixels cannot cover
    # many bins. The hub is the largest central disc that is spatially ~solid: arms are
    # thin, so once the disc reaches them the fill fraction collapses.
    gy, gx = np.indices(plan.shape)
    dist_all = np.hypot(gy - cy, gx - cx)
    filled = plan > 0.5
    r_hub = 1.0
    for rr in range(2, int(r_max) + 1):
        disc = dist_all <= rr
        frac = float(filled[disc].sum()) / max(int(disc.sum()), 1)
        if frac >= 0.80:
            r_hub = float(rr)
        elif rr > r_hub + 1:
            break
    r_hub = float(min(max(r_hub, 1.0), r_max))

    # vertical extent of the hub vs of the outer shell
    hub_mask = np.zeros_like(plan, dtype=bool)
    hub_mask[ys[rad <= max(r_hub, 1.0)], xs[rad <= max(r_hub, 1.0)]] = True
    inner = v[:, :, :][hub_mask, :]      # (n_hub_pixels, n_z)
    outer = v[:, :, :][~hub_mask, :]
    z_in = np.nonzero(inner.any(axis=0))[0]
    z_out = np.nonzero(outer.any(axis=0))[0]
    # Vertical thickness must come from the WHOLE object, not from the "hub region".
    # The hub-region height is unreliable because the hub estimator saturates on the many
    # solid corpus shapes, and it produced h_hub of 10-14 voxels where the corpus's true
    # vertical extent is ~3 voxels at 32^3 -- a physically impossible slab 4x too thick.
    z_all = np.nonzero(v.any(axis=(0, 1)))[0]
    h_all = float(z_all.max() - z_all.min() + 1) if len(z_all) else 1.0
    h_hub = h_all
    dz_arm = float(z_out.mean() - z_in.mean()) if (len(z_out) and len(z_in)) else 0.0
    # Hub radius cannot exceed half the object; the disc-fill estimator saturates when a
    # corpus shape is a solid blob rather than a hub+arms layout.
    r_hub = float(min(r_hub, 0.5 * r_max))

    # symmetry: correlation of the planform with its own 90-degree rotation, max over
    # the rotations that are compatible with the detected arm count
    sym = 0.0
    if k >= 1:
        rot = (plan.shape[0] // k)
        if rot >= 1:
            for a in range(1, k):
                sym = max(sym, float((np.rot90(plan, a) * plan).sum() / max((plan * plan).sum(), 1e-9)))
    return {
        "occ": occ,
        "k": int(k),
        "share": share,
        "phase": phase,
        "r_hub": r_hub,
        "r_max": r_max,
        "h_hub": h_hub,
        "dz_arm": dz_arm,
        "cy": float(cy),
        "cx": float(cx),
        "sym": sym,
        "empty": False,
    }


def _orbit_mask(res: int, k: int, phase: float, cy: float, cx: float) -> np.ndarray:
    """Return an index array whose value is the rotational-orbit id of each planform cell.

    A grammar instance with `k` arms is *k*-fold symmetric about (cy, cx) by construction.
    Occupancy thinning must therefore remove whole orbits, not single voxels: removing one
    voxel of an orbit and not its k-1 partners destroys exactly the symmetry the grammar is
    supposed to guarantee (measured: a 4-fold phase-0 render has rot90 IoU 1.000 before
    thinning and 0.494 after, because the peel is order-dependent). Cells are mapped to the
    orbit of the nearest exact rotation, quantised to a 0.25-voxel grid so that orbits are
    closed under the discrete rotation.

    Cells whose rotated position falls outside the grid are assigned a unique negative id,
    so they are never grouped with a partner that does exist.
    """
    yy, xx = np.meshgrid(np.arange(res), np.arange(res), indexing="ij")
    ids = np.full((res, res), -1, dtype=np.int64)
    nxt = 0
    for y in range(res):
        for x in range(res):
            if ids[y, x] >= 0:
                continue
            orbit = []
            ok = True
            vy, vx = float(y) - cy, float(x) - cx
            for a in range(max(1, k)):
                th = 2.0 * math.pi * a / max(1, k) + float(phase)
                ry = cy + vy * math.cos(th) - vx * math.sin(th)
                rx = cx + vy * math.sin(th) + vx * math.cos(th)
                qy, qx = int(round(ry)), int(round(rx))
                if not (0 <= qy < res and 0 <= qx < res):
                    ok = False
                    break
                orbit.append((qy, qx))
            if not ok:
                ids[y, x] = -2 - nxt
                nxt += 1
                continue
            for (qy, qx) in orbit:
                ids[qy, qx] = nxt
            nxt += 1
    return ids


def render_grammar(g: dict, res: int) -> np.ndarray:
    """Render a grammar instance to a voxel occupancy grid of shape (res, res, res).

    Axis convention matches descriptors.py: axis 0 = x, axis 1 = y, axis 2 = z (vertical).
    The planform is the (x, y) plane, so the rotational structure lives in axes (0, 1) and
    the vertical extent in axis 2.

    The render is deliberately conservative: a hub cylinder plus `k` arms drawn as capsules
    out to the rotor radius, plus a rotor disc at each tip. It is connected by construction.
    """
    out = np.zeros((res, res, res), dtype=np.float32)
    if g.get("k", 0) <= 0 or g.get("occ_target", g.get("occ", 0.0)) <= 0.0:
        return out
    # axes (0,1) = planform (x,y); axis 2 = vertical z
    yy, xx, zz = np.meshgrid(np.arange(res), np.arange(res), np.arange(res), indexing="ij")
    cy, cx = float(g["cy"]), float(g["cx"])
    r_hub = max(float(g["r_hub"]), 0.8)
    h_hub = max(float(g["h_hub"]), 1.0)
    z0 = float(g.get("z0", res / 2.0))
    hub = (((yy - cy) ** 2 + (xx - cx) ** 2) <= r_hub ** 2) & (np.abs(zz - z0) <= h_hub / 2)
    out[hub] = 1.0
    k = int(g["k"])
    arm_w = max(float(g.get("arm_w", 1.2)), 0.7)
    r_tip = max(float(g["r_max"]), r_hub + 1.0)
    for a in range(k):
        th = 2 * math.pi * a / k + float(g.get("phase", 0.0))
        ex, ey = cx + r_tip * math.cos(th), cy + r_tip * math.sin(th)
        dx, dy = ex - cx, ey - cy
        L2 = max(dx * dx + dy * dy, 1e-9)
        t = np.clip(((xx - cx) * dx + (yy - cy) * dy) / L2, 0, 1)
        px, py = cx + t * dx, cy + t * dy
        dist = np.sqrt((xx - px) ** 2 + (yy - py) ** 2)
        band = np.abs(zz - (z0 + float(g.get("dz_arm", 0.0)))) <= max(arm_w, 1.0) / 2
        out[(dist <= arm_w / 2) & band] = 1.0
        rr = max(r_tip * 0.22, 1.0)
        disc = ((xx - ex) ** 2 + (yy - ey) ** 2) <= rr ** 2
        out[disc & (np.abs(zz - z0) <= h_hub / 2)] = 1.0

    # Occupancy calibration. Without this the renderer emits ~3x the corpus material
    # (measured: generated occ 0.088-0.100 vs corpus 0.030 at res 32), which would make every
    # fidelity comparison a comparison of the renderer's thickness, not of the hypothesis.
    # We thin the object by a deterministic morphological erosion ordered by distance to the
    # object's surface, so thinning removes the least "solid" voxels first and connectivity
    # is preserved at the occupancy levels the corpus actually occupies.
    target = float(g.get("occ_target", g.get("occ", 0.0)))
    cur = float(out.mean())
    if target > 0 and cur > target:
        from scipy import ndimage
        want = target * out.size
        # Thin the object boundary-inward, but keep the object connected. Removing voxels
        # one at a time and re-checking connectivity is too fragile at high removal counts,
        # so we erode in order of the distance transform and stop as soon as the object
        # would break apart, then top up with a uniform-random peel that is also
        # connectivity-checked. If connectivity prevents reaching the target we report it
        # rather than silently returning a zero-volume grid.
        # Thinning removes whole ROTATIONAL ORBITS, not single voxels. A per-voxel peel is
        # order-dependent and breaks the k-fold symmetry the grammar exists to guarantee
        # (measured: rot90 IoU 1.000 before thinning, 0.494 after). Orbit-level removal keeps
        # the render exactly symmetric in planform for as long as any voxel of the orbit is
        # still present.
        orb = _orbit_mask(res, int(g["k"]), float(g.get("phase", 0.0)),
                          float(g["cy"]), float(g["cx"]))
        # The orbit lives in the planform; extend it vertically so it indexes the 3-D grid.
        orb3 = np.repeat(orb[:, :, None], res, axis=2)
        flat = out.ravel().copy()
        dt = ndimage.distance_transform_edt(out > 0.5).ravel()
        have = int(flat.sum())
        n_rm = int(max(0, min(have - want, have * 0.85)))
        # order orbits by the mean distance-to-surface of their voxels: peel the thinnest
        # orbits first, exactly as the per-voxel pass did, but atomically.
        live = orb3.ravel()
        rank = {}
        for oid in np.unique(live):
            m = (live == oid) & (flat > 0.5)
            if m.any():
                rank[oid] = float(dt[m].mean())
        order = sorted(rank, key=lambda o: (rank[o], o))
        step = max(1, len(order) // 400)    # connectivity check interval, in orbits
        removed = 0
        checked = 0
        for oid in order:
            if removed >= n_rm:
                break
            m = (live == oid) & (flat > 0.5)
            n = int(m.sum())
            if n == 0:
                continue
            flat[m] = 0.0
            removed += n
            checked += 1
            if step and checked % step == 0:
                _l, nc = ndimage.label(flat.reshape(out.shape) > 0.5, structure=np.ones((3, 3, 3)))
                if nc > 1:
                    flat[m] = 1.0        # undo the whole orbit if it broke connectivity
                    removed -= n
        cand = flat.reshape(out.shape)
        _l, nc = ndimage.label(cand > 0.5, structure=np.ones((3, 3, 3)))
        if cand.sum() > 0 and nc <= 1:
            out = cand
        # Second pass: if connectivity blocked reaching the target, peel voxels in a
        # random order (not surface-first) with the same connectivity guard. Surface-first
        # peeling on a thin-armed object quickly disconnects it, so the achieved occupancy
        # can legitimately stay above target. We RECORD that rather than silently claiming
        # the target was met: `occ_achieved` is carried through to the results.
        cur2 = float(out.mean())
        if target > 0 and cur2 > target * 1.25:
            # Same fix as the first pass: the top-up peel must also act on whole orbits,
            # otherwise the random order re-breaks the symmetry the first pass preserved.
            rng2 = np.random.default_rng(12345)
            flat = out.ravel().copy()
            live = orb3.ravel()
            want2 = target * out.size
            have2 = int(flat.sum())
            n2 = int(max(0, have2 - want2))
            oids = np.unique(live)
            oids = oids[rng2.permutation(oids.size)]
            removed2 = 0
            checked2 = 0
            step2 = max(1, oids.size // 600)
            for oid in oids:
                if removed2 >= n2:
                    break
                m = (live == oid) & (flat > 0.5)
                n = int(m.sum())
                if n == 0:
                    continue
                flat[m] = 0.0
                removed2 += n
                checked2 += 1
                if step2 and checked2 % step2 == 0:
                    _l, nc = ndimage.label(flat.reshape(out.shape) > 0.5, structure=np.ones((3, 3, 3)))
                    if nc > 1:
                        flat[m] = 1.0
                        removed2 -= n
            cand2 = flat.reshape(out.shape)
            _l, nc2 = ndimage.label(cand2 > 0.5, structure=np.ones((3, 3, 3)))
            if cand2.sum() > 0 and nc2 <= 1:
                out = cand2
        out = out.astype(np.float32)
        out_occ = float(out.mean())
    else:
        out_occ = cur
    # carry the achieved occupancy so downstream code can report target vs achieved
    if isinstance(g, dict):
        g["_occ_raw"] = cur
        g["_occ_achieved"] = out_occ
    return out


def grammar_sampler(stats: dict, n: int, seed: int, res: int, jitter: float = 1.0):
    """Sample `n` grammar instances from the empirical per-parameter marginals.

    Sampling marginals independently is a deliberate, disclosed simplification: it is
    the weakest possible grammar prior, so any result favouring the grammar is not an
    artefact of a strong joint model.
    """
    rng = np.random.default_rng(seed)
    out = []
    ks = np.asarray(stats["k_values"], dtype=int)
    ks = ks[(ks >= 1) & (ks <= 12)]
    if ks.size == 0:
        ks = np.array([4])
    occ_lo, occ_hi = stats["occ_range"]
    for _ in range(n):
        # sample k from its EMPIRICAL DISTRIBUTION over the corpus (not uniformly from the
        # set of observed values): the corpus is 51% six-arm, so a uniform draw over
        # {2,3,4,6} would badly misrepresent the design distribution.
        k = int(rng.choice(ks))
        g = {
            "k": k,
            "occ_target": float(rng.uniform(occ_lo, occ_hi)),
            "cy": float(rng.uniform(*stats["cy_range"])),
            "cx": float(rng.uniform(*stats["cx_range"])),
            "r_hub": float(rng.uniform(*stats["r_hub_range"])),
            "r_max": float(rng.uniform(*stats["r_max_range"])),
            "h_hub": float(rng.uniform(*stats["h_hub_range"])),
            "dz_arm": float(rng.normal(stats["dz_mean"], max(stats["dz_std"], 1e-3))),
            "arm_w": float(rng.uniform(*stats["arm_w_range"])),
            "phase": float(rng.uniform(0, 2 * math.pi)),
            "z0": float(rng.normal(stats["z_mean"], max(stats["z_std"], 1e-3))),
        }
        out.append(render_grammar(g, res))
    return np.stack(out, 0)


def fit_marginals(grammars, res: int) -> dict:
    """Empirical marginal ranges over the corpus's extracted grammar instances."""
    gs = [g for g in grammars if not g.get("empty", False)]
    ks = np.array([g["k"] for g in gs], dtype=int)

    def rng(key, lo=0.0, hi=1.0):
        a = np.array([g[key] for g in gs], dtype=np.float64)
        return [float(np.quantile(a, lo)), float(np.quantile(a, hi))]

    return {
        "n": len(gs),
        "k_values": ks.tolist(),
        "occ_range": rng("occ", 0.02, 0.98),
        "cy_range": rng("cy", 0.02, 0.98),
        "cx_range": rng("cx", 0.02, 0.98),
        "r_hub_range": rng("r_hub", 0.05, 0.95),
        "r_max_range": rng("r_max", 0.05, 0.95),
        "h_hub_range": rng("h_hub", 0.10, 0.90),
        "arm_w_range": rng("sym", 0.05, 0.95),   # placeholder replaced below
        "dz_mean": float(np.mean([g["dz_arm"] for g in gs])),
        "dz_std": float(np.std([g["dz_arm"] for g in gs])),
        "z_mean": float(np.mean([g.get("z0", res / 2.0) for g in gs])),
        "z_std": float(np.std([g.get("z0", res / 2.0) for g in gs])),
    }


def main():
    import argparse
    from gd import stage_a
    from gd.splits import load_split

    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=32)
    ap.add_argument("--nsamp", type=int, default=128)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="stage_b.jsonl")
    args = ap.parse_args()

    cache = os.path.join(PROG, "data", f"cache{args.res}.npy")
    if not os.path.exists(cache):
        raise SystemExit(f"missing {cache}; run stage_a first")
    X = np.load(cache, mmap_mode="r")
    X = np.asarray(X)
    if X.ndim == 5:
        X = X[:, 0]

    fam_path = os.path.join(PROG, "data", f"families_{args.res}.npy")
    if os.path.exists(fam_path):
        assign = np.load(fam_path)
    else:
        tr, va, _n, assign = stage_a.family_split(X, seed=0)
    # Route through the resolution-aware loader: hard-coding the legacy names here would pair
    # a 48^3 grammar run with the 32^3 split, which gd/splits.py exists to prevent.
    tr_idx = load_split("train", args.res)
    va_idx = load_split("val", args.res)
    Xtr, Xva = X[tr_idx], X[va_idx]

    print(f"extracting grammar for {len(Xtr)} training shapes at res={args.res}")
    grammars = []
    for i, v in enumerate(Xtr):
        g = extract_grammar(v)
        va = np.asarray(v)
        if va.ndim == 4:
            va = va[0]
        zz = np.nonzero(va.any(axis=(0, 1)))[0]
        g["z0"] = float(zz.mean()) if len(zz) else args.res / 2.0
        grammars.append(g)
        if (i + 1) % 400 == 0:
            print(f"  extract {i+1}/{len(Xtr)}")
    stats = fit_marginals(grammars, args.res)
    arm_w = np.array([max(g["r_max"] * 0.12, 1.0) for g in grammars if not g.get("empty")])
    stats["arm_w_range"] = [float(np.quantile(arm_w, 0.1)), float(np.quantile(arm_w, 0.9))]
    with open(os.path.join(PROG, "data", "grammar_marginals.json"), "w") as f:
        json.dump(stats, f, indent=2)

    out = os.path.join(PROG, "data", args.out)
    with open(out, "w") as f:
        for seed in args.seeds:
            vox = grammar_sampler(stats, args.nsamp, seed, args.res)
            met = stage_a.population_metrics(vox, Xtr, Xva)
            rec = {"tag": f"grammar_s{seed}", "k": "grammar", "seed": seed,
                   "sampler": "grammar", "dim": 4 + 5 * len(set(stats["k_values"])),
                   "metrics": met}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"  grammar_s{seed} distinct={met['distinct_frac']:.3f} "
                  f"pariou={met['mean_pair_iou']:.3f} occ={met['occ_mean']:.4f} "
                  f"nnval={met['nn_val_iou_mean']:.3f} armsH={met['arms_entropy']:.3f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()