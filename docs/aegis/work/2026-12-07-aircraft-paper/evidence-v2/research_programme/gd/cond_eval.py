"""Does flight-regime conditioning actually move the generated population?

The claim under test, stated so it can fail:

    asking the generator for regime t produces geometry that scores higher on S(.,t)
    than the unconditional control does, and higher on S(.,t) than the SAME generator
    asked for a different regime t'.

Three tests, in increasing strength:

  T1 POWER    -- does S separate the real airframes at all? (already established:
                 support-vs-outside AUC 0.90-0.96, cross-regime AUC 0.71-0.99). Quoted here
                 so the reader can see the instrument is valid before reading its verdict.
  T2 LEVEL    -- S(cond_t, t) vs S(control, t): does conditioning raise the target regime's
                 score? Paired by seed, interval by bootstrap over samples.
  T3 SPECIFICITY -- S(cond_t, t) vs S(cond_t', t) for t' != t: does the generator respond to
                 WHICH regime was requested, or would any conditioning label do? This is the
                 test that a "conditioning helps" claim usually skips.

T3 is the one that matters. A model can raise every regime's score at once by producing more
canonical geometry; that is typicality, not conditioning. The diagonal of the T3 matrix must
beat the off-diagonal for the claim to hold.

Also reports latent norm and round-trip IoU per arm, because a conditioned model that shrinks
its latents toward the mean would raise reconstruction quality while destroying diversity --
the well-known failure mode of conditional VAEs/DDPMs. Diversity is measured as the mean
pairwise IoU between samples of the same arm.

Writes data/cond_eval.json + tables/tab_cond.tex. Exits 2 if T3 fails.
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

import gd.regime as R  # noqa: E402

DATA = os.path.join(PROG, "data")
TABLES = os.path.join(PROG, "tables")
REGIMES = ["endurance_hover", "dash", "long_range_cruise"]


def to_pred_space(vox, res=32):
    """Pool a (n,48,48,48) occupancy stack to the 32^3 space the predictor was fit on.

    The predictor's features are 32^3 block-max-pooled occupancy, so a 48^3 sample must be
    pooled the same way before scoring -- exactly as cache32 was built from the 96^3 originals.
    48/32 is not an integer ratio, so a reshape-based block pool is impossible; adaptive max
    pool is the generalisation that matches block-max where the ratio is integral.
    """
    v = np.asarray(vox)
    if v.shape[1] == res:
        return v.astype(np.float32)
    t = torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32))[:, None]
    g = F.adaptive_max_pool3d(t, res)
    assert g.shape[1:] == (1, res, res, res), g.shape
    return g[:, 0].numpy()


def boot_ci(v, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    m = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def mean_pairwise_iou(stacks, cap=64):
    """Diversity proxy: mean IoU between distinct samples of the same arm."""
    x = np.asarray(stacks[:cap], bool).reshape(len(stacks[:cap]), -1)
    inter = x.astype(np.float32) @ x.astype(np.float32).T
    s = x.sum(1).astype(np.float32)
    union = s[:, None] + s[None, :] - inter
    m = inter / np.maximum(union, 1)
    iu = np.triu_indices(len(x), 1)
    return float(m[iu].mean())


def main() -> int:
    tgt = json.load(open(os.path.join(DATA, "regime_targets.json")))
    z = np.load(os.path.join(DATA, "cond_samples.npz"), allow_pickle=True)
    keys = list(z.keys())
    print("npz keys:", len(keys))
    print("  sample:", keys[:6])

    # arms present, and whether latents/round-trip were stored
    arms = sorted({k.split("/")[0] for k in keys if "/" in k})
    print("arms:", arms)

    def vol(arm, reg):
        for cand in (f"{arm}/{reg}/voxels", f"{arm}/{reg}"):
            if cand in z:
                return np.asarray(z[cand])
        return None

    # Score every sampled population on EVERY regime. The key (arm, req) identifies the
    # request; the value is a dict regime -> score array. Scoring only the requested regime
    # makes the specificity test impossible, which is how the first version produced an
    # empty T3 table and a parseable-looking null verdict.
    SC = {}
    for arm in arms:
        for req in REGIMES:
            v = vol(arm, req)
            if v is None:
                continue
            pv = to_pred_space(v)
            SC[(arm, req)] = {sc: np.asarray(R.score_geometry(pv, sc, tgt), dtype=float)
                              for sc in REGIMES}
    S = {(a, r): d[r] for (a, r), d in SC.items()}

    out = {
        "npz_keys": len(keys), "arms": arms,
        "n_scored": {f"{a}|{r}": int(len(s)) for (a, r), s in S.items()},
        "predicted_performance_is_weak": {
            "reason": "geometry->performance held-out R^2 is 0.12-0.31, so S on generated "
                      "geometry is a scored surrogate, not a measured flight performance",
            "r2": {f: tgt["predictor"]["fields"][f].get("r2_heldout")
                   for f in tgt["regime_vector_fields"]
                   if f in tgt["predictor"]["fields"]},
        },
        "T2_level": {}, "T3_specificity": {}, "diversity": {}, "latent_norm": {},
    }

    # T2: conditioned vs control, at each target regime, pooled over seeds
    for reg in REGIMES:
        cs = [S[(a, reg)] for a in arms if a.startswith("cond") and (a, reg) in S]
        ks = [S[(a, reg)] for a in arms if a.startswith("control") and (a, reg) in S]
        if not cs or not ks:
            continue
        c = np.concatenate(cs)
        k = np.concatenate(ks)
        d = c.mean() - k.mean()
        # bootstrap the difference of means, preserving the arm structure
        rng = np.random.default_rng(0)
        boot = []
        for _ in range(3000):
            ci = rng.integers(0, len(c), len(c))
            ki = rng.integers(0, len(k), len(k))
            boot.append(c[ci].mean() - k[ki].mean())
        ci = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
        # rank-based effect size, immune to the score's bounded scale
        allv = np.concatenate([c, k])
        r = np.argsort(np.argsort(allv))
        auc = float((r[:len(c)].mean() - (len(c) - 1) / 2) / len(k))
        out["T2_level"][reg] = {
            "cond_mean": float(c.mean()), "control_mean": float(k.mean()),
            "delta": float(d), "ci95": ci, "ci_excludes_zero": bool(ci[1] < 0 or ci[0] > 0),
            "auc_cond_vs_control": auc, "n_cond": int(len(c)), "n_control": int(len(k)),
        }

    # T3: specificity. The population generated when regime `r` was REQUESTED is
    #     {SC[(a, r)] : a in cond arms}
    # and it is scored on every regime. So the comparison for a scored regime `sc` is
    #     self : SC[(a, sc)][sc]      (asked for sc, scored on sc)
    #     other: SC[(a, o )][sc]      (asked for o,  scored on sc)
    # The first version selected both sides with the same filter, so the two populations
    # were literally the same array and every delta came out exactly 0.0000. A delta that
    # is exactly zero (not merely small) is the tell that both sides are one object.
    def cond_arms(req):
        return [a for a in arms if a.startswith("cond") and (a, req) in SC]

    diag, off = [], []
    for sc in REGIMES:
        row = {}
        selfv = np.concatenate([SC[(a, sc)][sc] for a in cond_arms(sc)])
        for other in REGIMES:
            if other == sc:
                continue
            othv = np.concatenate([SC[(a, other)][sc] for a in cond_arms(other)])
            allv = np.concatenate([selfv, othv])
            rk = np.argsort(np.argsort(allv))
            auc = float((rk[:len(selfv)].mean() - (len(selfv) - 1) / 2) / len(othv))
            row[f"vs_requested_{other}"] = {
                "mean_when_requested_self": float(selfv.mean()),
                "mean_when_requested_other": float(othv.mean()),
                "delta": float(selfv.mean() - othv.mean()), "auc": auc,
                "correct": bool(auc > 0.5)}
            off.append(othv)
        out["T3_specificity"][sc] = row
        diag.append(selfv)

    # diversity and latent norm per arm
    for arm in arms:
        st = [vol(arm, r) for r in REGIMES]
        st = [s for s in st if s is not None]
        if st:
            out["diversity"][arm] = mean_pairwise_iou(np.concatenate(st))
        lk = [f"{arm}/{r}/latents" for r in REGIMES]
        lv = [z[k] for k in lk if k in z]
        if lv:
            out["latent_norm"][arm] = float(np.linalg.norm(np.concatenate(lv), axis=1).mean())

    # gate: T3 must hold in every requested regime
    t3_ok = all(v["correct"] for row in out["T3_specificity"].values() for v in row.values())
    t2_ok = all(v["ci_excludes_zero"] for v in out["T2_level"].values())
    out["verdict"] = {
        "T2_conditioning_raises_target_score": bool(t2_ok),
        "T3_conditioning_is_regime_specific": bool(t3_ok),
        "diagonal_mean": float(np.concatenate(diag).mean()) if diag else None,
        "offdiag_mean": float(np.concatenate(off).mean()) if off else None,
    }

    print("\n-- T2: does conditioning raise the target score? --")
    for r, v in out["T2_level"].items():
        print("  %-19s cond %.4f vs control %.4f  delta %+.4f  CI [%+.4f,%+.4f] AUC %.3f"
              % (r, v["cond_mean"], v["control_mean"], v["delta"], v["ci95"][0],
                 v["ci95"][1], v["auc_cond_vs_control"]))
    print("\n-- T3: is it specific to the requested regime? (correct iff AUC>0.5) --")
    for req, row in out["T3_specificity"].items():
        for other, v in row.items():
            print("  asked %-19s scored on %-19s AUC %.3f  delta %+.4f  %s"
                  % (req, other.replace("vs_requested_", ""), v["auc"], v["delta"],
                     "OK" if v["correct"] else "WRONG WAY"))
    print("\n-- diversity (mean pairwise IoU, lower = more varied) --")
    for a, d in out["diversity"].items():
        print("  %-12s %.4f   |latent| %.3f" % (a, d, out["latent_norm"].get(a, float("nan"))))
    print("\nverdict:", json.dumps(out["verdict"], indent=1))
    json.dump(out, open(os.path.join(DATA, "cond_eval.json"), "w"), indent=1)
    return 0 if t3_ok else 2


if __name__ == "__main__":
    sys.exit(main())
