"""Ablate the largest-component reduction inside `gd/descriptors.py::describe`.

The paper's descriptor-blindness result says `describe(x) == describe(Pi(x))` holds by
construction, because `describe` reduces the input to its largest 26-connected component
before it computes any design descriptor (descriptors.py, the `if n3 > 1:` block). That is
an argument about a code path, so it can be settled without training and without a seed:

  (a) reproduce the invariance on the recorded arms, and
  (b) re-run the same comparison with the reduction disabled, where the design descriptors
      MUST move -- otherwise the invariance is not caused by the reduction and the paper's
      explanation is wrong, and
  (c) repeat (a) and (b) at two resolutions on synthetic fragmentation, so the claim does not
      rest on one grid.

No model, no checkpoints, no RNG: this is a pure function of the arrays and the source.

Writes data/descriptor_ablation.json.
"""
import inspect
import json
import os
import sys

import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
if PROG not in sys.path:
    sys.path.insert(0, PROG)

from gd.descriptors import DESC_NAMES, describe  # noqa: E402

DATA = os.path.join(PROG, "data")

# Descriptors computed AFTER the reduction to the largest component. These are the ones the
# paper calls invariant-by-construction.
POST_REDUCTION = ["n_comp_top", "n_arms", "sym_score", "rotor_r", "hub_r", "hub_fill",
                  "ring_fill", "arm_width", "solidity", "z_center", "z_spread"]
# Computed on the whole volume, before the reduction.
PRE_REDUCTION = ["occ", "n_vox", "ext_x", "ext_y", "ext_z", "aspect_xy", "flatness",
                 "n_comp3d", "min_feature"]


_NORED_SRC = None
_ABLATION_PROBE = None


def _build_noreduce():
    """Compile `describe` from its own source with the largest-component block removed.

    A source-level ablation, not an imitation: every line except the reduction is byte-identical
    to the shipped function, so a difference in the output isolates the reduction and nothing
    else. (An earlier version of this file bridged the components with single-voxel runs
    instead; that conflates the reduction's effect with the geometry the bridging adds, and it
    also forces `n_comp_top` to 1 by construction, so it could not test that descriptor.)
    """
    import textwrap
    from gd import descriptors as D
    src = textwrap.dedent(inspect.getsource(D.describe))
    block = ("    # the largest 3D body defines the shape; ignore detached debris below\n"
             "    if n3 > 1:\n"
             "        sizes = np.bincount(lab3.ravel())[1:]\n"
             "        big = int(np.argmax(sizes)) + 1\n"
             "        v = (lab3 == big).astype(np.uint8)\n")
    if block not in src:
        raise RuntimeError("the reduction block in descriptors.describe changed shape; "
                           "the ablation must be updated to match or it silently tests nothing")
    src = src.replace(block, "    # [ABLATION] largest-component reduction removed\n")
    ns = dict(D.__dict__)
    exec(compile(src, "<describe-no-reduction>", "exec"), ns)
    fn = ns["describe"]
    _assert_ablation_is_behavioural(D.describe, fn)
    return fn


def _fragmented_probe() -> np.ndarray:
    """Two well-separated blobs with different sizes, so `largest_component` removes real mass.

    Deliberately asymmetric: if the two blobs were equal the largest-component choice would be
    a tie, which is a different (and weaker) situation than the one the suite faces.
    """
    v = np.zeros((32, 32, 32), dtype=np.uint8)
    v[4:10, 4:10, 4:10] = 1          # 216 voxels: the largest body
    v[20:23, 20:23, 20:23] = 1       # 27 voxels: detached debris
    return v


def _assert_ablation_is_behavioural(shipped, ablated):
    """Post-condition: the ablation must change BEHAVIOUR, not just text.

    Reviewer finding F16 (REVIEWER_FINDINGS_2.md) observed that the previous guard only checked
    that the reduction block's source text was present. Three edits pass that guard and destroy
    the experiment: appending a no-op line, inverting an unrelated descriptor, and silently
    re-widening `v` after the block (which restores the reduction's effect outside the deleted
    lines). The experiment's whole claim is a claim about behaviour -- the shipped function is
    blind to fragmentation and the ablated one is not -- so we test exactly that on a fixed
    synthetic volume:

      (a) the SHIPPED describe must be invariant under largest-component projection, and
      (b) the ABLATED describe must NOT be, on at least one post-reduction design descriptor.

    If (b) fails, the ablation removed text without removing the behaviour and the reported
    "the reduction is the cause" conclusion would be unsupported, so this raises rather than
    warning.
    """
    x = _fragmented_probe()
    xp = largest_component(x)

    a_ship, b_ship = shipped(x), shipped(xp)
    shipped_moved = [k for k in POST_REDUCTION
                     if abs(float(a_ship.get(k, 0.0)) - float(b_ship.get(k, 0.0))) > 1e-9]

    a_abl, b_abl = ablated(x), ablated(xp)
    ablated_moved = [k for k in POST_REDUCTION
                     if abs(float(a_abl.get(k, 0.0)) - float(b_abl.get(k, 0.0))) > 1e-9]

    if shipped_moved:
        raise RuntimeError(
            "the SHIPPED describe moved under largest-component projection on the probe volume "
            f"({shipped_moved}); the blindness claim this ablation is built on does not hold")
    if not ablated_moved:
        raise RuntimeError(
            "the ABLATED describe did not move under largest-component projection on the probe "
            "volume, so the ablation removed source text without removing behaviour -- the "
            "text guard is defeated (see REVIEWER_FINDINGS_2.md F16). A no-op line, an inverted "
            "unrelated descriptor, or a silent re-widening of `v` all land here.")
    global _ABLATION_PROBE
    _ABLATION_PROBE = {"probe_voxels": int(x.sum()), "projected_voxels": int(xp.sum()),
                       "shipped_moved": shipped_moved, "ablated_moved": ablated_moved}


def describe_noreduce(v: np.ndarray) -> dict:
    global _NORED_SRC
    if _NORED_SRC is None:
        _NORED_SRC = _build_noreduce()
    return _NORED_SRC(v)


def largest_component(v: np.ndarray) -> np.ndarray:
    v = (v > 0.5).astype(np.uint8)
    lab, n = ndimage.label(v, structure=np.ones((3, 3, 3)))
    if n <= 1:
        return v
    sizes = np.bincount(lab.ravel())[1:]
    return (lab == (int(np.argmax(sizes)) + 1)).astype(np.uint8)


def compare(x: np.ndarray, xp: np.ndarray, fn) -> dict:
    a, b = fn(x), fn(xp)
    out = {}
    for k in DESC_NAMES:
        va, vb = float(a[k]), float(b[k])
        out[k] = dict(before=va, after=vb, delta=vb - va, same=abs(vb - va) < 1e-12)
    return out


def summarise(rows, names):
    n = len(rows)
    res = {}
    for k in names:
        d = [abs(r[k]["delta"]) for r in rows]
        same = sum(1 for r in rows if r[k]["same"])
        res[k] = dict(mean_abs_delta=float(np.mean(d)), max_abs_delta=float(np.max(d)),
                      frac_identical=same / n if n else 0.0,
                      n_samples=n)
    return res


def frag_sever(v: np.ndarray, width: int) -> np.ndarray:
    from gd.blindness import sever
    return sever(v, width)


def frag_debris(v: np.ndarray, rng: np.random.Generator, n_blobs: int = 2) -> np.ndarray:
    v = (v > 0.5).astype(np.uint8).copy()
    pts = np.argwhere(v)
    if len(pts) == 0:
        return v
    res = v.shape[0]
    for _ in range(n_blobs):
        p = pts[rng.integers(len(pts))]
        r = int(rng.integers(1, 4))
        sl = []
        for ax in range(3):
            lo = max(0, p[ax] - r)
            hi = min(res, p[ax] + r + 1)
            sl.append(slice(lo, hi))
        v[tuple(sl)] ^= 1  # toggle: detaches a chunk as well as adding one
    return v


def main():
    out = {}

    # ---- (a)+(b) on the recorded arms at 32^3 -------------------------------------------
    pop = np.load(os.path.join(DATA, "populations_s0.npz"))
    keys = [k for k in pop.files if k.startswith("res32_")]
    rows_ship, rows_noreduce = [], []
    per_arm = {}
    for key in sorted(keys):
        X = pop[key]
        if X.ndim == 5:
            X = X[:, 0]
        arm_rows_ship, arm_rows_nr = [], []
        for i in range(X.shape[0]):
            x = (X[i] > 0).astype(np.uint8)
            if x.sum() == 0:
                continue
            xp = largest_component(x)
            arm_rows_ship.append(compare(x, xp, describe))
            arm_rows_nr.append(compare(x, xp, describe_noreduce))
        rows_ship += arm_rows_ship
        rows_noreduce += arm_rows_nr
        per_arm[key] = dict(n=len(arm_rows_ship),
                            ship=summarise(arm_rows_ship, POST_REDUCTION + PRE_REDUCTION),
                            noreduce=summarise(arm_rows_nr, POST_REDUCTION + PRE_REDUCTION))
        print(f"  {key}: n={len(arm_rows_ship)}")
    out["arms"] = dict(
        n_arrays=len(keys),
        n_samples=len(rows_ship),
        shipped=summarise(rows_ship, POST_REDUCTION + PRE_REDUCTION),
        no_reduction=summarise(rows_noreduce, POST_REDUCTION + PRE_REDUCTION),
        per_arm=per_arm,
    )

    # ---- (c) two resolutions, synthetic fragmentation ----------------------------------
    synth = {}
    for res, cache in ((32, "cache32.npy"), (48, "cache48.npy")):
        p = os.path.join(DATA, cache)
        if not os.path.exists(p):
            continue
        C = np.load(p, mmap_mode="r")
        idx = np.linspace(0, len(C) - 1, min(120, len(C))).astype(int)
        rng = np.random.default_rng(0)
        sh, nr, ncut, ndeb = [], [], 0, 0
        for i in idx:
            v = np.asarray(C[i]) > 0
            v = v.astype(np.uint8)
            if v.sum() == 0:
                continue
            for maker in (lambda a: frag_sever(a, 1), lambda a: frag_debris(a, rng)):
                x = maker(v)
                if int(ndimage.label(x, structure=np.ones((3, 3, 3)))[1]) <= 1:
                    continue
                xp = largest_component(x)
                sh.append(compare(x, xp, describe))
                nr.append(compare(x, xp, describe_noreduce))
                if maker is not None:
                    pass
            ncut += 1
        synth[f"res{res}"] = dict(
            n_input=len(idx), n_fragmented=len(sh),
            shipped=summarise(sh, POST_REDUCTION + PRE_REDUCTION),
            no_reduction=summarise(nr, POST_REDUCTION + PRE_REDUCTION),
        )
        print(f"  res{res}: {len(sh)} fragmented inputs")
    out["synthetic"] = synth
    out["post_reduction_names"] = POST_REDUCTION
    out["pre_reduction_names"] = PRE_REDUCTION

    with open(os.path.join(DATA, "descriptor_ablation.json"), "w") as f:
        json.dump(out, f, indent=1)

    # ---- report -----------------------------------------------------------------------
    print("\n=== arms (32^3, recorded populations) ===")
    print(f"{'descriptor':<12} {'shipped':>22} {'no reduction':>22}")
    for k in POST_REDUCTION + PRE_REDUCTION:
        s = out["arms"]["shipped"][k]
        r = out["arms"]["no_reduction"][k]
        print(f"{k:<12} id={s['frac_identical']:.3f} mean|d|={s['mean_abs_delta']:.4f}   "
              f"id={r['frac_identical']:.3f} mean|d|={r['mean_abs_delta']:.4f}")
    print("\n=== synthetic fragmentation, by resolution ===")
    for tag, d in synth.items():
        bad = [k for k in POST_REDUCTION if d["shipped"][k]["frac_identical"] < 1.0]
        moved = [k for k in POST_REDUCTION if d["no_reduction"][k]["frac_identical"] < 1.0]
        print(f"{tag}: shipped post-reduction descriptors that moved: {bad}")
        print(f"{tag}: same descriptors when the reduction is disabled: "
              f"{len(moved)}/{len(POST_REDUCTION)} moved -> {moved}")
    print("\nwrote data/descriptor_ablation.json")


if __name__ == "__main__":
    main()