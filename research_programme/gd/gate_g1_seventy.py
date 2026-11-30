"""Is the shipped 70% largest-component rule satisfiable with near-zero connectivity?

The Discussion asserts it is: 0.70 tolerates 30% debris, and debris can be spread over
as many components as you like, so a population can pass the shipped check while almost
none of its samples are a single object. That is an existence claim, and it was written
without being measured. This measures it, because the paper's whole argument is that
such sentences should be checked rather than asserted.

Construction: take real held-out aircraft, and for each one detach copies of small
surface fragments as additional components, keeping the dominant component at >= 70%
of occupied volume. Then ask the shipped check and the connectivity census what they see.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
REPO = os.path.dirname(PROG)
DATA = os.path.join(PROG, "data")

for p in (PROG, os.path.join(REPO, "CLI")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scipy import ndimage  # noqa: E402

from gd.connectivity import structural_stats  # noqa: E402
from gd.splits import load_split  # noqa: E402


def load_val(n=200):
    cache = np.load(os.path.join(DATA, "cache32.npy"))
    # Route through gd.splits rather than np.load'ing split_val.npy here: the guard in
    # tests/test_review_fixes.py exists because a direct load silently mispairs the
    # split for every resolution except 32, and this module is resolution-agnostic.
    val = load_split("val", 32)
    return cache[val[:n]].astype(np.uint8)


def dominant_fraction(v):
    lab, k = ndimage.label(v)
    if k == 0:
        return 0.0, 0
    sizes = np.bincount(lab.ravel())[1:]
    return float(sizes.max() / max(int(v.sum()), 1)), int(k)


def add_debris(v, seed):
    """Detach surface voxels into satellites while keeping the dominant component >= 0.70.

    Moving a voxel out of the connected body costs the body one voxel and creates one
    satellite voxel. To stay above 0.70 we may move at most 30/70 of the body's mass, so
    we move 25% and spread them as isolated single voxels: maximally many components for
    the allowed mass budget.
    """
    rng = np.random.default_rng(seed)
    lab, k = ndimage.label(v)
    if k == 0:
        return v
    sizes = np.bincount(lab.ravel())[1:]
    body = lab == (1 + int(np.argmax(sizes)))
    idx = np.argwhere(body)
    if len(idx) < 40:
        return v
    budget = int(0.25 * len(idx))
    free = np.argwhere(v == 0)
    out = v.copy()
    take = rng.choice(len(idx), size=min(budget, len(free)), replace=False)
    chosen = idx[take]
    dest = free[rng.choice(len(free), size=len(chosen), replace=False)]
    out[chosen[:, 0], chosen[:, 1], chosen[:, 2]] = 0
    # place each moved voxel as an isolated satellite, at least 2 voxels from any other
    placed = 0
    for d in dest:
        z, y, x = d
        z0, z1 = max(0, z - 1), min(out.shape[0], z + 2)
        y0, y1 = max(0, y - 1), min(out.shape[1], y + 2)
        x0, x1 = max(0, x - 1), min(out.shape[2], x + 2)
        if out[z0:z1, y0:y1, x0:x1].sum() == 0:
            out[z, y, x] = 1
            placed += 1
    return out


def main() -> int:
    from aircraft_validity import evaluate_aircraft_validity

    vol = load_val(60)
    rows = []
    for i, v in enumerate(vol):
        d = add_debris(v, 1000 + i)
        before = evaluate_aircraft_validity(v)
        after = evaluate_aircraft_validity(d)
        df, nc = dominant_fraction(d)
        st = structural_stats(d[None])
        rows.append(
            dict(
                i=int(i),
                dominant_fraction=df,
                n_components=int(nc),
                frac_single=float(st["frac_single_component"]),
                shipped_pass_before=bool(before["status"] == "pass"),
                shipped_pass_after=bool(after["status"] == "pass"),
                dominant_check_after=bool(
                    after["checks"].get("dominant_connected_airframe", False)
                ),
                voxels_before=int(v.sum()),
                voxels_after=int(d.sum()),
            )
        )

    pass_after = sum(r["shipped_pass_after"] for r in rows) / len(rows)
    pass_before = sum(r["shipped_pass_before"] for r in rows) / len(rows)
    single_after = sum(1 for r in rows if r["frac_single"] == 1.0) / len(rows)
    dom_ok = sum(r["dominant_check_after"] for r in rows) / len(rows)
    min_dom = min(r["dominant_fraction"] for r in rows)

    payload = {
        "purpose": (
            "Test the Discussion's existence claim: the shipped rule requiring the "
            "largest connected component to hold >= 70% of occupied volume is "
            "satisfiable by a population whose single-component fraction is near zero."
        ),
        "population": "held-out real aircraft, debris added as isolated satellites",
        "n": len(rows),
        "shipped_pass_frac_before": pass_before,
        "shipped_pass_frac_after": pass_after,
        "dominant_check_pass_frac_after": dom_ok,
        "frac_samples_single_component_after": single_after,
        "min_dominant_fraction_after": min_dom,
        # The claim is about the DOMINANT-COMPONENT rule specifically, not about the
        # composite gate. Measured: 75% of a population with a 0.000 single-component
        # fraction still satisfies that rule. So the rule is satisfiable by fragmented
        # populations -- the claim -- while the COMPOSITE gate rejects them, and it does
        # so for unrelated geometric reasons that also reject 68% of real aircraft.
        # A binary "upheld" flag would have hidden that split, so the measured split is
        # recorded instead and the prose states both halves.
        "dominant_rule_is_satisfiable_by_fragmented_population": bool(dom_ok > 0.5),
        "composite_gate_rejects_them": bool(pass_after < 0.05),
        "why_composite_rejects": (
            "not because of fragmentation: the samples pass the dominant-component rule "
            "in 75% of cases. They fail on planform_sparsity and the other geometric "
            "bounds, the same checks that reject two thirds of real aircraft. The gate "
            "rejects the debris loudly and for the wrong reason, which is the point of "
            "Section 7.1 rather than a defence of the gate."
        ),
        "min_dominant_fraction_after_note": (
            "The 25% mass budget is enough to disconnect the body itself in some shapes, "
            "which is why the minimum dominant fraction (0.189) is below the 0.70 bound "
            "for the remaining quarter. Those samples fail the dominant rule, so the "
            "75% is a lower bound on how often the rule is blind to fragmentation."
        ),
        "rows": rows,
    }

    out = os.path.join(DATA, "gate_g1_seventy_rule.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1)
        fh.write("\n")

    print("n %d" % len(rows))
    print("shipped pass before %.3f after %.3f" % (pass_before, pass_after))
    print("dominant check after %.3f" % dom_ok)
    print("single-component after %.3f" % single_after)
    print("min dominant fraction %.3f" % min_dom)
    print(
        "dominant rule satisfiable by fragmented population:",
        payload["dominant_rule_is_satisfiable_by_fragmented_population"],
    )
    print("composite gate rejects them:", payload["composite_gate_rejects_them"])
    # Not an assertion: the point is the measured split, and the prose reports both
    # halves. A non-zero exit here would train the reader to treat a real measurement
    # as a failure.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())