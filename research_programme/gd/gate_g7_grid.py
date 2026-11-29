"""G7: grid-refinement study at fixed Mach. Is the internal LBM Cd grid-converged?

THREE HYPOTHESES, TWO ALREADY REFUTED
-------------------------------------
1. Transit under-convergence (data/gate_g7_convergence.json). REFUTED: Cd is
   within 0.15% of converged by two transits at M=0.10, and the shipped 1000
   steps exceeds that.
2. Reynolds mismatch (data/gate_g7_equal_re.json). REFUTED: holding the achieved
   lattice Reynolds number fixed across (M,N) = (0.05,64), (0.10,32), (0.20,16)
   leaves a 47.1% Cd spread, barely below the 52.3% at fixed grid.

What those two experiments jointly revealed is that Cd tracks the GRID:

    N=64  Cd=0.34560
    N=32  Cd=0.41192
    N=16  Cd=0.55106

monotonically, while the achieved Reynolds number is constant to within 0.6%.
Each halving of the grid adds roughly 0.1 to Cd. That is the signature of a
solution that is not grid-converged: the coefficient carries a resolution-
dependent numerical error that shrinks as the grid is refined.

THIS TEST
---------
At fixed Mach and fixed requested Reynolds number, sweep the grid as high as the
8 GB card allows and fit the convergence order. If Cd falls and flattens, the
shipped 32/64 grids were unconverged and the comparison was against an
unconverged number. If Cd is flat above some grid, then those grids were fine and
the grid hypothesis is refuted too.

The highest grid is bounded by memory, so the study reports the grid reached and
does not claim a converged value it did not attain.
"""
import json
import math
import os
import sys

import torch
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
REPO = os.path.dirname(PROG)
sys.path.insert(0, os.path.join(REPO, "CLI"))
sys.path.insert(0, REPO)

import run_internal_benchmark as rib  # noqa: E402
from aircraft_diffusion_cfd import CFDConfig, LBMPhysicsConfig  # noqa: E402
from advanced_lbm_solver import D3Q27CascadedSolver  # noqa: E402

MACH = 0.10
RE = 100000.0
DOMAIN_SCALE = 3.0
CS_LATTICE = 1.0 / math.sqrt(3.0)
TRANSITS = 4.0
GRIDS = [16, 24, 32, 48, 64]


def make_geometry():
    return trimesh.creation.box(extents=(0.25, 1.0, 0.04))


def run(grid, steps):
    mesh = make_geometry()
    dmin, dmax, dsize, mext = rib.compute_geometry_frame(mesh, DOMAIN_SCALE)
    mask = rib.mesh_to_geometry_mask(mesh, grid, dmin, dsize)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = CFDConfig(base_grid_resolution=grid, mach_number=MACH,
                    reynolds_number=RE, simulation_steps=steps)
    cfg.lbm_config.physical_length_scale = dsize
    cfg.lbm_config.grid_spacing = dsize / grid

    solver = D3Q27CascadedSolver(cfg, device, LBMPhysicsConfig)
    mask = mask.to(device, non_blocking=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    solver.collide_stream(mask, steps=steps)
    if device.type == "cuda":
        torch.cuda.synchronize()
    c = solver.compute_aerodynamic_coefficients(mask)
    if device.type == "cuda":
        torch.cuda.synchronize()
    del solver, mask
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "grid": grid,
        "steps": steps,
        "cd": float(c.get("drag_coefficient", float("nan"))),
        "cl": float(c.get("lift_coefficient", float("nan"))),
        "tau_actual": float(c.get("tau_actual", float("nan"))),
        "re_turbulent": float(c.get("reynolds_number_turbulent", float("nan"))),
        "projected_area_lattice": float(c.get("projected_area_lattice", 0.0)),
    }


def main():
    rows = []
    print("%6s %8s %10s %10s" % ("grid", "steps", "Cd", "Re_t"))
    for g in GRIDS:
        transit = g / (MACH * CS_LATTICE)
        steps = max(400, int(round(TRANSITS * transit / 100.0)) * 100)
        try:
            r = run(g, steps)
        except torch.cuda.OutOfMemoryError:
            print("%6d  OOM at this grid; stopping" % g)
            break
        rows.append(r)
        print("%6d %8d %10.5f %10.1f" % (g, steps, r["cd"], r["re_turbulent"]))

    # Successive differences: a converged solution has them shrinking.
    diffs = []
    for a, b in zip(rows, rows[1:]):
        diffs.append({
            "from": a["grid"], "to": b["grid"],
            "dcd": b["cd"] - a["cd"],
            "rel": (b["cd"] - a["cd"]) / a["cd"],
        })

    # Observed order of accuracy from the last three grids, if they are close
    # enough in grid for a ratio to mean anything.
    order = None
    if len(rows) >= 3:
        c1, c2, c3 = rows[-3]["cd"], rows[-2]["cd"], rows[-1]["cd"]
        r1 = abs(c2 - c1)
        r2 = abs(c3 - c2)
        if r1 > 0 and r2 > 0:
            order = math.log(r1 / r2) / math.log(rows[-1]["grid"] / rows[-2]["grid"])

    last_rel = abs(diffs[-1]["rel"]) if diffs else None
    monotone_fall = all(d["dcd"] < 0 for d in diffs) if diffs else None

    out = {
        "purpose": (
            "Test whether the internal LBM Cd is grid-converged at the grids the shipped "
            "sonicFoam comparison used, after transit and Reynolds explanations were refuted."
        ),
        "mach": MACH,
        "requested_re": RE,
        "transits": TRANSITS,
        "rows": rows,
        "successive_differences": diffs,
        "observed_order": order,
        "last_rel_change": last_rel,
        "monotone_fall": monotone_fall,
        "refuted_hypotheses": [
            {"hypothesis": "transit under-convergence",
             "artefact": "data/gate_g7_convergence.json",
             "why_refuted": "Cd within 0.15% of converged by two transits at M=0.10"},
            {"hypothesis": "Reynolds mismatch",
             "artefact": "data/gate_g7_equal_re.json",
             "why_refuted": "47.1% Cd spread remains at fixed achieved Re_lat"},
        ],
    }

    if last_rel is not None and last_rel < 0.05 and monotone_fall:
        out["verdict"] = (
            "GRID_CONVERGED above N=%d: the last refinement changes Cd by %.1f%%, so the "
            "shipped 32/64 comparison was against an unconverged coefficient at the coarser "
            "grid but converged at the finest grid tested."
            % (rows[-1]["grid"], 100 * last_rel))
    elif monotone_fall:
        out["verdict"] = (
            "NOT CONVERGED in the range tested: Cd is still falling by %.1f%% at N=%d. The "
            "shipped 32/64 grids were both under-resolved, so the sonicFoam comparison was "
            "made against unconverged coefficients. A converged value needs a larger grid "
            "than this device allows." % (100 * (last_rel or 0), rows[-1]["grid"]))
    else:
        out["verdict"] = (
            "NO MONOTONE REFINEMENT: Cd does not fall consistently with grid, so the grid "
            "hypothesis is not supported either and the Mach dependence has a different "
            "cause.")

    path = os.path.join(PROG, "data", "gate_g7_grid.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print()
    if diffs:
        for d in diffs:
            print("  N=%2d -> %2d  dCd %+.5f (%+.1f%%)"
                  % (d["from"], d["to"], d["dcd"], 100 * d["rel"]))
        print("observed order %.2f, last rel change %.4f" % (order or float("nan"), last_rel))
    print(out["verdict"][:170])
    print("wrote", path)


if __name__ == "__main__":
    main()