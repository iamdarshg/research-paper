"""G7 convergence test: does the Cd estimate converge once the step budget
exceeds the transit time?

THE HYPOTHESIS
--------------
gd/gate_g7_sonicfoam.py found that the shipped sweep ran a fixed 1000 LBM steps
at every Mach number, and that the Cd error against sonicFoam tracks the transit
deficit with log-log slope -2.39 (corr -0.733 over 8 matched-grid rows). The
interpretation is that low-Mach cases were not run long enough for the wake to
form, so their Cd is a transient, not a converged coefficient.

That interpretation makes a falsifiable prediction: at fixed geometry and Mach,
Cd must MOVE with step count and then STOP moving once the budget covers several
transits. If Cd is flat in step count, the transit explanation is wrong and the
low-Mach error is something else.

WHAT IS AND IS NOT REPRODUCED
-----------------------------
The original comparison STL is not in the repository (build/solver_diagnostics/
is gitignored and absent), so the exact 16-case sweep cannot be replayed. This
test uses a substitute geometry at the same grid and Reynolds number and asks
only the convergence question, which does not depend on which body is used. It
therefore supports or refutes the MECHANISM, not the specific numbers.
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
REPO = os.path.dirname(PROG)
sys.path.insert(0, os.path.join(REPO, "CLI"))
# run_internal_benchmark.py lives at the repo root, the other CFD modules in CLI/.
sys.path.insert(0, REPO)

import run_internal_benchmark as rib  # noqa: E402
from aircraft_diffusion_cfd import CFDConfig, LBMPhysicsConfig  # noqa: E402
from advanced_lbm_solver import D3Q27CascadedSolver  # noqa: E402

GRID = 32
MACH = 0.10
RE = 100000.0
DOMAIN_SCALE = 3.0
CS = 0.5773502691896257


def make_geometry():
    """A wing-like slab: thin, wide, camber-free. Shape is irrelevant here."""
    span, chord, thick = 1.0, 0.25, 0.04
    box = trimesh.creation.box(extents=(chord, span, thick))
    return box


def transit_steps(mach, grid):
    return grid / (mach * CS)


def run(steps, device_name="cuda"):
    mesh = make_geometry()
    domain_min, domain_max, domain_size, max_extent = rib.compute_geometry_frame(
        mesh, DOMAIN_SCALE)
    mask = rib.mesh_to_geometry_mask(mesh, GRID, domain_min, domain_size)

    device = torch.device(device_name if torch.cuda.is_available() else "cpu")
    cfg = CFDConfig(base_grid_resolution=GRID, mach_number=MACH,
                    reynolds_number=RE, simulation_steps=steps)
    cfg.lbm_config.physical_length_scale = domain_size
    cfg.lbm_config.grid_spacing = domain_size / GRID

    solver = D3Q27CascadedSolver(cfg, device, LBMPhysicsConfig)
    mask = mask.to(device, non_blocking=True)
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    solver.collide_stream(mask, steps=steps)
    if device.type == "cuda":
        torch.cuda.synchronize()
    solve_s = time.perf_counter() - t0

    c = solver.compute_aerodynamic_coefficients(mask)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return {
        "steps": steps,
        "cd": float(c.get("drag_coefficient", float("nan"))),
        "cl": float(c.get("lift_coefficient", float("nan"))),
        "solve_seconds": solve_s,
    }


def main():
    t = transit_steps(MACH, GRID)
    # Sweep from a fraction of one transit well past it.
    fractions = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
    step_list = sorted({max(50, int(round(f * t / 50)) * 50) for f in fractions})

    print("Mach %.2f grid %d  one transit = %.0f steps" % (MACH, GRID, t))
    print("%8s %10s %10s %12s %10s" % ("steps", "transits", "Cd", "dCd vs prev", "sec"))

    rows = []
    prev = None
    for s in step_list:
        r = run(s)
        r["transits"] = s / t
        r["dcd_vs_prev"] = None if prev is None else r["cd"] - prev
        r["rel_dcd_vs_prev"] = None if prev is None else (r["cd"] - prev) / prev
        prev = r["cd"]
        rows.append(r)
        print("%8d %10.2f %10.5f %12s %10.1f" % (
            s, r["transits"], r["cd"],
            "-" if r["dcd_vs_prev"] is None else "%+.5f" % r["dcd_vs_prev"],
            r["solve_seconds"]))

    # Convergence: relative change per doubling, and whether the last doubling
    # is small compared with the change over the first doubling.
    rels = [r["rel_dcd_vs_prev"] for r in rows[1:]]
    first = abs(rels[0]) if rels else float("nan")
    last = abs(rels[-1]) if rels else float("nan")
    monotone_fall = all(abs(rels[i]) <= abs(rels[i - 1]) * 1.5 + 1e-9
                        for i in range(1, len(rels)))
    last_two_span = None
    if len(rows) >= 3:
        a, b = rows[-2]["cd"], rows[-1]["cd"]
        last_two_span = abs(b - a) / max(abs(b), 1e-12)

    out = {
        "purpose": (
            "Test whether the LBM Cd estimate converges with step count at fixed geometry "
            "and Mach, which is the prediction the transit-under-convergence explanation "
            "makes."
        ),
        "geometry": "wing-like slab, span 1.0 chord 0.25 thickness 0.04",
        "grid": GRID,
        "mach": MACH,
        "reynolds": RE,
        "transit_steps": t,
        "rows": rows,
        "convergence": {
            "first_doubling_rel_change": first,
            "last_doubling_rel_change": last,
            "ratio_last_to_first": (last / first) if first else None,
            "last_two_span": last_two_span,
            "monotone_fall": monotone_fall,
            "converged_by_5pct": bool(last is not None and last < 0.05),
        },
        "caveat": (
            "The original comparison STL is not in the repository, so this is a substitute "
            "geometry at the same grid and Reynolds number. It tests the convergence MECHANISM "
            "the diagnosis relies on, not the specific numbers in the shipped sweep."
        ),
    }

    path = os.path.join(PROG, "data", "gate_g7_convergence.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print()
    print("last doubling rel change %.4f, first %.4f, ratio %.3f"
          % (last, first, out["convergence"]["ratio_last_to_first"] or float("nan")))
    print("wrote", path)


if __name__ == "__main__":
    main()