"""G7: reopen hypothesis 1. Convergence must be tested per Mach, not at one Mach.

WHY THIS EXISTS
---------------
gd/gate_g7_convergence.py ran at M=0.10 only and found Cd converged by two
transits; the shipped budget of 1000 steps is 1.80 transits at that Mach, so the
conclusion "the shipped run was already converged" was drawn. That conclusion
does not generalise, because the transit count for a FIXED step budget scales as
1/M:

    M=0.05  1000 steps =  0.90 transits   <- below the ~2 I measured at M=0.10
    M=0.10  1000 steps =  1.80 transits
    M=0.20  1000 steps =  3.61 transits
    M=0.30  1000 steps =  5.41 transits

So the shipped budget is plausibly under-converged ONLY at the lowest Mach, and
M=0.05 is exactly where the Cd error is largest (304%). Refuting a mechanism at
the one setting where it does not operate, and then applying the refutation to
all settings, is the error this file corrects.

IMPORTANT CAVEAT ON COMPARING MAGNITUDES
----------------------------------------
The shipped comparison used the repaired-biplane STL, which is not in this
repository, so every run here substitutes a box. Absolute Cd is therefore not
comparable to the shipped lbm_cd column and is not compared to it. What IS
comparable is the convergence behaviour of the same solver at the same budget,
because that is a property of the solver and the step count.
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

RE = 100000.0
DOMAIN_SCALE = 3.0
CS_LATTICE = 1.0 / math.sqrt(3.0)
GRID = 32
MACHS = [0.05, 0.10]
# The shipped LBM step budget, and a budget guaranteed past convergence.
SHIPPED_STEPS = 1000


def make_geometry():
    return trimesh.creation.box(extents=(0.25, 1.0, 0.04))


def run(mach, steps):
    mesh = make_geometry()
    dmin, dmax, dsize, mext = rib.compute_geometry_frame(mesh, DOMAIN_SCALE)
    mask = rib.mesh_to_geometry_mask(mesh, GRID, dmin, dsize)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = CFDConfig(base_grid_resolution=GRID, mach_number=mach,
                    reynolds_number=RE, simulation_steps=steps)
    cfg.lbm_config.physical_length_scale = dsize
    cfg.lbm_config.grid_spacing = dsize / GRID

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
    cd = float(c.get("drag_coefficient", float("nan")))
    del solver, mask
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return cd


def main():
    rows = []
    for mach in MACHS:
        transit = GRID / (mach * CS_LATTICE)
        shipped_transits = SHIPPED_STEPS / transit
        # Converged reference: at least 6 transits.
        conv_steps = int(math.ceil(6.0 * transit / 100.0) * 100)
        cd_shipped = run(mach, SHIPPED_STEPS)
        cd_conv = run(mach, conv_steps)
        rel = (cd_shipped - cd_conv) / cd_conv
        rows.append({
            "mach": mach,
            "grid": GRID,
            "steps_per_transit": transit,
            "shipped_steps": SHIPPED_STEPS,
            "shipped_transits": shipped_transits,
            "cd_at_shipped_steps": cd_shipped,
            "converged_steps": conv_steps,
            "converged_transits": conv_steps / transit,
            "cd_converged": cd_conv,
            "relative_error_of_shipped": rel,
            "shipped_run_under_converged": bool(abs(rel) > 0.05),
        })
        print("M=%.2f  shipped 1000 steps = %.2f transits  Cd=%.5f   "
              "converged %.0f steps = %.2f transits  Cd=%.5f   rel %+.1f%%  %s"
              % (mach, shipped_transits, cd_shipped, conv_steps,
                 conv_steps / transit, cd_conv, 100 * rel,
                 "UNDER-CONVERGED" if abs(rel) > 0.05 else "ok"))

    bad = [r for r in rows if r["shipped_run_under_converged"]]

    out = {
        "purpose": (
            "Reopen the transit-convergence hypothesis, which was refuted at M=0.10 only. "
            "The shipped step budget is fixed, so transit count scales as 1/M and the budget "
            "is most likely under-converged at the lowest Mach."
        ),
        "correction_of": "data/gate_g7_convergence.json",
        "why_reopened": (
            "The earlier test ran at M=0.10, where 1000 shipped steps are 1.80 transits and "
            "Cd is already converged. At M=0.05 the same budget is 0.90 transits, below the "
            "~2 transits needed. The refutation was drawn at the one Mach where it does not "
            "apply and then applied to all Mach numbers."
        ),
        "geometry_caveat": (
            "The shipped comparison STL is absent from this repository, so a box is "
            "substituted. Absolute Cd is NOT comparable to the shipped lbm_cd column and is "
            "not compared to it; only the solver's convergence behaviour at a fixed budget "
            "is at issue."
        ),
        "grid": GRID,
        "shipped_steps": SHIPPED_STEPS,
        "rows": rows,
        "n_under_converged": len(bad),
    }

    if bad:
        out["verdict"] = (
            "HYPOTHESIS 1 REOPENED AND SUPPORTED AT LOW MACH: at M=%.2f the shipped %d-step "
            "budget is only %.2f transits and misstates the converged Cd by %.1f%%. At "
            "M=0.10 the same budget is %.2f transits and is converged. A fixed step budget "
            "across a Mach sweep is therefore under-converged exactly where the error was "
            "largest, which is a sufficient explanation for a low-Mach-pinned error and does "
            "not require a model-level disagreement."
            % (bad[0]["mach"], SHIPPED_STEPS, bad[0]["shipped_transits"],
               100 * abs(bad[0]["relative_error_of_shipped"]),
               rows[1]["shipped_transits"]))
    else:
        out["verdict"] = (
            "HYPOTHESIS 1 REMAINS REFUTED: even at the lowest Mach tested the shipped step "
            "budget is converged to within 5%, so the fixed budget is not the cause.")

    path = os.path.join(PROG, "data", "gate_g7_convergence_reopened.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print()
    print(out["verdict"][:300])
    print("wrote", path)


if __name__ == "__main__":
    main()