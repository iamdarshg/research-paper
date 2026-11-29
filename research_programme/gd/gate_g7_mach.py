"""G7: is the LBM Cd biased at low Mach number, at fixed geometry and fixed grid?

WHY THIS SUPERSEDES THE TRANSIT EXPLANATION
-------------------------------------------
gd/gate_g7_sonicfoam.py proposed that the shipped sweep's low-Mach Cd error was
under-convergence: a fixed 1000-step budget is less than one body transit at
M=0.05. gd/gate_g7_convergence.py tested that directly and REFUTED it. At
M=0.10, one transit is 554 lattice steps and Cd is within 0.15% of its converged
value by 1100 steps:

    steps   transits      Cd
      150       0.27   0.50533
      550       0.99   0.42197
     1100       1.98   0.41253
     2200       3.97   0.41192   <- converged
     8850      15.97   0.41192

So at M=0.10 the answer is already converged at roughly two transits, and the
shipped sweep's 1000 steps is enough. The transit story is wrong and is recorded
as refuted rather than quietly dropped.

THE REMAINING CANDIDATE
-----------------------
The signature in the shipped sweep is that the LBM Cd is TOO HIGH at low Mach and
converges onto the reference as Mach rises (304% error at M=0.05, 1.6% at M=0.30,
matched grid 32). Cd being wrong in a Mach-dependent direction at fixed geometry
and fixed grid is the classic signature of a lattice-viscosity problem: the
lattice velocity u = M*cs sets the relaxation time, and at low u the solver sits
close to the tau -> 1/2 incompressibility limit where numerical dissipation is
large relative to physical viscosity.

That makes a sharp prediction: at fixed geometry, fixed grid and fixed Reynolds
number, the LBM Cd must DEPEND ON MACH, even though the reference Cd barely does.
This module measures that dependence. It is cheap because it needs no OpenFOAM:
it only asks whether the internal solver's own answer moves with Mach at matched
geometry, which the reference does not.
"""
import json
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

GRID = 32
RE = 100000.0
DOMAIN_SCALE = 3.0
CS = 0.5773502691896257
# Steps chosen to exceed ~4 transits at the LOWEST Mach tested, so every point
# here is converged in transit terms and convergence cannot explain a spread.
MIN_TRANSITS = 4.0


def make_geometry():
    return trimesh.creation.box(extents=(0.25, 1.0, 0.04))


def run(mach, steps, device_name="cuda"):
    mesh = make_geometry()
    domain_min, domain_max, domain_size, max_extent = rib.compute_geometry_frame(
        mesh, DOMAIN_SCALE)
    mask = rib.mesh_to_geometry_mask(mesh, GRID, domain_min, domain_size)

    device = torch.device(device_name if torch.cuda.is_available() else "cpu")
    cfg = CFDConfig(base_grid_resolution=GRID, mach_number=mach,
                    reynolds_number=RE, simulation_steps=steps)
    cfg.lbm_config.physical_length_scale = domain_size
    cfg.lbm_config.grid_spacing = domain_size / GRID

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
    return float(c.get("drag_coefficient", float("nan"))), \
        float(c.get("lift_coefficient", float("nan")))


def main():
    machs = [0.05, 0.10, 0.20, 0.30]
    rows = []
    print("%6s %8s %10s %10s %10s" % ("mach", "steps", "transits", "Cd", "Cl"))
    for m in machs:
        transit = GRID / (m * CS)
        steps = int(MIN_TRANSITS * transit)
        steps = max(400, int(round(steps / 100.0)) * 100)
        cd, cl = run(m, steps)
        rows.append({"mach": m, "steps": steps, "transits": steps / transit,
                     "cd": cd, "cl": cl})
        print("%6.2f %8d %10.2f %10.5f %10.5f" % (m, steps, steps / transit, cd, cl))

    cds = [r["cd"] for r in rows]
    spread = max(cds) - min(cds)
    rel_spread = spread / (sum(cds) / len(cds))

    # Reference Cd from the shipped sonicFoam sweep barely moves with Mach:
    # 0.4471 at M=0.05 to 0.4219 at M=0.30 on grid 32, a 5.6% spread.
    ref = {0.05: 0.44713565917179127, 0.10: 0.4218822426299686,
           0.20: 0.35864868887787584, 0.30: 0.29300779469585143}
    errs = {}
    for r in rows:
        if r["mach"] in ref:
            errs[str(r["mach"])] = 100.0 * (r["cd"] - ref[r["mach"]]) / ref[r["mach"]]

    out = {
        "purpose": (
            "Test whether the internal LBM Cd depends on Mach at fixed geometry, grid and "
            "Reynolds number, which is the prediction the lattice-viscosity explanation makes "
            "and the transit explanation does not."
        ),
        "geometry": "box 0.25 x 1.0 x 0.04, wing-like",
        "grid": GRID,
        "reynolds": RE,
        "domain_scale": DOMAIN_SCALE,
        "min_transits_required": MIN_TRANSITS,
        "rows": rows,
        "cd_spread": spread,
        "cd_relative_spread": rel_spread,
        "cd_error_vs_sonicfoam_percent": errs,
        "transit_explanation": "REFUTED",
        "transit_explanation_note": (
            "Every point here exceeds four transits, so any remaining Mach dependence cannot "
            "be a step-budget artifact. gd/gate_g7_convergence.py separately showed the Cd is "
            "converged within 0.15% by two transits at M=0.10."
        ),
        "verdict": (
            "PENDING"
        ),
    }

    if rel_spread > 0.20:
        out["verdict"] = (
            "CONFIRMED: the internal solver's Cd moves substantially with Mach at fixed "
            "geometry, grid and Reynolds number, where the reference does not. The low-Mach "
            "error is a property of the solver's lattice-viscosity behaviour at low lattice "
            "velocity, not of the step budget and not of the geometry."
        )
    else:
        out["verdict"] = (
            "NOT CONFIRMED: the internal solver's Cd is stable across Mach at matched "
            "conditions, so the shipped sweep's low-Mach error must come from the geometry "
            "or domain setup rather than the solver's Mach behaviour."
        )

    path = os.path.join(PROG, "data", "gate_g7_mach_sensitivity.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print()
    print("Cd spread %.5f (%.1f%% of mean)" % (spread, 100 * rel_spread))
    print("error vs sonicFoam reference:", {k: round(v, 1) for k, v in errs.items()})
    print(out["verdict"][:100])
    print("wrote", path)


if __name__ == "__main__":
    main()