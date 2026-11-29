"""G7 decisive test: hold the ACHIEVED Reynolds number fixed and vary Mach.

The root-cause claim is that the internal LBM's Cd depends on Mach because the
achieved lattice Reynolds number depends on Mach at fixed grid, not because the
physics differs. That makes a sharp, cheap prediction:

    Two runs with the same achieved Re_lat but different Mach and different grid
    must give the same Cd.

From gd/gate_g7_rootcause.py, at tau=0.52 the lattice Reynolds number is
Re_lat = (M*cs)*N/nu with nu = 6.667e-3:

    M=0.05, N=64  ->  Re_lat 277.1
    M=0.10, N=32  ->  Re_lat 277.1

If Cd matches across those two despite a 2x Mach difference and a 2x grid
difference, the Mach dependence is a Reynolds-number artifact in the solver's
accounting and NOT a physical difference. If Cd does not match, the explanation
is incomplete and that is recorded.

This is a same-solver, same-geometry, same-Reynolds comparison. It needs no
OpenFOAM and no reference data, which is why it can be run now.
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
# Enough transits that convergence cannot be the explanation at either Mach.
TRANSITS = 5.0

# (mach, grid) pairs chosen so Re_lat is equal.
PAIRS = [
    (0.05, 64),
    (0.10, 32),
    (0.20, 16),
]


def make_geometry():
    return trimesh.creation.box(extents=(0.25, 1.0, 0.04))


def run(mach, grid, steps):
    mesh = make_geometry()
    dmin, dmax, dsize, mext = rib.compute_geometry_frame(mesh, DOMAIN_SCALE)
    mask = rib.mesh_to_geometry_mask(mesh, grid, dmin, dsize)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = CFDConfig(base_grid_resolution=grid, mach_number=mach,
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
    return {
        "mach": mach,
        "grid": grid,
        "steps": steps,
        "cd": float(c.get("drag_coefficient", float("nan"))),
        "cl": float(c.get("lift_coefficient", float("nan"))),
        "u_lattice": float(c.get("u_lattice", float("nan"))),
        "tau_actual": float(c.get("tau_actual", float("nan"))),
        "re_turbulent": float(c.get("reynolds_number_turbulent", float("nan"))),
        "re_clamped": bool(c.get("reynolds_clamped", False)),
    }


def main():
    rows = []
    for m, g in PAIRS:
        transit = g / (m * CS_LATTICE)
        steps = max(400, int(round(TRANSITS * transit / 100.0)) * 100)
        r = run(m, g, steps)
        r["transits"] = steps / transit
        rows.append(r)
        print("M=%.2f N=%d steps=%d  Cd=%.5f  tau=%.3f  Re_t=%.1f"
              % (m, g, steps, r["cd"], r["tau_actual"], r["re_turbulent"]))

    cds = [r["cd"] for r in rows]
    mean_cd = sum(cds) / len(cds)
    spread = max(cds) - min(cds)
    rel = spread / mean_cd

    # Compare against the fixed-grid spread measured earlier, which was 52.1%.
    fixed_grid_rel_spread = 0.5231

    out = {
        "purpose": (
            "Hold the achieved lattice Reynolds number fixed while varying Mach and grid, "
            "to test whether the Cd Mach dependence is a Reynolds-number artifact."
        ),
        "design": "equal Re_lat pairs: (M,N) = (0.05,64), (0.10,32), (0.20,16)",
        "requested_re": RE,
        "transits": TRANSITS,
        "rows": rows,
        "cd_mean": mean_cd,
        "cd_spread": spread,
        "cd_relative_spread": rel,
        "fixed_grid_relative_spread": fixed_grid_rel_spread,
        "comparison": {
            "spread_at_equal_relat": rel,
            "spread_at_equal_grid": fixed_grid_rel_spread,
            "ratio": rel / fixed_grid_rel_spread,
        },
    }

    if rel < 0.10:
        out["verdict"] = (
            "CONFIRMED: at equal achieved Reynolds number the Cd agrees across a 4x Mach "
            "range and a 4x grid range, to within %.1f%%. The 52%% spread seen at fixed grid "
            "is therefore a Reynolds-number artifact of the solver's lattice accounting, not "
            "a physical Mach dependence." % (100 * rel))
    elif rel < fixed_grid_rel_spread * 0.6:
        out["verdict"] = (
            "PARTIALLY CONFIRMED: holding Re_lat fixed cuts the Cd spread from %.1f%% to "
            "%.1f%%, so Reynolds mismatch accounts for most but not all of the Mach "
            "dependence." % (100 * fixed_grid_rel_spread, 100 * rel))
    else:
        out["verdict"] = (
            "NOT CONFIRMED: holding Re_lat fixed leaves a %.1f%% Cd spread, close to the "
            "%.1f%% seen at fixed grid, so the Mach dependence is not primarily Reynolds "
            "mismatch and the explanation is incomplete." % (
                100 * rel, 100 * fixed_grid_rel_spread))

    path = os.path.join(PROG, "data", "gate_g7_equal_re.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print()
    print("equal-Re_lat Cd spread %.4f (%.1f%%) vs fixed-grid %.1f%%"
          % (spread, 100 * rel, 100 * fixed_grid_rel_spread))
    print(out["verdict"][:160])
    print("wrote", path)


if __name__ == "__main__":
    main()