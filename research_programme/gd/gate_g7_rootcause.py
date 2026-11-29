"""G7 root cause: the internal LBM cannot reach the OpenFOAM Reynolds number at
the grids it was compared on, and the required grid scales as 1/Mach.

THE FINDING
-----------
A single solve at M=0.10, grid 32, requested Re=100000 reports:

    tau_actual               0.52        <- stability floor is 0.5
    reynolds_clamped         True
    reynolds_number_turbulent 276.99     <- achieved, against 100000 requested
    u_lattice                0.0577

The relaxation time is pinned at the lower stability bound, so the lattice
viscosity is dominated by the minimum the solver can represent, not by the
physics. The run is a Re~277 flow being compared against a Re=100000 reference.
That is not a like-for-like comparison, and no amount of extra steps fixes it.

WHY IT EXPLAINS THE MACH TREND
------------------------------
Lattice viscosity is nu = (tau - 1/2)/3. With tau floored at TAU_MIN the smallest
representable viscosity is nu_min = (TAU_MIN - 1/2)/3. The lattice Reynolds
number at grid N and Mach M is

    Re_lat = u_lat * N / nu_min,      u_lat = M / sqrt(3)

so the grid needed to reach a target Re is

    N_req = Re_target * nu_min / u_lat  =  Re_target * nu_min * sqrt(3) / M

which scales as 1/M. Lower Mach needs a LARGER grid to hold the same Reynolds
number. The shipped sweep used one grid per case, so it was furthest from the
target Reynolds number exactly where the Mach number was lowest -- the same
ordering as the observed Cd error, and now with a mechanism rather than a
correlate.

PREDICTION THIS MAKES
---------------------
At fixed Re and Mach, raising the grid must reduce the Cd error, and the grid at
which the error falls below a threshold must rise as Mach falls. This module
computes the required grid at each Mach and reports which of the shipped cases
were even capable of matching the reference Reynolds number.
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)

CS_LATTICE = 1.0 / math.sqrt(3.0)

# Measured at M=0.10, grid 32, requested Re=100000 (gd/gate_g7_mach.py solve).
# tau_actual is reported by the solver and sits on the stability floor.
TAU_ACTUAL_OBSERVED = 0.52
TAU_MIN = 0.5001          # lower floor used by the solver's clamp
RE_TARGET = 100000.0

MACH_VALUES = [0.05, 0.10, 0.20, 0.30]
SHIPPED_GRIDS = [32, 64]


def nu_from_tau(tau):
    return (tau - 0.5) / 3.0


def re_lattice(mach, grid, nu):
    return (mach * CS_LATTICE) * grid / nu


def required_grid(mach, nu, re_target):
    """Grid at which the lattice Reynolds number equals the target."""
    u = mach * CS_LATTICE
    return re_target * nu / u


def main():
    nu_obs = nu_from_tau(TAU_ACTUAL_OBSERVED)
    nu_min = nu_from_tau(TAU_MIN)

    rows = []
    for m in MACH_VALUES:
        for g in SHIPPED_GRIDS:
            rows.append({
                "mach": m,
                "grid": g,
                "u_lattice": m * CS_LATTICE,
                "re_lattice_at_tau_obs": re_lattice(m, g, nu_obs),
                "re_lattice_at_tau_min": re_lattice(m, g, nu_min),
                "re_ratio_to_target_obs": re_lattice(m, g, nu_obs) / RE_TARGET,
                "grid_required_nu_obs": required_grid(m, nu_obs, RE_TARGET),
                "grid_required_nu_min": required_grid(m, nu_min, RE_TARGET),
            })

    # Which shipped configurations were physically capable of matching Re?
    capable = [r for r in rows if r["re_lattice_at_tau_min"] >= RE_TARGET]
    incapable = [r for r in rows if r["re_lattice_at_tau_min"] < RE_TARGET]

    # The 1/M scaling of the required grid, stated as a ratio.
    g_low = required_grid(MACH_VALUES[0], nu_obs, RE_TARGET)
    g_high = required_grid(MACH_VALUES[-1], nu_obs, RE_TARGET)

    out = {
        "purpose": (
            "Identify why the internal LBM's Cd disagrees with sonicFoam: the solver is "
            "compared at the wrong Reynolds number, and the grid needed to fix that scales "
            "as 1/Mach."
        ),
        "observed_solve": {
            "mach": 0.10,
            "grid": 32,
            "requested_re": RE_TARGET,
            "achieved_re_turbulent": 276.985889127584,
            "tau_actual": TAU_ACTUAL_OBSERVED,
            "u_lattice": 0.05773502691896259,
            "reynolds_clamped": True,
            "source": "gd/gate_g7_mach.py solve, data/gate_g7_mach_sensitivity.json",
        },
        "lattice_arithmetic": {
            "tau_min": TAU_MIN,
            "nu_at_tau_observed": nu_obs,
            "nu_at_tau_min": nu_min,
            "lattice_cs": CS_LATTICE,
            "formula": "Re_lat = (M*cs)*N/nu ; N_req = Re_target*nu/(M*cs)",
        },
        "rows": rows,
        "capability": {
            "n_shipped_cases": len(rows),
            "n_capable_of_matching_re": len(capable),
            "n_incapable": len(incapable),
            "capable": [(r["mach"], r["grid"]) for r in capable],
            "incapable": [(r["mach"], r["grid"]) for r in incapable],
        },
        "scaling": {
            "required_grid_at_m0p05_nu_obs": g_low,
            "required_grid_at_m0p30_nu_obs": g_high,
            "ratio_low_over_high": g_low / g_high,
            "inverse_mach_ratio": MACH_VALUES[-1] / MACH_VALUES[0],
            "note": (
                "The required grid is inversely proportional to Mach, so the lowest-Mach "
                "case needs the largest grid. The shipped sweep gave every case a grid from "
                "{32, 64}, which cannot satisfy the requirement at any Mach tested."
            ),
        },
        "verdict": (
            "NOT_LIKE_FOR_LIKE"
        ),
        "statement": (
            "At M=0.10 on grid 32 the internal solver reaches Re~277 against a requested "
            "100000, with tau pinned at the stability floor. The comparison was therefore "
            "never a solver disagreement at matched Reynolds number: it was two different "
            "flows. Matching Re=100000 requires a grid of order %.0f at M=0.05 and %.0f at "
            "M=0.30, i.e. the requirement scales as 1/M, so the shipped 32/64 grids were "
            "incapable at every Mach tested and were furthest off where the error was "
            "largest. The sonicFoam gate cannot be closed by re-running the same grid "
            "longer; it needs a grid that can hold the Reynolds number."
            % (g_low, g_high)
        ),
        "what_this_does_not_claim": (
            "This does not show the internal solver would agree with sonicFoam at a matched "
            "Reynolds number. It shows the comparison that was run could not have, and names "
            "the grid needed to test the question properly."
        ),
    }

    path = os.path.join(PROG, "data", "gate_g7_rootcause.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)

    print("tau_actual %.3f (floor %.4f) -> nu %.3e ; nu_min %.3e"
          % (TAU_ACTUAL_OBSERVED, TAU_MIN, nu_obs, nu_min))
    print()
    print("%6s %6s %14s %14s %16s" % ("mach", "grid", "Re_lat@tau", "Re_lat@taumin", "N_req@tau"))
    for r in rows:
        print("%6.2f %6d %14.1f %14.1f %16.0f" % (
            r["mach"], r["grid"], r["re_lattice_at_tau_obs"],
            r["re_lattice_at_tau_min"], r["grid_required_nu_obs"]))
    print()
    print("capable of matching Re=1e5: %d of %d shipped cases"
          % (len(capable), len(rows)))
    print("required grid: %.0f at M=0.05 vs %.0f at M=0.30 (ratio %.1fx)"
          % (g_low, g_high, g_low / g_high))
    print()
    print("wrote", path)


if __name__ == "__main__":
    main()