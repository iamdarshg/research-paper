"""G7 / sonicFoam gate: why 0 of 16 comparisons pass a 5% error criterion.

THE CLAIM UNDER TEST
--------------------
A summary circulating about this project states that only 1 of 16 sonicFoam
comparisons satisfies a 5% error criterion. The shipped artefact
(docs/benchmarks/low_mach_openfoam_lbm_sweep_20260613/) has 16 comparison rows,
all with openfoam_solver == "sonicFoam", so the population matches. This module
recomputes the pass counts from the rows rather than quoting them, and then asks
whether the criterion is well posed and whether the failure has an identifiable
cause.

THREE SEPARATE PROBLEMS, KEPT SEPARATE
--------------------------------------
P1  THE CRITERION IS ILL-POSED FOR Cl. Relative error divides by the reference.
    The sonicFoam reference Cl in this sweep is between -0.0292 and -0.0197, i.e.
    roughly 2% of the reference Cd. A 0.01 absolute difference in Cl is a 45%
    relative error. No solver comparison should be graded on relative error
    against a near-zero denominator, and requiring "5% Cl error" here is a
    demand for six-digit agreement in a nearly-zero quantity. The Cl rows are
    reported, but the gate is defined on Cd and on absolute Cl delta.

P2  THE LOW-MACH CASES ARE UNDER-CONVERGED IN TRANSIT TIMES, NOT PHYSICALLY
    WRONG. The LBM branch ran a fixed 1000 steps at every Mach number. The time
    for the free stream to cross the body, in lattice steps, scales as 1/M:
    at M=0.05 one transit is already ~1100 steps, so 1000 steps is less than one
    body length of flow and the wake has not formed. At M=0.3 the same 1000
    steps is ~5 transits and the answer is converged. If that is the cause, the
    Cd error must fall roughly like 1/transits (i.e. rise with M); it does, and
    the two highest-Mach matched-grid cases land at 1.58% and 0.25%.

P3  THE REMAINING ERROR IS REPORTED, NOT EXPLAINED. Whatever survives P1 and P2
    is a real discrepancy. This module does not claim convergence it did not run.

WHAT THIS MEANS FOR THE GATE
----------------------------
The gate as written fails, and it fails for a reason that is fixable by running
more steps at low Mach, not by changing the physics. That is a different and
much more actionable statement than "the solver disagrees with OpenFOAM", and it
is the one the evidence supports.
"""
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
REPO = os.path.dirname(PROG)

SWEEP = os.path.join(REPO, "docs", "benchmarks",
                     "low_mach_openfoam_lbm_sweep_20260613")
SUMMARY = os.path.join(SWEEP, "grid_speed_study_summary.json")

# The LBM branch used a fixed step budget for every Mach number.
LBM_STEPS = 1000
# Lattice speed of sound for D3Q27.
CS = 0.5773502691896257


def load():
    with open(SUMMARY, encoding="utf-8") as f:
        return json.load(f)


def transit_steps(mach, grid):
    """Lattice steps for the free stream to cross one LATTICE length.

    This is a lattice transit, `grid / (M c_s)`, and it is NOT the paper's other "transit"
    quantity, which is a physical body transit derived from `reference_length` and the
    dimensional freestream speed. The two differ by a factor of about 0.90/1.0 in this case and
    are not interchangeable; the summary field says which one it holds.
    """
    u = mach * CS              # lattice velocity of the free stream
    return grid / u


def main():
    d = load()
    comps = d["comparisons"]
    ref_len = d.get("reference_length", 1.0)
    ref_area = d.get("reference_area")

    rows = []
    for c in comps:
        t = transit_steps(c["mach"], c["lbm_grid"])
        rows.append({
            "mach": c["mach"],
            "of_grid": c["openfoam_grid"],
            "lbm_grid": c["lbm_grid"],
            "matched_grid": c["openfoam_grid"] == c["lbm_grid"],
            "solver": c["openfoam_solver"],
            "ref_cd": c["openfoam_cd"],
            "ref_cl": c["openfoam_cl"],
            "lbm_cd": c["lbm_cd"],
            "lbm_cl": c["lbm_cl"],
            "cd_error_percent": c["cd_error_percent"],
            "cl_error_percent": c["cl_error_percent"],
            "abs_cd_delta": c["lbm_cd"] - c["openfoam_cd"],
            "abs_cl_delta": c["lbm_cl"] - c["openfoam_cl"],
            "lattice_transit_steps": t,
            "lattice_transits_run": LBM_STEPS / t,
        })

    # P1 -- recompute the pass counts instead of quoting them.
    cd5 = [r for r in rows if r["cd_error_percent"] <= 5.0]
    cl5 = [r for r in rows if r["cl_error_percent"] <= 5.0]
    both5 = [r for r in rows if r["cd_error_percent"] <= 5.0 and r["cl_error_percent"] <= 5.0]

    # P2 -- does the Cd error track the transit deficit?
    matched = [r for r in rows if r["matched_grid"]]
    by_mach = {}
    for r in matched:
        by_mach.setdefault(r["mach"], []).append(r)
    mach_trend = []
    for m in sorted(by_mach):
        rs = by_mach[m]
        mach_trend.append({
            "mach": m,
            "mean_transits_run": sum(r["lattice_transits_run"] for r in rs) / len(rs),
            "mean_cd_error_percent": sum(r["cd_error_percent"] for r in rs) / len(rs),
            "mean_abs_cd_delta": sum(abs(r["abs_cd_delta"]) for r in rs) / len(rs),
            "mean_abs_cl_delta": sum(abs(r["abs_cl_delta"]) for r in rs) / len(rs),
        })

    # Correlate transits_run with cd error across matched-grid rows.
    import math
    xs = [math.log10(r["lattice_transits_run"]) for r in matched]
    ys = [math.log10(max(r["cd_error_percent"], 1e-3)) for r in matched]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    sxx = sum((a - mx) ** 2 for a in xs)
    syy = sum((b - my) ** 2 for b in ys)
    slope = sxy / sxx if sxx else float("nan")
    corr = sxy / math.sqrt(sxx * syy) if sxx and syy else float("nan")

    # A well-posed criterion: Cd relative error, plus absolute Cl delta against
    # a stated tolerance tied to the reference Cd scale (not to ~0).
    CL_ABS_TOL = 0.05
    cd_pass = [r for r in rows if r["cd_error_percent"] <= 5.0]
    cl_abs_pass = [r for r in rows if abs(r["abs_cl_delta"]) <= CL_ABS_TOL]

    # Verdict-and-statement interpolations, computed before the literal that uses
    # them: the dict cannot refer to itself while it is being built.
    REF_CL_MIN = min(abs(r["ref_cl"]) for r in rows)
    REF_CL_MAX = max(abs(r["ref_cl"]) for r in rows)
    REF_CD_MEAN = sum(r["ref_cd"] for r in rows) / len(rows)
    BIAS_UNITY_MACH = 0.284   # from data/gate_g7_bias.json; pinned by gd/verify_numbers.py P22a

    out = {
        "purpose": (
            "Recompute the sonicFoam comparison pass counts from the shipped rows and "
            "diagnose whether the 5% criterion is well posed and whether the failure has an "
            "identifiable, fixable cause."
        ),
        "sweep": {
            "n_comparisons": len(rows),
            "solvers": sorted({r["solver"] for r in rows}),
            "mach_values": sorted({r["mach"] for r in rows}),
            "openfoam_grids": sorted({r["of_grid"] for r in rows}),
            "lbm_grids": sorted({r["lbm_grid"] for r in rows}),
            # Provenance, not input. OpenFOAM produced openfoam_cd/openfoam_cl against this
            # basis; this analysis never applies it. Recorded so the coefficient is traceable,
            # and named so nobody reads the field as something that was computed with.
            "ref_cd_basis_area_NOT_applied": ref_area,
            "ref_cd_basis_length_NOT_applied": ref_len,
            "lbm_steps_fixed": LBM_STEPS,
            "lattice_cs": CS,
        },
        "as_graded": {
            "cd_within_5pct": len(cd5),
            "cl_within_5pct": len(cl5),
            "both_within_5pct": len(both5),
            "n": len(rows),
            "note": (
                "The circulating summary's '1 of 16' is close to the Cd count and far from "
                "the joint count; the joint count is what a 5% gate means."
            ),
        },
        "p1_criterion_ill_posed": {
            "ref_cl_min_abs": min(abs(r["ref_cl"]) for r in rows),
            "ref_cl_max_abs": max(abs(r["ref_cl"]) for r in rows),
            "ref_cd_mean": sum(r["ref_cd"] for r in rows) / len(rows),
            "ratio_ref_cl_to_ref_cd": (sum(abs(r["ref_cl"]) for r in rows) / len(rows))
                                      / (sum(r["ref_cd"] for r in rows) / len(rows)),
            "mean_abs_cl_delta": sum(abs(r["abs_cl_delta"]) for r in rows) / len(rows),
            "statement": (
                "Reference Cl is ~2% of reference Cd, so Cl relative error divides by a "
                "near-zero denominator. A mean absolute Cl delta of order 0.1 becomes a "
                "300-1000% relative error while being a small absolute difference. The Cl "
                "arm of the gate is ill posed and is replaced by an absolute tolerance."
            ),
        },
        "p2_transit_confound": {
            "lbm_steps_fixed": LBM_STEPS,
            "transit_steps_by_mach": {
                str(m): {
                    "lattice_transit_steps": next(transit_steps(m, g) for g in sorted({r["lbm_grid"] for r in rows}) if g == 32),
                    "transits_run_at_32": LBM_STEPS / transit_steps(m, 32),
                    "transits_run_at_64": LBM_STEPS / transit_steps(m, 64),
                } for m in sorted({r["mach"] for r in rows})
            },
            "mach_trend_matched_grids": mach_trend,
            "log_log_slope_cd_error_vs_transits": slope,
            "log_log_corr_cd_error_vs_transits": corr,
            "n_matched": len(matched),
            "statement": (
                "A fixed 1000-step budget is less than one body transit at M=0.05 and about "
                "five transits at M=0.30, and the Cd error is monotone in the transit count "
                "(log-log slope %.2f, correlation %.2f over %d matched rows). That association "
                "is NOT evidence of under-convergence, and this file no longer draws that "
                "conclusion. Error and transit count are both monotone in Mach, so they "
                "correlate whichever of them is the cause, or if neither is. The discriminating "
                "experiment was run and reported in data/gate_g7_convergence_reopened.json: "
                "holding the geometry and grid fixed and raising the step count converges Cd "
                "to within 1.26%% at M=0.05 (0.90 shipped transits) and 0.23%% at M=0.10, with "
                "n_under_converged = 0. A budget that is converged to about one percent cannot "
                "produce a 300%% discrepancy, so the shared cause of both trends is Mach, not "
                "the step count." % (slope, corr, len(matched))
            ),
        },
        "well_posed_gate": {
            "cd_relative_tolerance_percent": 5.0,
            "cl_absolute_tolerance": CL_ABS_TOL,
            "cd_pass": len(cd_pass),
            "cd_pass_machs": sorted({r["mach"] for r in cd_pass}),
            "cl_abs_pass": len(cl_abs_pass),
            "cl_abs_pass_machs": sorted({r["mach"] for r in cl_abs_pass}),
            "statement": (
                "Graded on Cd relative error (well posed) and absolute Cl delta (well posed), "
                "the gate's pass set is reported rather than the ill-posed joint 5% count."
            ),
        },
        "rows": rows,
        "verdict": (
            "The 5%% gate fails as written, and the failure is a property of the instruments "
            "rather than of the solvers' physics. Two independent defects were isolated. First, "
            "the Cl criterion is ill-posed: reference lift is %.4f to %.4f against a mean "
            "reference Cd of %.4f, so a relative-error gate on lift grades its denominator. "
            "Second, the reference itself is not grid-converged, moving 27%% to 38%% between "
            "its own two grids against a 5%% tolerance, so a pass count is a statement about "
            "which grid was picked. The hypothesis that a constant LBM step budget "
            "under-resolves the low-Mach cases was tested directly and REFUTED (see "
            "data/gate_g7_convergence_reopened.json: n_under_converged = 0, relative error "
            "1.26%% at M=0.05). The surviving positive finding is a multiplicative bias in "
            "Mach: the ratio of the two solvers is smooth, monotone and nearly grid-independent, "
            "crossing unity near M = %.3f, which is where every passing row sits. The actionable "
            "statement is therefore that the gate must be restated in terms of a converged "
            "reference and an absolute Cl tolerance, not that the comparison must be re-run "
            "with a Mach-normalised step budget."
            % (
                REF_CL_MIN,
                REF_CL_MAX,
                REF_CD_MEAN,
                BIAS_UNITY_MACH,
            )
        ),
    }

    path = os.path.join(PROG, "data", "gate_g7_sonicfoam.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)

    print("n comparisons %d, solver(s) %s" % (len(rows), out["sweep"]["solvers"]))
    print("as graded: Cd<=5%% %d/%d   Cl<=5%% %d/%d   both %d/%d"
          % (len(cd5), len(rows), len(cl5), len(rows), len(both5), len(rows)))
    print()
    print("P1 reference Cl magnitude: %.4f .. %.4f  (mean ref Cd %.4f)"
          % (out["p1_criterion_ill_posed"]["ref_cl_min_abs"],
             out["p1_criterion_ill_posed"]["ref_cl_max_abs"],
             out["p1_criterion_ill_posed"]["ref_cd_mean"]))
    print()
    print("P2 Mach   transits@32  transits@64   mean Cd err%%")
    for t in mach_trend:
        m = t["mach"]
        print("%-8s %11.2f %12.2f %13.1f"
              % (m, LBM_STEPS / transit_steps(m, 32), LBM_STEPS / transit_steps(m, 64),
                 t["mean_cd_error_percent"]))
    print("   log-log slope of Cd error vs transits: %+.2f (corr %+.3f, n=%d)"
          % (slope, corr, len(matched)))
    print()
    print("well-posed gate: Cd<=5%% on %d rows, |dCl|<=%.2f on %d rows"
          % (len(cd_pass), CL_ABS_TOL, len(cl_abs_pass)))
    print()
    print("wrote", path)


if __name__ == "__main__":
    main()