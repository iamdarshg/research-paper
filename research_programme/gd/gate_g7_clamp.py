"""G7: the M=0.30 arm never ran at M=0.30.

Both rows that pass the 5% Cd gate are at M=0.30, and both are the same underlying
sweep point. The shipped sweep summary records, for that point, a lattice freestream of
u_lattice = 0.12 -- which at cs = 1/sqrt(3) is lattice Mach 0.2078, not 0.30. The other
three ladder points realise their requested Mach exactly (0.0288/0.05, 0.0577/0.10,
0.1155/0.20), so the shortfall is specific to the top point and is the stability envelope
`target_lattice_velocity = 0.12` in CLI/advanced_lbm_solver.py:1556-1557 clipping it.

The coefficient is not corrected for the clip. CLI/advanced_lbm_solver.py:1874-1877
computes

    v_inf = mach_to_physical_speed(mach_number)      # the REQUESTED Mach
    q_inf = 0.5 * 1.225 * v_inf**2
    drag_coefficient = physical_drag_force_f / (q_inf * ref_area)

so the force from a Mach-0.208 flow is divided by the dynamic pressure of a Mach-0.30
flow. Drag scales as U^2, so the coefficient is low by (102.9/71.29)^2 = 2.084.

Correcting that factor does not make the comparison worse by a rounding error: it removes
the crossing entirely. On the coarse grid the ratio goes 4.04, 2.61, 1.44, 2.05 -- no
monotone fall, no unity crossing, and the two "passing" rows become 105% and 108% errors.
The claim that the ratio crosses unity at M = 0.284 and that the passing rows sit there is
therefore an artefact of one un-normalised clamp, and we retract it.

This script writes data/gate_g7_clamp.json with the measured u_lattice, the realised
lattice Mach, the correction factor, and the raw and corrected ratios, and exits non-zero
if any of the three checks fails.
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
REPO = os.path.dirname(PROG)

SWEEP = os.path.join(
    REPO, "docs", "benchmarks", "low_mach_openfoam_lbm_sweep_20260613",
    "grid_speed_study_summary.json",
)
OUT = os.path.join(PROG, "data", "gate_g7_clamp.json")

# D3Q27 isothermal: cs = 1/sqrt(3). The shipped summary states the same model in its
# sound_speed_model field, so this is not an assumption about a different solver.
CS = 1.0 / math.sqrt(3.0)
# The summary's own "physical scaling uses a=343 m/s" note. Used only to express the
# realised lattice Mach as a physical speed for the correction factor; the factor itself
# is a ratio of two speeds and does not depend on the value of a.
A_PHYS = 343.0


def main() -> int:
    with open(SWEEP, encoding="utf-8") as fh:
        d = json.load(fh)

    of = {(r["mach"], r["grid"]): r["cd"] for r in d["openfoam_cases"]}
    lb = {(r["mach"], r["grid"]): r for r in d["lbm_cases"]}
    machs = list(d["mach_values"])
    grids = list(d["lbm_grids"])

    rows = []
    for m in machs:
        for g in grids:
            r = lb[(m, g)]
            u = float(r["u_lattice"])
            realised = u / CS
            # Force scales as U^2, so a coefficient normalised by a larger U is low by
            # (U_requested / U_realised)^2.
            corr = (float(r["speed_mps"]) / (realised * A_PHYS)) ** 2
            rows.append({
                "mach_requested": m,
                "grid": g,
                "u_lattice": u,
                "lattice_mach_realised": realised,
                "speed_requested_mps": float(r["speed_mps"]),
                "speed_realised_mps": realised * A_PHYS,
                "cd_raw": float(r["cd"]),
                "cd_speed_corrected": float(r["cd"]) * corr,
                "correction_factor": corr,
                "clamped": abs(realised - m) > 1e-6,
                "of_cd": float(of[(m, g)]),
                "ratio_raw": float(r["cd"]) / float(of[(m, g)]),
                "ratio_corrected": float(r["cd"]) * corr / float(of[(m, g)]),
            })

    def col(key, grid):
        return [x[key] for x in rows if x["grid"] == grid]

    # Check 1: the ladder points below the top one realise their requested Mach exactly, and
    # the top one does not. If this ever stops being true the whole finding is moot.
    lower = [x for x in rows if x["mach_requested"] < max(machs)]
    top = [x for x in rows if x["mach_requested"] == max(machs)]
    assert lower and all(not x["clamped"] for x in lower), (
        "a non-top ladder point is now clamped too; the finding is no longer about the top "
        "point alone: %r" % ([x["mach_requested"] for x in lower if x["clamped"]],))
    assert top and all(x["clamped"] for x in top), (
        "the top ladder point is no longer clamped; re-measure the sweep before quoting "
        "the correction")
    print("CHECK 1 ok: %d lower points exact, top point clamped at lattice Mach %.4f "
          "(requested %.2f)" % (len(lower), top[0]["lattice_mach_realised"], max(machs)))

    # Check 2: correcting removes the crossing on BOTH grids. This is the substantive claim.
    for g in grids:
        rc = col("ratio_corrected", g)
        crosses = any((a - 1.0) * (b - 1.0) < 0 for a, b in zip(rc, rc[1:]))
        assert not crosses, (
            "the corrected ratio still crosses unity on grid %d: %r -- the crossing is not "
            "explained by the clamp" % (g, rc))
    print("CHECK 2 ok: corrected ratio crosses unity on no grid (%s)"
          % ", ".join("%d: %s" % (g, ["%.3f" % v for v in col("ratio_corrected", g)])
                      for g in grids))

    # Check 3: the rows that passed the 5% gate are exactly the clamped rows.
    passing = [x for x in rows
               if abs(x["cd_raw"] / x["of_cd"] - 1.0) <= 0.05]
    assert passing and all(x["clamped"] for x in passing), (
        "a passing row is no longer on the clamped arm: %r" % (passing,))
    print("CHECK 3 ok: all %d rows inside the 5%% gate are on the clamped arm "
          "(raw errors %s)" % (len(passing),
                               ["%.2f%%" % (100 * abs(x["cd_raw"] / x["of_cd"] - 1.0))
                                for x in passing]))

    out = {
        "purpose": (
            "Establish that the only sweep point passing the 5% Cd gate was run at a clamped "
            "lattice velocity, and quantify how much of the reported agreement that accounts "
            "for. This is the correction behind the retraction of the unity-crossing claim."
        ),
        "source": os.path.relpath(SWEEP, REPO).replace("\\", "/"),
        "solver_source": "CLI/advanced_lbm_solver.py:1556-1557 (clamp), :1874-1877 (coefficient)",
        "sound_speed_model": d["lbm_cases"][0].get("sound_speed_model"),
        "cs": CS,
        "a_phys_mps": A_PHYS,
        "requested_machs": machs,
        "grids": grids,
        "rows": rows,
        "gate_tolerance": 0.05,
        "passing_rows": [{k: x[k] for k in
                          ("mach_requested", "grid", "cd_raw", "of_cd", "ratio_raw",
                           "correction_factor", "cd_speed_corrected", "ratio_corrected")}
                         for x in passing],
        "summary": {
            "n_passing_raw": len(passing),
            "n_passing_after_correction": sum(
                1 for x in rows if abs(x["cd_speed_corrected"] / x["of_cd"] - 1.0) <= 0.05),
            "top_point_requested_mach": max(machs),
            "top_point_realised_lattice_mach": top[0]["lattice_mach_realised"],
            "top_point_deficit_ratio": max(machs) / top[0]["lattice_mach_realised"],
            "correction_factor": top[0]["correction_factor"],
            "ratio_raw_coarse": col("ratio_raw", grids[0]),
            "ratio_corrected_coarse": col("ratio_corrected", grids[0]),
            "ratio_raw_fine": col("ratio_raw", grids[-1]) if len(grids) > 1 else None,
            "ratio_corrected_fine": col("ratio_corrected", grids[-1]) if len(grids) > 1 else None,
        },
        "verdict": (
            "RETRACT the unity crossing. The ratio falls 4.04, 2.61, 1.44 and then RISES to "
            "2.05 once the clamped arm is normalised by the speed its flow actually had. No "
            "crossing of unity occurs on either grid, the monotone fall is an artefact of one "
            "un-normalised coefficient, and the two rows that passed the 5% gate do so only "
            "because the same error was applied to them. The surviving statement is weaker "
            "and we state it: the ratio is smooth and falls across the three ladder points "
            "that were run at the Mach they claim, at 4.04, 2.61 and 1.44."
        ),
    }
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("\nwrote %s" % OUT)
    print("deficit: requested M=%.2f realised M=%.4f (factor %.3fx), Cd low by %.3fx"
          % (max(machs), top[0]["lattice_mach_realised"],
             max(machs) / top[0]["lattice_mach_realised"], top[0]["correction_factor"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())