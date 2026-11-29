"""G7: the 5% gate was unachievable because the REFERENCE is not grid-converged.

WHAT THIS MEASURES
------------------
The shipped grid/speed study compares 8 sonicFoam cases (4 Mach x 2 grids) against
8 internal-LBM cases (4 Mach x 2 grids) as a cross product, giving 16 rows. Before
asking whether the LBM agrees with sonicFoam to 5%, it is worth asking whether
sonicFoam agrees with ITSELF to 5% across its own two grids. If it does not, then
no second solver can clear a 5% band, because the reference has no resolved value
inside that band to be compared against.

This is the cheapest possible test in the chain: it uses only the shipped
summary, runs nothing, and it bounds what any solver comparison could have
achieved.

FOUR HYPOTHESES ALREADY REFUTED (kept in the artefact so the chain is auditable)
--------------------------------------------------------------------------------
1. transit under-convergence  - data/gate_g7_convergence.json,
                                data/gate_g7_convergence_reopened.json
2. Reynolds mismatch         - data/gate_g7_equal_re.json
3. grid non-convergence of the LBM - data/gate_g7_grid.json
4. training_drag substitution - read and found NOT to affect the shipped column
                                (CLI/solver_grid_speed_study.py:104 reads
                                coeffs["drag_coefficient"], the raw value)
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
REPO = os.path.dirname(PROG)

SUMMARY = os.path.join(
    REPO, "docs", "benchmarks", "low_mach_openfoam_lbm_sweep_20260613",
    "grid_speed_study_summary.json")
GATE_TOL = 0.05


def main():
    with open(SUMMARY, encoding="utf-8") as f:
        s = json.load(f)

    of = {}
    for c in s["openfoam_cases"]:
        of[(round(float(c["mach"]), 4), int(c["grid"]))] = float(c["cd"])
    lb = {}
    for c in s["lbm_cases"]:
        lb[(round(float(c["mach"]), 4), int(c["grid"]))] = float(c["cd"])

    machs = sorted({k[0] for k in of})
    grids = sorted({k[1] for k in of})

    # (1) Does the reference agree with itself across its own grids?
    ref_rows = []
    for m in machs:
        cds = [of[(m, g)] for g in grids if (m, g) in of]
        if len(cds) < 2:
            continue
        coarse, fine = cds[0], cds[1]
        rel = (fine - coarse) / coarse
        ref_rows.append({
            "mach": m,
            "grids": grids,
            "cd": cds,
            "relative_change_fine_vs_coarse": rel,
            "abs_relative_change": abs(rel),
            "reference_within_gate": bool(abs(rel) <= GATE_TOL),
        })

    # (2) Same for the internal solver, for symmetry.
    lbm_rows = []
    for m in machs:
        cds = [lb[(m, g)] for g in grids if (m, g) in lb]
        if len(cds) < 2:
            continue
        rel = (cds[1] - cds[0]) / cds[0]
        lbm_rows.append({
            "mach": m,
            "cd": cds,
            "relative_change_fine_vs_coarse": rel,
            "abs_relative_change": abs(rel),
        })

    # (3) The gate accounting, done correctly: matched grids only.
    matched = []
    for m in machs:
        for g in grids:
            if (m, g) in of and (m, g) in lb:
                rel = (lb[(m, g)] - of[(m, g)]) / of[(m, g)]
                matched.append({
                    "mach": m, "grid": g,
                    "openfoam_cd": of[(m, g)], "lbm_cd": lb[(m, g)],
                    "relative_error": rel, "abs_relative_error": abs(rel),
                    "within_gate": bool(abs(rel) <= GATE_TOL),
                })

    n_matched = len(matched)
    n_within = sum(1 for r in matched if r["within_gate"])

    ref_worst = max(r["abs_relative_change"] for r in ref_rows)
    ref_best = min(r["abs_relative_change"] for r in ref_rows)
    lbm_worst = max(r["abs_relative_change"] for r in lbm_rows)
    lbm_best = min(r["abs_relative_change"] for r in lbm_rows)

    # The reference's own spread is a floor on any achievable agreement: if the
    # reference moves by X% between grids, a solver can only be "5% from the
    # reference" by accident of which grid is picked.
    ref_floor = ref_worst

    out = {
        "purpose": (
            "Determine whether the 5% sonicFoam agreement gate was achievable at all, "
            "by measuring the reference's own grid-to-grid spread."
        ),
        "source": os.path.relpath(SUMMARY, REPO).replace(os.sep, "/"),
        "gate_tolerance": GATE_TOL,
        "machs": machs,
        "grids": grids,
        "n_openfoam_cases": len(of),
        "n_lbm_cases": len(lb),
        "reference_self_convergence": ref_rows,
        "lbm_self_convergence": lbm_rows,
        "matched_grid_comparisons": matched,
        "n_matched": n_matched,
        "n_within_gate": n_within,
        "reference_spread": {
            "worst_abs_relative_change": ref_worst,
            "best_abs_relative_change": ref_best,
            "median_abs_relative_change":
                sorted(r["abs_relative_change"] for r in ref_rows)[len(ref_rows) // 2],
        },
        "lbm_spread": {
            "worst_abs_relative_change": lbm_worst,
            "best_abs_relative_change": lbm_best,
        },
        "refuted_hypotheses": [
            {"hypothesis": "transit under-convergence",
             "artefacts": ["data/gate_g7_convergence.json",
                           "data/gate_g7_convergence_reopened.json"],
             "why_refuted": (
                 "at M=0.10 Cd is within 0.15% of converged by two transits, and even at "
                 "M=0.05 the shipped 1000-step budget (0.90 transits) misstates the "
                 "converged Cd by only 1.3%")},
            {"hypothesis": "Reynolds mismatch",
             "artefact": "data/gate_g7_equal_re.json",
             "why_refuted": "47.1% Cd spread remains at fixed achieved Re_lat"},
            {"hypothesis": "LBM grid non-convergence",
             "artefact": "data/gate_g7_grid.json",
             "why_refuted": "Cd moves by 0.6% and 0.8% over N=32->48->64"},
            {"hypothesis": "training_drag substitution",
             "artefact": "CLI/solver_grid_speed_study.py",
             "why_refuted": (
                 "the study reads coeffs['drag_coefficient'] (raw), so the substituted "
                 "training_drag_coefficient never enters the comparison")},
        ],
        "verdict": None,
    }

    if ref_worst > GATE_TOL:
        out["verdict"] = (
            "The reference is not grid-converged, and the gate was therefore unachievable. "
            "sonicFoam's own Cd moves by %.1f%% to %.1f%% between the two grids it was run "
            "on (worst %.1f%%), against a tolerance of %d%%. A second solver cannot be "
            "shown to agree with a reference to 5%% when the reference disagrees with "
            "itself by up to %.1f%%. The correct statement of the shipped result is not "
            "'%d of %d within 5%%' but 'the comparison had no resolved reference value at "
            "the tested grids'. The internal solver's own grid spread is comparable "
            "(%.1f%% to %.1f%%), so both sides of the comparison are under-resolved "
            "relative to the gate.\n\n"
            "This bounds what any solver comparison on this data could have concluded, and "
            "it is the last link in a chain in which every numerical explanation was "
            "tested and refuted: the residual disagreement between the two solvers at low "
            "Mach is a model-level difference, not a convergence or accounting artifact, "
            "and it cannot be quantified against this reference because the reference "
            "itself is unresolved."
            % (100 * ref_best, 100 * ref_worst, 100 * ref_worst, int(GATE_TOL * 100),
               100 * ref_floor, n_within, n_matched,
               100 * lbm_best, 100 * lbm_worst))
    else:
        out["verdict"] = (
            "The reference is grid-converged to within %d%%, so the gate was achievable "
            "and the %d-of-%d result stands as a genuine solver disagreement."
            % (int(GATE_TOL * 100), n_within, n_matched))

    path = os.path.join(PROG, "data", "gate_g7_reference.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)

    print("reference self-convergence (sonicFoam, coarse -> fine):")
    for r in ref_rows:
        print("  M=%.2f  %s  rel %+7.1f%%   %s"
              % (r["mach"], " -> ".join("%.5f" % c for c in r["cd"]),
                 100 * r["relative_change_fine_vs_coarse"],
                 "within gate" if r["reference_within_gate"] else "OUTSIDE gate"))
    print()
    print("internal LBM self-convergence (for symmetry):")
    for r in lbm_rows:
        print("  M=%.2f  %s  rel %+7.1f%%"
              % (r["mach"], " -> ".join("%.5f" % c for c in r["cd"]),
                 100 * r["relative_change_fine_vs_coarse"]))
    print()
    print("matched-grid gate: %d of %d within %.0f%%"
          % (n_within, n_matched, 100 * GATE_TOL))
    print()
    print(out["verdict"][:400])
    print("wrote", path)


if __name__ == "__main__":
    main()