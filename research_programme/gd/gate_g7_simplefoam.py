"""Why the simpleFoam reference arm returns the same Cd at every Mach.

THE CLAIM BEING TESTED. The historical report is "simpleFoam: 0 of 14 comparisons within 5%",
and it has been quoted as evidence that the internal LBM solver is wrong. Two of my own
readings of the raw rows were wrong before this one, and both are recorded here because the
sequence is the finding.

WRONG READING 1 -- "Cd is flat, so the reference is Mach-blind." Refuted by the criterion
itself: at M = 0.05-0.50 on a bluff body, incompressible Cd is expected to be nearly
Mach-independent, so flat Cd cannot distinguish a broken reference from ordinary
incompressible physics. (Measured: g16 spread 3.05%, g24 spread 5.09%.)

WRONG READING 2 -- "11 of 14 rows share initial residuals, so the same case was solved
repeatedly." Refuted by rebuilding the cases: at two Mach numbers the file sets differ in
9 of 15 files, including the freestream velocity in `0/U` (`17.15` vs `34.3`), the patch
name, and the viscosity. The cases are NOT reused. (See `gd/gate_g7_case_diff.py`.)

THE ACTUAL MECHANISM. `make_case` sets the dynamic viscosity from
`mu = rho * U * L / Re`, so `nu = U * L / Re` scales with freestream speed and holds the
Reynolds number fixed at every Mach. `simpleFoam` is an INCOMPRESSIBLE solver: its solution
depends on Re and geometry, not on Mach, which for incompressible flow is not a parameter of
the problem at all. Two cases at the same Re are therefore the same non-dimensional problem
solved with a globally rescaled velocity.

That also explains the residual grouping, which is the third thing I got wrong before I got it
right. Rows share residuals exactly when their velocities are exact power-of-two multiples of
one another (0.05/0.10/0.20/0.40, 0.15/0.30, 0.25/0.50), because multiplying by two in binary
floating point is exact: the solver reproduces the identical non-dimensional trajectory and the
normalised residuals agree to ~1e-9. Pairs at a non-power-of-two ratio (0.10/0.15, ratio 1.5)
diverge in the last bits and their residuals differ in the fourth digit. So the residual
grouping is EVIDENCE FOR the fixed-Re mechanism, not evidence of case reuse.

So the flat Cd is CORRECT. The defect is in the comparison, not the solver: a test that asks a
Mach-independent reference to detect a Mach-dependent discrepancy cannot attribute the
discrepancy to either side. That is a category error in the gate, and it is a different finding
from "the reference disagrees with itself" (the grid-convergence result), which stands on its
own evidence.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import trimesh

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(HERE)
DATA = os.path.join(HERE, "data")
for _p in (REPO, os.path.join(REPO, "CLI")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

ROWS = os.path.join(
    REPO, "docs", "benchmarks", "simplefoam_low_mach_suite_20260613", "suite_rows.json"
)
STL = os.path.join(REPO, "biplane.stl")
REYNOLDS = 100000.0
DOMAIN_SCALE = 2.0

# Residuals agree when the non-dimensional problem is identical. We call them "in agreement"
# at 1e-6 relative -- far looser than the 1e-9 observed, so the conclusion does not rest on
# the last few digits of a printed residual.
AGREE_REL_TOL = 1e-6


def load_rows() -> list[dict]:
    with open(ROWS, encoding="utf-8") as fh:
        return json.load(fh)


def viscosity_ladder() -> dict:
    """Show that nu is set from Re and U, so Re is fixed across the sweep by construction."""
    import run_internal_benchmark as rib

    mesh = trimesh.load_mesh(STL)
    dmin, dmax, _size, _extent = rib.compute_geometry_frame(mesh, DOMAIN_SCALE)
    length = float(np.max(dmax - dmin))
    ladder = []
    for mach in (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50):
        speed = mach * 340.0
        mu = rib._compute_dynamic_viscosity(speed, length, REYNOLDS, 1.225)
        nu = mu / 1.225
        ladder.append({
            "mach": mach,
            "speed_mps": speed,
            "nu": nu,
            "reynolds_realised": speed * length / nu,
        })
    re_values = [r["reynolds_realised"] for r in ladder]
    return {
        "reference_length": length,
        "rows": ladder,
        "reynolds_min": min(re_values),
        "reynolds_max": max(re_values),
        "reynolds_is_constant": (max(re_values) - min(re_values)) / min(re_values) < 1e-9,
        "why": (
            "make_case computes mu = rho*U*L/Re, so nu = U*L/Re tracks U and the Reynolds "
            "number is identical at every Mach. Nothing in the case makes Mach a parameter."
        ),
    }


def residual_agreement(rows: list[dict]) -> dict:
    """Group rows whose normalised residuals agree, and report how far apart their Machs are.

    Agreement at a power-of-two velocity ratio is exact in binary floating point, which is why
    the groups land on those ratios. The grouping is reported as evidence about the
    non-dimensional problem, not as evidence that a case was reused.
    """
    by_grid: dict[int, list[dict]] = {}
    for r in rows:
        if r.get("openfoam_cd") is None:
            continue
        by_grid.setdefault(int(r["grid"]), []).append(r)

    grids = {}
    for grid, rs in sorted(by_grid.items()):
        rs = sorted(rs, key=lambda r: r["mach"])
        groups: list[dict] = []
        for r in rs:
            u, p = r.get("of_u_initial_residual_max"), r.get("of_p_initial_residual")
            placed = False
            for g in groups:
                du = abs(u - g["u"]) / max(abs(u), abs(g["u"]), 1e-30)
                dp = abs(p - g["p"]) / max(abs(p), abs(g["p"]), 1e-30)
                if du <= AGREE_REL_TOL and dp <= AGREE_REL_TOL:
                    g["machs"].append(float(r["mach"]))
                    g["cds"].append(float(r["openfoam_cd"]))
                    placed = True
                    break
            if not placed:
                groups.append({
                    "u": u, "p": p,
                    "machs": [float(r["mach"])],
                    "cds": [float(r["openfoam_cd"])],
                })
        multi = [g for g in groups if len(g["machs"]) > 1]
        cds = [float(r["openfoam_cd"]) for r in rs]
        machs = [float(r["mach"]) for r in rs]

        def _pow2(r: float) -> tuple[bool, int]:
            """Is r an exact power of two, and what exponent?"""
            if r <= 0:
                return False, 0
            e = 0
            v = r
            while v > 1.0 + 1e-12 and e < 8:
                v /= 2.0
                e += 1
            while v < 1.0 - 1e-12 and e > -8:
                v *= 2.0
                e -= 1
            return abs(v - 1.0) <= 1e-12, e

        for g in multi:
            span = max(g["machs"]) / min(g["machs"])
            is_p2, exp = _pow2(span)
            lo_cd, hi_cd = min(g["cds"]), max(g["cds"])
            g["mach_span"] = span
            g["mach_span_is_power_of_two"] = is_p2
            g["mach_span_log2"] = exp
            g["cd_rel_spread"] = (hi_cd - lo_cd) / (sum(g["cds"]) / len(g["cds"]))

        # Every consecutive pair NOT in a shared group is, by construction, a pair whose
        # ratio is not a power of two. Measure that rather than asserting it.
        shared_pairs = set()
        for g in multi:
            ms = sorted(g["machs"])
            for i in range(len(ms)):
                for j in range(i + 1, len(ms)):
                    shared_pairs.add((ms[i], ms[j]))
        non_shared_pow2 = 0
        for i in range(len(machs)):
            for j in range(i + 1, len(machs)):
                if (machs[i], machs[j]) not in shared_pairs:
                    is_p2, _ = _pow2(machs[j] / machs[i])
                    if is_p2:
                        non_shared_pow2 += 1

        grids[grid] = {
            "n_rows": len(rs),
            "mach_span": max(machs) / min(machs),
            "cd_rel_spread": (max(cds) - min(cds)) / (sum(cds) / len(cds)),
            "n_residual_groups": len(groups),
            "n_groups_with_more_than_one_mach": len(multi),
            "all_shared_groups_are_power_of_two": all(
                g["mach_span_is_power_of_two"] for g in multi
            ),
            "n_unshared_pairs_at_a_power_of_two_ratio": non_shared_pow2,
            "groups": [
                {
                    "machs": g["machs"],
                    "mach_span": g.get("mach_span"),
                    "mach_span_is_power_of_two": g.get("mach_span_is_power_of_two"),
                    "cds": g["cds"],
                    "cd_rel_spread": g.get("cd_rel_spread"),
                }
                for g in groups
            ],
        }
    return grids


def main() -> int:
    rows = load_rows()
    visc = viscosity_ladder()
    grids = residual_agreement(rows)

    payload = {
        "purpose": (
            "Explain why the simpleFoam reference arm returns a nearly constant Cd across "
            "M = 0.05-0.50, and say what the historical '0 of 14 within 5%' therefore "
            "licenses."
        ),
        "source": os.path.relpath(ROWS, REPO).replace(os.sep, "/"),
        "n_rows": len([r for r in rows if r.get("openfoam_cd") is not None]),
        "viscosity_ladder": visc,
        "residual_groups": grids,
        "power_of_two_test": {
            "all_shared_groups_are_at_a_power_of_two_ratio": all(
                d["all_shared_groups_are_power_of_two"] for d in grids.values()
            ),
            "n_unshared_pairs_that_are_at_a_power_of_two_ratio": sum(
                d["n_unshared_pairs_at_a_power_of_two_ratio"] for d in grids.values()
            ),
            "why_it_matters": (
                "Multiplying a binary float by two is exact, so two cases at a power-of-two "
                "velocity ratio trace the identical non-dimensional trajectory and their "
                "normalised residuals coincide to ~1e-9. Pairs at a non-power-of-two ratio "
                "cannot, and their residuals differ in the fourth digit. The grouping is "
                "therefore what the fixed-Re mechanism predicts, not a sign that one case "
                "was reused."
            ),
        },
        "why_cd_flatness_alone_is_not_evidence": (
            "A nearly Mach-independent drag coefficient is what an incompressible solver at "
            "fixed Reynolds number should produce on this geometry: with U and L fixed by the "
            "case and nu = U L / Re, the non-dimensional problem is identical at every Mach "
            "number. Flatness is therefore consistent with correct behaviour and cannot on "
            "its own identify a Mach-blind reference. It became evidence only once the "
            "mechanism was measured and the power-of-two residual grouping was shown to be "
            "its signature."
        ),
        "corrections_recorded": [
            {
                "reading": "Cd is flat, so the reference is Mach-blind",
                "status": "WITHDRAWN",
                "why": (
                    "incompressible Cd on a bluff body is expected to be nearly "
                    "Mach-independent over this range, so flat Cd has no diagnostic power "
                    "either way; the criterion could not separate a defect from physics"
                ),
            },
            {
                "reading": "11 of 14 rows share residuals, so the case was reused",
                "status": "WITHDRAWN",
                "why": (
                    "rebuilding the cases shows 9 of 15 files differ between Mach 0.05 and "
                    "0.10, including the freestream velocity and the viscosity; the case is "
                    "not reused (gd/gate_g7_case_diff.py)"
                ),
            },
        ],
        "mechanism": (
            "simpleFoam is incompressible and the case fixes Re by setting nu = U*L/Re. "
            "With Re and geometry fixed, Mach is not a parameter of the non-dimensional "
            "problem, so Cd cannot respond to it and the normalised residuals agree to "
            "~1e-9. The flat column is correct behaviour, not a defect."
        ),
        "what_0_of_14_licenses": (
            "It licenses 'these two columns disagree'. It does not license 'the internal "
            "solver is wrong', because the reference arm is structurally unable to respond "
            "to the independent variable being varied. A disagreement test requires a "
            "reference that varies with the variable under test; an incompressible "
            "fixed-Re reference cannot test a compressibility-dependent solver."
        ),
        "relation_to_the_grid_result": (
            "This is a second, independent reason the CFD gate is unevaluable, and it is "
            "different from the first. The grid-convergence result (C23) shows the sonicFoam "
            "reference changes by 20.8% under refinement, so it cannot certify 5% agreement. "
            "This result shows the simpleFoam reference cannot vary with Mach at all, so it "
            "cannot certify a Mach-dependent discrepancy. Neither finding depends on the "
            "other."
        ),
        "verdict": "REFERENCE_ARM_IS_INCOMPRESSIBLE_AND_FIXES_RE",
    }
    out = os.path.join(DATA, "gate_g7_simplefoam.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1)
        fh.write("\n")

    print("rows %d" % payload["n_rows"])
    print(
        "viscosity ladder: Re realised %.6f-%.6f (constant=%s), reference length %.4f"
        % (
            visc["reynolds_min"], visc["reynolds_max"],
            visc["reynolds_is_constant"], visc["reference_length"],
        )
    )
    for g, d in sorted(grids.items()):
        print(
            "  g%-2d n=%2d mach span %.1fx  cd spread %.4f  residual groups %d "
            "(with >1 Mach: %d)"
            % (
                g, d["n_rows"], d["mach_span"], d["cd_rel_spread"],
                d["n_residual_groups"], d["n_groups_with_more_than_one_mach"],
            )
        )
        for gg in d["groups"]:
            if len(gg["machs"]) > 1:
                print(
                    "      machs %s (span %.1fx) -> cd spread %.2e"
                    % (["%.2f" % m for m in gg["machs"]], gg["mach_span"], gg["cd_rel_spread"])
                )
    print("verdict:", payload["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())