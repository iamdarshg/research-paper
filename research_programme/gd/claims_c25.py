"""Append C25 -- the simpleFoam arm -- to CLAIMS_EVIDENCE_MATRIX.md.

Written as a generator, not by hand, because the numbers must come from the artefact and the
insertion point must survive re-runs. Idempotent: re-running replaces the C25 block in place.

Why this claim exists at all: the historical "0 of 14 simpleFoam cases within 5%" was being
read as further evidence against the internal solver. It is not. The case builder sets
mu = rho*U*L/Re, so nu tracks U and Re is reproduced exactly at every Mach -- with geometry
and Re fixed, an incompressible solver is asked the same non-dimensional question every time,
and Mach is not a parameter of it. The flat Cd is correct behaviour.
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
DATA = os.path.join(PROG, "data")
MATRIX = os.path.join(PROG, "CLAIMS_EVIDENCE_MATRIX.md")

HEAD = "## C25 — The simpleFoam arm cannot test Mach, and that is a second, independent reason"
ANCHOR = "# Claims deliberately NOT made"


def load(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as fh:
        return json.load(fh)


def block(sf):
    vl = sf["viscosity_ladder"]
    pt = sf["power_of_two_test"]
    rows = sf["n_rows"]
    shared = sum(
        len(g["machs"])
        for d in sf["residual_groups"].values()
        for g in d["groups"]
        if len(g["machs"]) > 1
    )
    g16 = sf["residual_groups"]["16"]
    g24 = sf["residual_groups"]["24"]
    widest = max(
        (g for d in sf["residual_groups"].values() for g in d["groups"] if len(g["machs"]) > 1),
        key=lambda g: len(g["machs"]),
    )
    widest_spread = widest["cd_rel_spread"]
    machs = "/".join("%.2f" % m for m in widest["machs"])
    withdrawn = [c for c in sf["corrections_recorded"] if c["status"] == "WITHDRAWN"]

    L = []
    A = L.append
    A(HEAD)
    A("")
    A("**Statement.** The second reference arm in the shipped study --- %d `simpleFoam` cases, "
      "of which none lands within 5%% --- cannot license any conclusion about the internal "
      "solver. The case builder reproduces the Reynolds number exactly at every Mach, and "
      "`simpleFoam` is incompressible, so Mach does not enter the problem being solved." % rows)
    A("")
    A("**Evidence.**")
    A("")
    A("| quantity | measured |")
    A("|---|---|")
    A("| reference length | %.4f |" % vl["reference_length"])
    A("| Reynolds number, realised | %.1f at every Mach in %.2f--%.2f |"
      % (vl["reynolds_min"], vl["rows"][0]["mach"], vl["rows"][-1]["mach"]))
    A("| Reynolds constant across the ladder | %s |" % vl["reynolds_is_constant"])
    A("| drag range, grid 16 | %.1f%% over a %.0f-fold Mach span |"
      % (100.0 * g16["cd_rel_spread"], g16["mach_span"]))
    A("| drag range, grid 24 | %.1f%% over a %.0f-fold Mach span |"
      % (100.0 * g24["cd_rel_spread"], g24["mach_span"]))
    A("| rows sharing a normalised residual | %d of %d |" % (shared, rows))
    A("| shared groups at a power-of-two velocity ratio | %s |"
      % pt["all_shared_groups_are_at_a_power_of_two_ratio"])
    A("| unshared pairs at a power-of-two ratio | %d |"
      % pt["n_unshared_pairs_that_are_at_a_power_of_two_ratio"])
    A("| widest shared group (%s) | $C_d$ spread %.2e |" % (machs, widest_spread))
    A("")
    A("**Mechanism.** `_compute_dynamic_viscosity` in `run_internal_benchmark.py` returns "
      "`rho*U*L/Re`, so the kinematic viscosity is `nu = U*L/Re` and it tracks the freestream "
      "speed. Holding geometry and Re fixed, an incompressible solver is asked the identical "
      "non-dimensional question at every Mach. The measured drag coefficient is therefore flat "
      "by construction, and the flatness reported in the suite is correct behaviour.")
    A("")
    A("The residual grouping is evidence *for* this mechanism rather than against the arm: "
      "multiplying a binary float by two is exact, so cases at a power-of-two velocity ratio "
      "trace the identical non-dimensional trajectory and their normalised residuals coincide "
      "to about $10^{-9}$. Pairs at a non-power-of-two ratio differ in the fourth digit. All "
      "shared groups land on a power of two and no unshared pair does, which is what the "
      "mechanism predicts and what case reuse would not.")
    A("")
    A("**Corrections recorded.** Two readings of this same data were held and withdrawn "
      "before the measurement settled it.")
    A("")
    for i, c in enumerate(withdrawn, 1):
        A("%d. %s --- *withdrawn*: %s" % (i, c["reading"], c["why"]))
    A("")
    A("Both share one error: treating a reference that cannot vary with the independent "
      "variable as evidence about the other solver. The second was refuted by rebuilding the "
      "cases and diffing them (`gd/gate_g7_case_diff.py`, `data/gate_g7_case_diff.json`): "
      "between $M=0.05$ and $M=0.10$ the cases differ in nine of fifteen files, including the "
      "freestream velocity in `0/U`, the patch name and the viscosity. They are not reused.")
    A("")
    A("**Relation to C23.** This is a second, independent reason the CFD gate is unevaluable. "
      "C23 shows the `sonicFoam` reference cannot certify 5% because it has not converged. "
      "This shows the `simpleFoam` reference cannot certify a Mach-dependent discrepancy "
      "because Mach is not in its problem. Neither finding depends on the other.")
    A("")
    A("**Not claimed.** That the internal solver is correct. The arm licenses ``these two "
      "columns disagree''; it does not license ``the internal solver is wrong'', because a "
      "disagreement test needs a reference that varies with the variable under test.")
    A("")
    A("**Raw artefact.** `data/gate_g7_simplefoam.json` (verdict `%s`), "
      "`data/gate_g7_case_diff.json`." % sf["verdict"])
    A("")
    A("**Regenerate.** `python gd/gate_g7_simplefoam.py` then `python gd/gate_g7_case_diff.py`.")
    A("")
    A("**Displayed in.** Section 7.2, the paragraph headed *The second reference arm cannot "
      "test Mach at all, and that is a different defect.*")
    A("")
    A("**Seed scope.** Deterministic: the artefact is read from a committed suite of runs, not "
      "sampled. The viscosity ladder is closed-form and reproduces to machine precision.")
    A("")
    A("**Status.** `verified`.")
    A("")
    return "\n".join(L)


def main() -> int:
    sf = load("gate_g7_simplefoam.json")
    vl = sf["viscosity_ladder"]
    pt = sf["power_of_two_test"]
    g16 = sf["residual_groups"]["16"]
    g24 = sf["residual_groups"]["24"]

    # Assertions: the prose above would be false if any of these changed.
    assert vl["reynolds_is_constant"] is True, (
        "Re is no longer constant across the Mach ladder, so the mechanism claim is false")
    assert abs(vl["reynolds_min"] - 100000.0) < 1.0
    assert abs(vl["reynolds_max"] - 100000.0) < 1.0
    assert pt["all_shared_groups_are_at_a_power_of_two_ratio"] is True, (
        "a shared residual group is no longer at a power-of-two ratio, so the grouping no "
        "longer has the mechanism's signature")
    assert pt["n_unshared_pairs_that_are_at_a_power_of_two_ratio"] == 0
    assert sf["n_rows"] == 14
    assert g16["n_rows"] == 10 and g24["n_rows"] == 4
    assert sf["verdict"] == "REFERENCE_ARM_IS_INCOMPRESSIBLE_AND_FIXES_RE"
    assert len([c for c in sf["corrections_recorded"] if c["status"] == "WITHDRAWN"]) == 2, (
        "the two withdrawn readings are part of the finding; one has gone missing")

    with open(MATRIX, encoding="utf-8") as fh:
        text = fh.read()
    assert text.count(ANCHOR) == 1, "the 'not made' anchor is missing or duplicated"
    assert "\\end{document}" not in text

    new = block(sf)
    if HEAD in text:
        start = text.index(HEAD)
        end = text.index(ANCHOR)
        text = text[:start] + new + "\n" + text[end:]
        action = "replaced"
    else:
        text = text.replace(ANCHOR, new + "\n" + ANCHOR, 1)
        action = "inserted"

    with open(MATRIX, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print("%s C25; %d bytes; %d headings" %
          (action, len(text), text.count("\n## ") + text.count("\n# ")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())