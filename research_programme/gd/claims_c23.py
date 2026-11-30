"""Append C23 (the first-hand sonicFoam ladder) to the claims-and-evidence matrix.

C22 reports the gate as unevaluable, inferred from the shipped artefacts. The ladder
in data/gate_g7_resolution.json turns that inference into a measurement on this host,
and retracts a published claim ("no runnable OpenFOAM here") that was false. Both the
finding and the retraction belong in the matrix, not only in the paper.
"""
from __future__ import annotations

import io
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
DATA = os.path.join(PROG, "data")
MATRIX = os.path.join(PROG, "CLAIMS_EVIDENCE_MATRIX.md")

HEADER = "## C23 — The sonicFoam reference is not grid-converged, measured first-hand"
INSERT_BEFORE = "# Claims deliberately NOT made"


def load(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as fh:
        return json.load(fh)


def build() -> str:
    res = load("gate_g7_resolution.json")
    rows = [r for r in res["rows"] if r.get("cd") is not None and not r.get("failed")]
    a = res["analysis"]
    cds = [r["cd"] for r in rows]
    grids = [r["grid"] for r in rows]
    rel = a["successive_relative_change"]

    lines = [HEADER, ""]
    lines.append(
        "**Statement.** Running `sonicFoam` on one fixed whole-aircraft geometry at "
        "successively finer grid resolutions makes the drag coefficient fall "
        "monotonically, and the last refinement still moves it by more than the five per "
        "cent the gate applies. The reference therefore cannot adjudicate a five per cent "
        "agreement claim, and the reason is its own resolution rather than a disagreement "
        "between codes."
    )
    lines.append("")
    lines.append("**Evidence (measured on this host, not inferred).**")
    lines.append("")
    lines.append("| grid | $C_d$ | $C_l$ | relative change |")
    lines.append("|---|---|---|---|")
    for i, r in enumerate(rows):
        if i == 0:
            lines.append("| %d | %.4f | %.4f | --- |" % (r["grid"], r["cd"], r["cl"]))
        else:
            lines.append(
                "| %d | %.4f | %.4f | %+.1f%% |"
                % (r["grid"], r["cd"], r["cl"], 100 * rel[i - 1])
            )
    lines.append("")
    lines.append(
        "- Grids %s; $C_d$ %s; last relative change **%.1f%%** against a 5%% tolerance."
        % (grids, " -> ".join("%.4f" % c for c in cds), 100 * abs(a["last_relative_change"]))
    )
    lines.append(
        "- Observed order of accuracy **%.2f**, i.e. pre-asymptotic, not a converged scheme."
        % a["observed_order"]
    )
    lines.append(
        "- Reference length and reference area are **identical across every grid** "
        "(%s, %s), so refinement changes the flow and not the normalisation."
        % (
            sorted({round(r["reference_length"], 6) for r in rows}),
            sorted({round(r["reference_area"], 6) for r in rows}),
        )
    )
    lines.append(
        "- Every point carries its `resource_guard` evidence (triangles, grid, free GB at "
        "launch), so the run can be shown to have been bounded."
    )
    # Two weaknesses were found by inspecting the artefact and the solver logs after the
    # ladder had been committed. Both change how the magnitudes must be read, so they are
    # generated from the records rather than typed here.
    mesh = res.get("mesh_quality") or {}
    if mesh:
        lines.append(
            "- `checkMesh` **failed on %d of %d grids**: %s. The coefficients are still "
            "computed, so this is a resolution study on a mesh we would not submit."
            % (mesh["n_mesh_failed"], len(rows), mesh["failed_check"])
        )
    try:
        cour = load("gate_g7_courant.json")
    except FileNotFoundError:
        cour = None
    if cour:
        surv = [r for r in cour["rows"] if r["peak"] is not None and not r["fatal"]]
        assert len(surv) == 1, surv
        peak = surv[0]["peak"]
        written = cour["written_to_controldict"]
        configured = cour["configured_max_co"]
        assert peak > written > configured, (peak, written, configured)
        lines.append(
            "- The flow ran **above its configured Courant number**: the launcher is given "
            "`--max-co %.2f`, the case writer hard-codes `maxCo %.2f` into `controlDict`, "
            "and the solver log peaks at **%.3f** -- %.2f times the value it was told and "
            "%.2f times the value the launch configuration implies, because `maxDeltaT` is "
            "derived from the base grid spacing while `snappyHexMesh` subdivides the "
            "surface cells one level."
            % (configured, written, peak, peak / written, peak / configured)
        )
    lines.append("")
    lines.append("**Raw artefact.** `data/gate_g7_resolution.json`.")
    lines.append("")
    lines.append("**Regenerate.** `python gd/gate_g7_resolution.py --grids 16,24,32` then "
                 "`python gd/merge_g7_ladder.py` to fold in the grid-48 point "
                 "(bounded; ~12 min at these grids, ~19 min for grid 48).")
    lines.append("")
    lines.append("**Displayed in.** Section 7.2, paragraph "
                 "\\emph{We did not have to infer this}; `gd/sec_gates.py` asserts "
                 "monotonicity, non-convergence and a fixed normalisation before writing it.")
    lines.append("")
    lines.append("**Seed scope.** Deterministic: no sampling, no seed. Fixed geometry, "
                 "fixed Mach, fixed transition model, one ladder of resolutions.")
    lines.append("")
    lines.append(
        "**Correction recorded — a published claim retracted.** An earlier version of "
        "Section 7 said the gate could not be tested because no runnable OpenFOAM existed "
        "on this host. That was false. It was inferred from `which` on an unsourced `PATH` "
        "plus a stale distribution name (`Ubuntu-24.04` versus the registered "
        "`Ubuntu2404`). OpenFOAM 2406 is installed and every solver resolves once "
        "`etc/bashrc` is sourced; `CLI/openfoam_case_utils.py` now detects the environment "
        "instead of assuming it, and `gd/probe_openfoam_env.py` proves it by performing a "
        "real solve rather than a lookup. **A missing environment variable is "
        "indistinguishable from a missing tool until the tool is run.**"
    )
    lines.append("")
    lines.append(
        "**Correction recorded — three defects produced impossible numbers first.** "
        "(1) The STL spans 171 units while the case template assumes a unit-scale body, so "
        "the prescribed end time implied ~151,000 steps; it timed out at 0.088 s of "
        "simulated time. (2) Scaling the mesh in memory only left the original file on "
        "disk, so OpenFOAM received a 171-unit body inside a +/-1 domain, the surface fell "
        "outside the mesh, no body patch was created, and the force lookup failed on a "
        "patch that did not exist -- surfacing as `None`, then as a **negative** drag "
        "coefficient. (3) Surface refinement `(0 0)` with snapping off cut 4,087 cells and "
        "the body patch was too coarse to integrate. Each was caught only because the "
        "number was checked for sign and magnitude rather than for presence."
    )
    lines.append("")
    lines.append(
        "**Status.** `verified`. **Not claimed:** that the two solvers would agree at a "
        "converged reference. That experiment needs a converged `sonicFoam` solution, and "
        "this artefact is the measurement showing it is not converged at the resolutions "
        "available."
    )
    lines.append("")
    lines.append(
        "**Not claimed either:** that this reproduces the shipped column's exact values. "
        "The STL the shipped sweep used "
        "(`build/solver_diagnostics/.../implicit_snappy_g32_snap0_lvl00.stl`) was never "
        "committed -- `build/` is gitignored and git history holds no copy -- so this "
        "study tests the reference solver's resolution behaviour on a geometry that does "
        "exist in the repository."
    )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    src = io.open(MATRIX, encoding="utf-8").read()
    block = build()
    if HEADER in src:
        # Replace in place: this generator originally only inserted, so re-running it could
        # never refresh C23 after the artefact gained points or weaknesses. A claim that
        # cannot be regenerated is a claim that silently goes stale.
        start = src.index(HEADER)
        # the section ends at the next top-level claim heading or the sentinel
        ends = [p for p in (src.find("\n## ", start + 1), src.find(INSERT_BEFORE, start + 1))
                if p != -1]
        end = min(ends) + 1 if ends else len(src)
        src = src[:start] + block + "\n" + src[end:]
        io.open(MATRIX, "w", encoding="utf-8").write(src)
        print("replaced C23; %d bytes" % len(src))
        return 0
    assert INSERT_BEFORE in src, "anchor missing from the claims matrix"
    src = src.replace(INSERT_BEFORE, block + "\n" + INSERT_BEFORE, 1)
    io.open(MATRIX, "w", encoding="utf-8").write(src)
    print("appended C23; %d bytes" % len(src))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())