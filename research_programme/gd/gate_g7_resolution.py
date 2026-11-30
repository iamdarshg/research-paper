"""Does the sonicFoam reference converge under grid refinement?

This is the question that decides whether the external-CFD gate (G7) can be
evaluated at all. The shipped study compared the internal LBM against sonicFoam at
two grids (32 and 64) and the two sonicFoam columns disagreed with each other by
27-38%, which is why the gate was reported unevaluable. That reading came from the
shipped artefacts. OpenFOAM is now confirmed runnable on this host, so the reading
can be tested directly instead of inferred: run sonicFoam itself on one fixed
geometry at several grid resolutions and see whether the drag coefficient settles.

Design choices, and why:

* One geometry, one Mach, several grids. Varying Mach as well would confound the
  two, which is exactly the error that produced the earlier "Cd tracks grid"
  reading from a design in which grid and Mach were locked together.

* sonicFoam at every point, forced by ``simple_threshold=0.0``, because a
  compressible reference is what the run book asks for.

* Fixed physical end time (body transits), so a finer grid gets more steps rather
  than less physical time. A fixed step count would make the fine grids
  under-resolved in time -- the mistake already caught in the LBM work.

* Both normalising quantities come from the geometry, measured once, so refining
  the grid changes the flow and not the normalisation.

* The geometry is scaled to unit size and the SCALED file is written to disk,
  because the case builder copies the file it is given. Scaling in memory only was
  a real bug: OpenFOAM received a 171-unit body inside a +/-1 domain, the surface
  fell outside the mesh, no body patch was created, and the forces function object
  referenced a patch that did not exist.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
REPO = os.path.dirname(PROG)
for p in (PROG, REPO, os.path.join(REPO, "CLI")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
import trimesh  # noqa: E402

import run_internal_benchmark as rib  # noqa: E402
import openfoam_mach_sweep as ofs  # noqa: E402
from gd.resource_guard import SOLVER_TIMEOUT_S, check_can_run  # noqa: E402

SPEED_OF_SOUND = 340.0
GRIDS = [16, 24, 32]
MACH = 0.10
REYNOLDS = 100000.0
BODY_TRANSITS = 3.0
DOMAIN_SCALE = 2.0
MAX_CO = 0.25

# One level of surface refinement in every run. With refinement (0 0) and snapping
# off, snappyHexMesh cut only 4087 cells at grid 16 and the body patch was too
# coarse to integrate: the drag coefficient came out NEGATIVE (-0.015), which is a
# thrust value and cannot be a real aircraft. A resolution study whose coarsest
# point does not resolve the body is measuring its own discretisation.
REFINEMENT = "1 1"

# Coverage resolution for the projected-area integral. Independent of the study grid.
AREA_SAMPLES = 512


def normalise_mesh(mesh, target: float = 1.0):
    """Scale the geometry so its longest extent equals ``target``, and centre it.

    Required, not cosmetic. The OpenFOAM case template's defaults are calibrated for
    a unit-scale body: ``max_delta_t = 1e-4`` in absolute time, and a prescribed end
    time of ``n_transits * reference_length / speed``. Feeding it the biplane STL as
    authored (171 x 189 x 59 units) produced a request for

        end_time = 3 * 171 / 34 s = 15.1 s   at   dt = 1e-4  ->  151,000 steps,

    which hit the 1800 s solver timeout after 1751 steps and 0.088 s of simulated
    time. The run was not wrong about the physics; it was asked for an impossible
    number of steps because the length scale was 171x larger than the template
    assumes. Scaling to unit size brings the same case to ~880 steps.

    Scaling also fixes the viscosity: ``nu = speed * L / Re``, so leaving L = 171
    makes nu 171x too large for the requested Reynolds number.
    """
    mesh = mesh.copy()
    ext = float(np.max(mesh.extents))
    if ext <= 0:
        raise ValueError("degenerate geometry")
    mesh.apply_scale(target / ext)
    low, high = mesh.bounds
    mesh.apply_translation(-(np.asarray(low) + np.asarray(high)) * 0.5)
    return mesh


def fixed_reference_area(mesh) -> float:
    """Projected frontal area onto the y-z plane, as a union of triangle shadows.

    Deliberately does NOT reuse ``mesh_to_geometry_mask``: that builds a full 3-D
    voxel tensor, and at the resolution needed here it is the most memory-hungry
    step in the pipeline. Projected area only needs a 2-D occlusion test, so
    triangles are rasterised onto the y-z plane with a coverage grid -- exact enough
    for a normalising constant, and O(n^2) memory instead of O(n^3).

    Computed once per geometry, not per grid: deriving it per grid (as the shipped
    sweep does) changes the normalisation at the same time as the flow, so a
    resolution study would compare two things at once.
    """
    tri = np.asarray(mesh.triangles, dtype=float)
    if tri.size == 0:
        raise ValueError("mesh has no triangles")

    ys_all = tri[:, :, 1]
    zs_all = tri[:, :, 2]
    y_span = float(ys_all.max() - ys_all.min())
    z_span = float(zs_all.max() - zs_all.min())
    span = max(y_span, z_span)
    if span <= 0:
        raise ValueError("degenerate y-z extent")

    n = AREA_SAMPLES
    cell = span / n
    y0, z0 = float(ys_all.min()), float(zs_all.min())
    cover = np.zeros((n, n), dtype=bool)

    for t in tri:
        ys, zs = t[:, 1], t[:, 2]
        i0 = int((ys.min() - y0) / cell)
        i1 = int((ys.max() - y0) / cell)
        j0 = int((zs.min() - z0) / cell)
        j1 = int((zs.max() - z0) / cell)
        i0, i1 = max(i0, 0), min(i1, n - 1)
        j0, j1 = max(j0, 0), min(j1, n - 1)
        if i1 < i0 or j1 < j0:
            continue

        gy, gz = np.meshgrid(
            y0 + (np.arange(i0, i1 + 1) + 0.5) * cell,
            z0 + (np.arange(j0, j1 + 1) + 0.5) * cell,
            indexing="ij",
        )
        d = (ys[1] - ys[0]) * (zs[2] - zs[0]) - (ys[2] - ys[0]) * (zs[1] - zs[0])
        if abs(d) < 1e-15:
            continue
        a = ((ys[1] - gy) * (zs[2] - gz) - (ys[2] - gy) * (zs[1] - gz)) / d
        b = ((ys[2] - gy) * (zs[0] - gz) - (ys[0] - gy) * (zs[2] - gz)) / d
        c = 1.0 - a - b
        cover[i0:i1 + 1, j0:j1 + 1] |= (a >= 0) & (b >= 0) & (c >= 0)

    return float(cover.sum() * cell * cell)


def body_frame(mesh) -> tuple[float, float]:
    """Return (reference_length, reference_area) in the geometry's own units.

    Reference length is the streamwise (x) extent, because drag is measured along x.
    A hard-coded 1.0 here was the unit bug that produced Cd = 11.8.
    """
    ext = np.asarray(mesh.extents, dtype=float)
    length = float(ext[0])
    if length <= 0:
        raise ValueError("degenerate streamwise extent")
    return length, fixed_reference_area(mesh)


def build_args(
    stl: Path,
    output_dir: Path,
    grid: int,
    timeout: int,
    reference_length: float,
    refinement: str = REFINEMENT,
    snap: bool = False,
) -> argparse.Namespace:
    return argparse.Namespace(
        stl=str(stl),
        output_dir=output_dir,
        mach_values=str(MACH),
        simple_threshold=0.0,          # force sonicFoam everywhere
        grid=grid,
        domain_scale=DOMAIN_SCALE,
        reference_length=reference_length,
        reference_area=None,
        reynolds=REYNOLDS,
        simple_iterations=300,
        compressible_body_transits=BODY_TRANSITS,
        max_co=MAX_CO,
        max_delta_t=1e-4,
        refinement_level=refinement,
        snap=snap,
        distro=None,
        timeout=timeout,
    )


def run_grid(
    stl: Path,
    grid: int,
    outdir: Path,
    timeout: int,
    refinement: str = REFINEMENT,
    snap: bool = False,
) -> dict:
    mesh = normalise_mesh(trimesh.load_mesh(stl))

    # Write the NORMALISED mesh to disk and hand THAT path to the case builder.
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    scaled_stl = outdir / f"{stl.stem}_unit.stl"
    if not scaled_stl.exists() or scaled_stl.stat().st_mtime < stl.stat().st_mtime:
        mesh.export(scaled_stl)

    # Refuse before meshing, not while. snappyHexMesh has no self-limit here.
    guard_evidence = check_can_run(len(mesh.faces), grid, label=f"{stl.name} g{grid}")

    domain_min, domain_max, domain_size, _ = rib.compute_geometry_frame(
        mesh, DOMAIN_SCALE
    )
    reference_length, reference_area = body_frame(mesh)

    args = build_args(
        scaled_stl, outdir, grid, timeout, reference_length,
        refinement=refinement, snap=snap,
    )
    args.reference_area = reference_area

    started = time.perf_counter()
    result = ofs.run_case(
        args, MACH, mesh, domain_min, domain_max, domain_size, reference_area
    )
    elapsed = time.perf_counter() - started

    force = result.get("force") or {}
    # The keys are cd_total / cl_total, from run_internal_benchmark._parse_forces_dat.
    # Reading "cd" returned None on a successful solve, which is how this was found.
    cd = force.get("cd_total")
    cl = force.get("cl_total")
    stages = {k: v.get("returncode") for k, v in (result.get("commands") or {}).items()}
    fatal_tail = result.get("fatal_error_tail") or ""

    # The runner's exit code cannot be trusted to indicate solver failure: a snapped
    # mesh made sonicFoam die inside its linear solver and every stage still reported
    # rc 0, because the solver stage is piped through tee and the pipeline inherits
    # tee's status. So read the solver's own log from disk and treat any crash marker
    # there as authoritative. Measured crash signatures, all observed on this host:
    #   "[stack trace]"        -- sigFpe inside symGaussSeidelSmoother::smooth
    #   "FOAM FATAL ERROR"     -- e.g. "Negative initial temperature T0: -623.28112"
    #   "FOAM aborting"
    log_fatal = ""
    crash_markers = ("[stack trace]", "FOAM FATAL ERROR", "FOAM aborting", "sigFpe")
    # Only logs written BY THIS RUN count. The case directory is reused across grids,
    # so an unfiltered scan would let a crashed log from an earlier attempt invalidate
    # a clean run -- and, worse, would have hidden the grid-48 crash behind a stale
    # clean log. The mtime guard is the difference between evidence and coincidence.
    for log_path in Path(outdir).rglob("log.sonicFoam"):
        try:
            if log_path.stat().st_mtime < started - 1.0:
                continue
        except OSError:
            continue
        text = log_path.read_text(errors="replace")
        if any(marker in text for marker in crash_markers):
            log_fatal = text[-800:]

    # Do not trust the case runner's own success flag. A snapped mesh made sonicFoam
    # abort with "Negative initial temperature T0: -623.28" and the runner still
    # reported failed=False with cd = -0.0, because the post-processing stage exited
    # cleanly. A coefficient of exactly zero from a solver that died is a fabricated
    # success, which is the error this paper spends three sections retracting, so the
    # row is invalidated on three independent signals instead.
    solver_rc = (stages or {}).get("sonicFoam")
    reasons = []
    if solver_rc not in (0, None):
        reasons.append("solver exit %r" % (solver_rc,))
    if "FOAM FATAL ERROR" in fatal_tail or "FOAM aborting" in fatal_tail:
        reasons.append("solver raised a fatal error")
    if log_fatal:
        reasons.append("solver log carries a fatal error")
    if cd is None:
        reasons.append("no drag coefficient")
    elif not (0.0 < cd < 1.0):
        reasons.append("drag coefficient %r is outside (0,1)" % (cd,))
    invalid = bool(reasons)

    return {
        "grid": grid,
        "solver": result.get("solver"),
        "failed": bool(result.get("failed")) or invalid,
        "invalid_reasons": reasons,
        "mesh_ok": result.get("mesh_ok"),
        "cd": cd,
        "cl": cl,
        "reference_length": reference_length,
        "reference_area": reference_area,
        "cd_source": force.get("source"),
        "cd_method": force.get("method"),
        "latest_time": result.get("latest_time"),
        "seconds": round(elapsed, 1),
        "stage_returncodes": stages,
        "guard": guard_evidence,
        "fatal_tail": (fatal_tail or log_fatal)[-800:],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stl", default=os.path.join(REPO, "biplane.stl"))
    ap.add_argument("--grids", default=",".join(str(g) for g in GRIDS))
    ap.add_argument("--outdir", default=os.path.join(PROG, "build", "g7_resolution"))
    ap.add_argument("--timeout", type=int, default=SOLVER_TIMEOUT_S)
    ap.add_argument(
        "--out", default=os.path.join(PROG, "data", "gate_g7_resolution.json")
    )
    ap.add_argument(
        "--refinement",
        default=REFINEMENT,
        help="snappyHexMesh surface refinement levels, e.g. '1 1' or '2 2'",
    )
    ap.add_argument(
        "--snap",
        action="store_true",
        help="enable surface snapping (the committed ladder runs with it off)",
    )
    args = ap.parse_args(argv)

    stl = Path(args.stl)
    if not stl.exists():
        raise SystemExit(f"geometry not found: {stl}")
    grids = [int(g) for g in args.grids.split(",") if g.strip()]
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for grid in grids:
        print(f"--- grid {grid} ---", flush=True)
        try:
            row = run_grid(
                stl, grid, outdir, args.timeout,
                refinement=args.refinement, snap=args.snap,
            )
        except Exception as exc:  # keep the sweep alive; record the failure
            row = {"grid": grid, "failed": True, "error": repr(exc)[:1000]}
        rows.append(row)
        print(
            f"    cd={row.get('cd')} cl={row.get('cl')} "
            f"failed={row.get('failed')} mesh_ok={row.get('mesh_ok')} "
            f"{row.get('seconds')}s",
            flush=True,
        )
        # Stop early on a hard failure: a study with a missing point cannot answer
        # the convergence question, and continuing burns host resources.
        if row.get("failed") or row.get("cd") is None:
            print("    stopping: this grid did not produce a usable coefficient", flush=True)
            break

    ok = [r for r in rows if r.get("cd") is not None and not r.get("failed")]
    analysis: dict = {"n_points": len(ok), "grids": [r["grid"] for r in ok]}
    if len(ok) >= 2 and all(r["cd"] > 0 for r in ok):
        cd = [r["cd"] for r in ok]
        n = [r["grid"] for r in ok]
        rel = [(cd[i + 1] - cd[i]) / cd[i] for i in range(len(cd) - 1)]
        analysis["cd"] = cd
        analysis["successive_relative_change"] = rel
        analysis["last_relative_change"] = rel[-1]
        analysis["worst_relative_change"] = max(abs(x) for x in rel)
        analysis["monotone"] = bool(all(x < 0 for x in rel) or all(x > 0 for x in rel))
        if len(ok) >= 3:
            e1, e2 = abs(rel[-2]), abs(rel[-1])
            if e1 > 0 and e2 > 0:
                analysis["observed_order"] = round(
                    math.log(e1 / e2) / math.log(n[-1] / n[-2]), 3
                )
        converged = abs(rel[-1]) < 0.05
        analysis["converged_by_5pct"] = bool(converged)
        mean_cd = sum(cd) / len(cd)
        analysis["spread_over_range"] = (max(cd) - min(cd)) / abs(mean_cd) if mean_cd else None
        analysis["verdict"] = (
            "REFERENCE_CONVERGED"
            if converged and analysis["monotone"]
            else f"REFERENCE_NOT_CONVERGED (last {rel[-1]:+.1%})"
        )
    else:
        analysis["verdict"] = "INSUFFICIENT_POINTS"

    payload = {
        "purpose": (
            "Test whether sonicFoam converges under grid refinement on one fixed "
            "geometry, which decides whether the 5% external-CFD gate can be "
            "evaluated at all."
        ),
        "geometry": str(stl),
        "mach": MACH,
        "reynolds": REYNOLDS,
        "body_transits": BODY_TRANSITS,
        "domain_scale": DOMAIN_SCALE,
        "refinement": REFINEMENT,
        "solver_forced": "sonicFoam",
        "note_on_geometry": (
            "The STL named in the shipped summary "
            "(build/solver_diagnostics/.../implicit_snappy_g32_snap0_lvl00.stl) was "
            "never committed -- build/ is gitignored and git history contains no "
            "copy. This study therefore uses a whole-aircraft geometry that is "
            "present in the repository. It tests the resolution behaviour of the "
            "reference solver, not the exact numbers of the shipped column."
        ),
        "fixes_recorded": [
            "geometry scaled to unit size AND the scaled file written to disk; "
            "scaling in memory only left a 171-unit body inside a +/-1 domain",
            "reference_length derived from the streamwise extent, not hard-coded 1.0",
            "reference_area computed once per geometry, not per grid",
            "cd read from cd_total, the key the parser actually returns",
            "surface refinement set to a level, because at (0 0) the body patch was "
            "too coarse to integrate and cd came out negative",
        ],
        "rows": rows,
        "analysis": analysis,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
    print(json.dumps(analysis, indent=2, default=str))
    print(f"wrote {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())