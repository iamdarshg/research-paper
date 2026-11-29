"""Fold the grid-48 point into the resolution ladder, and record the mesh caveat.

Two things surfaced when the grid-48 point landed that were not visible at grid 32:

1. `checkMesh` reports "Failed 1 mesh checks" at EVERY grid in the ladder, including
   the three already published. The failure is concave cells (732 of them at grid 32),
   which snappyHexMesh produces at a stair-stepped surface with snapping off. The
   coefficients were computed anyway. That is a real weakness in the study and it has
   to be disclosed rather than left in a field nobody reads.

2. `latest_time` is 0.079 s at every grid, which looks like an early stop and is not:
   3 body transits x 0.9036 reference length / 34 units-per-second = 0.0797 s. The
   runs reached the prescribed physical time. This is recorded as a check so a future
   reader cannot mistake one for the other.

The merge is idempotent: re-running with the same inputs produces the same payload.
"""
from __future__ import annotations

import io
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
DATA = os.path.join(PROG, "data")
MAIN = os.path.join(DATA, "gate_g7_resolution.json")
G48 = os.path.join(DATA, "gate_g7_resolution_g48.json")


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def main() -> int:
    main_doc = load(MAIN)
    rows = {r["grid"]: r for r in main_doc["rows"] if r.get("cd") is not None}

    if os.path.exists(G48):
        for r in load(G48)["rows"]:
            if r.get("cd") is not None and not r.get("failed"):
                rows.setdefault(r["grid"], r)

    ordered = [rows[g] for g in sorted(rows)]
    if not ordered:
        print("no usable rows; refusing to write an empty ladder")
        return 1

    cd = [r["cd"] for r in ordered]
    grids = [r["grid"] for r in ordered]
    rel = [(cd[i + 1] - cd[i]) / cd[i] for i in range(len(cd) - 1)]

    analysis = {
        "n_points": len(ordered),
        "grids": grids,
        "cd": cd,
        "successive_relative_change": rel,
    }
    if rel:
        analysis["last_relative_change"] = rel[-1]
        analysis["worst_relative_change"] = max(abs(x) for x in rel)
        analysis["monotone"] = bool(all(x < 0 for x in rel) or all(x > 0 for x in rel))
        if len(ordered) >= 3:
            e1, e2 = abs(rel[-2]), abs(rel[-1])
            if e1 > 0 and e2 > 0:
                analysis["observed_order"] = round(
                    math.log(e1 / e2) / math.log(grids[-1] / grids[-2]), 3
                )
        converged = abs(rel[-1]) < 0.05
        analysis["converged_by_5pct"] = bool(converged)
        mean_cd = sum(cd) / len(cd)
        analysis["spread_over_range"] = (
            (max(cd) - min(cd)) / abs(mean_cd) if mean_cd else None
        )
        analysis["verdict"] = (
            "REFERENCE_CONVERGED"
            if converged and analysis["monotone"]
            else "REFERENCE_NOT_CONVERGED (last %+.1f%%)" % (100 * rel[-1])
        )
    else:
        analysis["verdict"] = "INSUFFICIENT_POINTS"

    # Mesh quality: measured, not assumed. checkMesh failed on concave cells at every
    # grid, so the study is a resolution study on a mesh that is not fully valid.
    mesh = {
        "mesh_ok_all": all(bool(r.get("mesh_ok")) for r in ordered),
        "n_mesh_failed": sum(1 for r in ordered if not r.get("mesh_ok")),
        "per_grid": {str(r["grid"]): bool(r.get("mesh_ok")) for r in ordered},
        "failed_check": "concave cells (checkMesh 'Failed 1 mesh checks')",
        "why": (
            "snappyHexMesh with snapping disabled produces stair-stepped surface cells; "
            "732 concave cells at grid 32. The coefficients are computed regardless, so "
            "this ladder measures resolution sensitivity on a mesh that is not fully "
            "valid, and that is a limitation of the study rather than of the solver."
        ),
    }

    # The physical time each run reached, checked against the prescription so that
    # "latest_time 0.079" cannot be read as an early stop.
    ref_len = ordered[-1].get("reference_length")
    transits = main_doc.get("body_transits")
    speed = 34.0
    expected = transits * ref_len / speed if ref_len and transits else None
    reached = {str(r["grid"]): r.get("latest_time") for r in ordered}
    time_check = {
        "reference_length": ref_len,
        "body_transits_requested": transits,
        "freestream_speed": speed,
        "expected_end_time": expected,
        "latest_time_per_grid": reached,
        "note": (
            "latest_time is the PRESCRIBED physical time, not an early stop: "
            "3 transits x 0.9036 / 34 = 0.0797 s. All grids agree because the "
            "prescription is in body transits, not in steps."
        ),
    }
    if expected:
        worst = max(
            abs(float(t) - expected) / expected
            for t in reached.values()
            if t not in (None, "")
        )
        time_check["worst_relative_deviation_from_prescription"] = worst
        assert worst < 0.05, "a run stopped away from the prescribed physical time"

    main_doc["rows"] = ordered
    main_doc["analysis"] = analysis
    main_doc["mesh_quality"] = mesh
    main_doc["reached_time"] = time_check
    main_doc["grids_requested"] = grids

    with io.open(MAIN, "w", encoding="utf-8") as fh:
        json.dump(main_doc, fh, indent=2)
        fh.write("\n")

    print("merged ladder: grids %s" % grids)
    print("  cd %s" % ["%.4f" % c for c in cd])
    print("  rel %s" % ["%+.1f%%" % (100 * x) for x in rel])
    print("  order %.2f  verdict %s" % (analysis.get("observed_order", float("nan")), analysis["verdict"]))
    print("  mesh_ok_all=%s (%d of %d failed)" % (mesh["mesh_ok_all"], mesh["n_mesh_failed"], len(ordered)))
    print("  end time %.4f s, worst deviation %.3f%%" % (expected, 100 * time_check["worst_relative_deviation_from_prescription"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())