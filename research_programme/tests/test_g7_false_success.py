"""The runner must not be able to report a crashed solve as a valid coefficient.

This exists because it happened. A snapped mesh made sonicFoam die inside its linear
solver (sigFpe in symGaussSeidelSmoother::smooth) and every stage reported rc 0,
because the solver stage is piped through tee and the pipeline inherits tee's status.
The case runner then reported failed=False with cd = -0.0, and the analysis tried to
divide by zero computing a relative change.

A coefficient of exactly zero from a solver that died is a fabricated success. These
tests construct that situation directly rather than waiting for it to recur.
"""
import json
import os
import sys
from pathlib import Path

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
if PROG not in sys.path:
    sys.path.insert(0, PROG)

from gd import gate_g7_resolution as G  # noqa: E402

DATA = os.path.join(PROG, "data")


def test_a_crash_marker_in_the_solver_log_invalidates_the_row(tmp_path, monkeypatch):
    """Reproduce the measured failure: rc 0 everywhere, a fatal log, cd = -0.0."""

    case = tmp_path / "mach_0.1_sonicFoam"
    case.mkdir(parents=True)
    (case / "log.sonicFoam").write_text(
        "Time = 0.0001\n[stack trace]\n=============\n"
        "#1  Foam::sigFpe::sigHandler(int)\n=============\n",
        encoding="utf-8",
    )

    class Result(dict):
        pass

    fake = Result(
        solver="sonicFoam",
        failed=False,          # the runner's own flag is wrong on purpose
        mesh_ok=False,
        force={"cd_total": -0.0, "cl_total": 0.0, "source": "manual"},
        latest_time="0",
        stage_returncodes={k: 0 for k in
                           ("blockMesh", "snappyHexMesh", "checkMesh", "sonicFoam")},
        commands={k: {"returncode": 0} for k in
                  ("blockMesh", "snappyHexMesh", "checkMesh", "sonicFoam")},
        fatal_error_tail="",
    )
    monkeypatch.setattr(G.ofs, "run_case", lambda *a, **k: fake)
    monkeypatch.setattr(G, "normalise_mesh", lambda m, target=1.0: m)
    monkeypatch.setattr(G, "body_frame", lambda m: (1.0, 0.1))
    monkeypatch.setattr(G, "check_can_run", lambda *a, **k: {"allowed": True})
    monkeypatch.setattr(G.rib, "compute_geometry_frame",
                        lambda m, s: ((0, 0, 0), (1, 1, 1), 1.0, 1.0))

    stl = tmp_path / "shape.stl"
    stl.write_text("solid x\nendsolid x\n", encoding="utf-8")
    row = G.run_grid(stl, 16, tmp_path, 60)

    assert row["failed"] is True, "a crashed solve was reported as valid"
    joined = " ".join(row["invalid_reasons"])
    assert "fatal" in joined, row["invalid_reasons"]
    assert "outside (0,1)" in joined, row["invalid_reasons"]


def test_the_crash_scan_ignores_logs_from_before_the_run(tmp_path):
    """A stale crashed log must not invalidate a clean run.

    The case directory is reused across grids, so an unfiltered scan would report the
    previous grid's crash against the current one -- a false negative that looks like
    diligence.
    """
    old = tmp_path / "case" / "log.sonicFoam"
    old.parent.mkdir(parents=True)
    old.write_text("[stack trace]\nFOAM aborting\n", encoding="utf-8")
    os.utime(old, (0, 0))  # ancient

    fresh = tmp_path / "case" / "log.checkMesh"
    fresh.write_text("Mesh OK.\n", encoding="utf-8")

    # Nothing newer than `now` carries a marker, so the scan must come back empty.
    assert _scan(tmp_path, after=1e9) == ""


def _scan(root, after):
    """Mirror of the mtime-guarded scan inside run_grid."""
    markers = ("[stack trace]", "FOAM FATAL ERROR", "FOAM aborting", "sigFpe")
    for log_path in Path(root).rglob("log.sonicFoam"):
        if log_path.stat().st_mtime < after:
            continue
        text = log_path.read_text(errors="replace")
        if any(m in text for m in markers):
            return text[-800:]
    return ""


def test_a_completed_run_reports_no_invalidity_reason():
    """The committed ladder's points must not be flagged by the new checks."""
    try:
        ladder = json.load(open(os.path.join(DATA, "gate_g7_resolution.json"),
                                encoding="utf-8"))
    except FileNotFoundError:
        pytest.skip("ladder not present")
    for row in ladder["rows"]:
        if row.get("cd") is None:
            continue
        assert row.get("failed") is False, row.get("invalid_reasons")
        assert not row.get("invalid_reasons"), row.get("invalid_reasons")
        assert row["fatal_tail"] == "", "a committed point carries a crash log"


def test_the_snapped_attempt_is_recorded_as_a_failure_not_a_point():
    """Snapping breaks this case on this geometry; the artefact must say so."""
    path = os.path.join(DATA, "gate_g7_snapped.json")
    if not os.path.exists(path):
        pytest.skip("snapped attempt not present")
    doc = json.load(open(path, encoding="utf-8"))
    assert doc["analysis"]["n_points"] == 0
    assert doc["analysis"]["verdict"] == "INSUFFICIENT_POINTS"
    row = doc["rows"][0]
    assert row["failed"] is True
    assert any("fatal" in r for r in row["invalid_reasons"])