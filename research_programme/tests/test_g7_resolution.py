"""Tests for the first-hand sonicFoam resolution ladder and the resource guard.

Two things are being protected here.

First, the G7 claim changed from "inferred from shipped artefacts" to "measured on
this host". A measured claim must be pinned to the numbers that were measured, and
must fail loudly if a re-run produces something that no longer supports the prose.

Second, and more important: the guard exists because an unguarded run grew a
multi-gigabyte process on this laptop and the user had to kill it. A guard that can
be silently bypassed is worse than no guard, so the refusal path is tested directly
rather than assumed.
"""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
if PROG not in sys.path:
    sys.path.insert(0, PROG)

from gd.resource_guard import (  # noqa: E402
    MAX_ESTIMATED_CELLS,
    MAX_GRID,
    MAX_TRIANGLES,
    check_can_run,
    host_memory,
)


DATA = os.path.join(PROG, "data")


def _load(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------
# The resource guard must refuse, and must refuse by raising.
# --------------------------------------------------------------------------


def test_the_guard_refuses_a_mesh_larger_than_the_triangle_cap():
    with pytest.raises(RuntimeError) as exc:
        check_can_run(MAX_TRIANGLES + 1, 16, label="probe", log=lambda *_: None)
    assert "triangles" in str(exc.value)
    # The message must say how to change the limit, or the next person will edit
    # the constant without knowing what it protects.
    assert "resource_guard" in str(exc.value)


def test_the_guard_refuses_a_grid_larger_than_the_cap():
    with pytest.raises(RuntimeError) as exc:
        check_can_run(1_000, MAX_GRID + 1, label="probe", log=lambda *_: None)
    assert "grid" in str(exc.value)


def test_the_guard_refuses_when_the_estimated_cell_count_is_too_large():
    # A grid inside the per-axis cap but with a cell budget that cannot fit.
    grid = int((MAX_ESTIMATED_CELLS / 4) ** (1 / 3)) + 1
    if grid > MAX_GRID:
        pytest.skip("per-axis cap is the binding constraint on this host")
    with pytest.raises(RuntimeError) as exc:
        check_can_run(1_000, grid, label="probe", log=lambda *_: None)
    assert "cells" in str(exc.value)


def test_the_guard_allows_a_small_run_and_reports_what_it_measured(monkeypatch):
    """The *decision* is tested against a stated memory reading, not the host's mood.

    This test used to call check_can_run() directly and assert the run was allowed.
    It therefore asserted that the machine happened to have 4 GB free at that moment,
    and it failed whenever the rest of the suite was resident -- which is a property of
    the test, not of the guard. The guard's job is to refuse below the floor, so a
    correct guard FAILS this assertion on a loaded host; the test was measuring the
    host's load and calling it a regression.

    Injecting the reading tests what the test is named for: given adequate memory, a
    small run is allowed and the evidence records what was measured. The real probe is
    covered separately by test_host_memory_returns_the_keys_the_guard_depends_on and
    by test_the_guard_refuses_when_the_reader_cannot_see_memory below.
    """
    import gd.resource_guard as rg

    monkeypatch.setattr(rg, "host_memory",
                        lambda: {"free_gb": 12.5, "total_gb": 23.2, "vmmem_mb": 900})
    evidence = check_can_run(1_000, 8, label="probe", log=lambda *_: None)
    assert evidence["allowed"] is True
    assert evidence["reasons"] == []
    assert evidence["estimated_cells"] == 8 ** 3 * 4
    assert evidence["memory"]["free_gb"] == 12.5
    assert evidence["limits"]["min_free_gb_to_start"] == 4.0


def test_the_guard_refuses_below_the_memory_floor(monkeypatch):
    """The floor itself must be enforced -- with a reading this test controls."""
    import gd.resource_guard as rg

    monkeypatch.setattr(rg, "host_memory",
                        lambda: {"free_gb": 0.5, "total_gb": 23.2, "vmmem_mb": 900})
    with pytest.raises(RuntimeError) as exc:
        check_can_run(1_000, 8, label="probe", log=lambda *_: None)
    msg = str(exc.value)
    assert "0.5 GB free" in msg
    assert "floor" in msg


def test_the_guard_refuses_when_the_reader_cannot_see_memory(monkeypatch):
    """An unreadable memory probe must refuse, not assume there is room."""
    import gd.resource_guard as rg

    monkeypatch.setattr(rg, "host_memory",
                        lambda: {"free_gb": None, "total_gb": None, "vmmem_mb": None})
    with pytest.raises(RuntimeError) as exc:
        check_can_run(1_000, 8, label="probe", log=lambda *_: None)
    assert "refusing to launch blind" in str(exc.value)


def test_host_memory_returns_the_keys_the_guard_depends_on():
    mem = host_memory()
    assert set(mem) == {"free_gb", "total_gb", "vmmem_mb"}


# --------------------------------------------------------------------------
# The measured ladder must support the sentence the paper writes about it.
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ladder():
    try:
        return _load("gate_g7_resolution.json")
    except FileNotFoundError:
        pytest.skip("resolution ladder has not been run on this host")


def test_the_ladder_has_at_least_three_completed_points(ladder):
    rows = [r for r in ladder["rows"] if r.get("cd") is not None and not r.get("failed")]
    assert len(rows) >= 3
    assert ladder["analysis"]["n_points"] == len(rows)


def test_drag_falls_monotonically_with_refinement(ladder):
    rows = [r for r in ladder["rows"] if r.get("cd") is not None]
    cd = [r["cd"] for r in rows]
    assert cd == sorted(cd, reverse=True), cd
    assert ladder["analysis"]["monotone"] is True


def test_the_last_refinement_still_moves_drag_by_more_than_the_gate_tolerance(ladder):
    # This is the load-bearing claim: the reference is unevaluable at 5% because it
    # has not converged. If a re-run converged, this test should fail and the prose
    # must be rewritten -- that is the point of pinning it.
    last = ladder["analysis"]["last_relative_change"]
    assert abs(last) > 0.05, last
    assert ladder["analysis"]["converged_by_5pct"] is False


def test_the_drag_coefficient_is_physically_plausible(ladder):
    # An earlier defect produced cd = 11.8 and then a NEGATIVE value. Both were
    # symptoms of a broken case, so the sign and magnitude are pinned.
    for r in ladder["rows"]:
        if r.get("cd") is None:
            continue
        assert 0.0 < r["cd"] < 1.0, r


def test_the_normalisation_is_fixed_across_the_ladder(ladder):
    # If the reference area were recomputed per grid, refinement would change the
    # flow and the normalisation together, and the study would mean nothing.
    areas = {r.get("reference_area") for r in ladder["rows"] if r.get("cd") is not None}
    assert len(areas) == 1, areas
    lengths = {r.get("reference_length") for r in ladder["rows"] if r.get("cd") is not None}
    assert len(lengths) == 1, lengths


def test_the_ladder_records_the_defects_it_had_to_fix(ladder):
    fixes = ladder.get("fixes_recorded") or []
    joined = " ".join(fixes).lower()
    assert "scaled" in joined, fixes
    assert "reference_area" in joined or "reference area" in joined, fixes
    assert "cd_total" in joined, fixes


def test_the_guard_evidence_is_stored_with_every_point(ladder):
    for r in ladder["rows"]:
        if r.get("cd") is None:
            continue
        assert r["guard"]["allowed"] is True
        assert r["guard"]["triangles"] > 0


def test_the_geometry_note_disclaims_the_shipped_numbers(ladder):
    # The STL the shipped sweep used is not in the repository, so this study must
    # not be presented as reproducing the shipped column's exact values.
    note = ladder["note_on_geometry"].lower()
    assert "never committed" in note
    assert "not the exact numbers" in note