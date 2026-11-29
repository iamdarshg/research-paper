"""Refuse to start a CFD run that could take the host down.

This module exists because of a concrete incident: a resolution study was launched
from the main shell, unguarded, and grew a multi-gigabyte process on a 23.2 GB
laptop that also has to host the agent harness. The user killed it. The lesson is
not "be careful" -- it is that the guard must run *before* the work, so a run that
cannot fit does not start at all.

Three separate things are bounded, because they fail differently:

* **Host RAM.** Checked immediately before launch, not at import. A run that starts
  when 5 GB is free and then allocates 4 GB leaves the machine unusable for
  everything else.
* **Mesh size.** `snappyHexMesh` refines about a surface, so cell count grows with
  the triangle count AND with the grid resolution. Both are capped, and the
  projected cell count is estimated before any solver is invoked.
* **Wall time.** Every solver call carries an explicit timeout; a timeout that
  fires is recorded as a failed point, not as a hang.

The defaults are deliberately conservative for this host. Raise them only with a
measured headroom figure.
"""
from __future__ import annotations

import json
import os
import subprocess

# Deterministic budgets for this host (23.2 GB total, harness needs a large share).
MIN_FREE_GB_TO_START = 4.0      # below this, refuse outright
MAX_TRIANGLES = 250_000         # snappyHexMesh cost scales with surface tri count
MAX_GRID = 48                   # cells per side; 64^3 + refinement is the danger zone
MAX_ESTIMATED_CELLS = 4_000_000  # ~0.5-1 GB peak for meshing + solve at this scale
SOLVER_TIMEOUT_S = 1800         # per solver call


def host_memory() -> dict:
    """Free and total physical memory in GB, plus the WSL virtual memory size."""
    out = {"free_gb": None, "total_gb": None, "vmmem_mb": None}
    try:
        ps = subprocess.run(
            [
                "powershell.exe", "-NoProfile", "-Command",
                "$os=Get-CimInstance Win32_OperatingSystem;"
                "\"{0:N2} {1:N2}\" -f ($os.FreePhysicalMemory/1MB), "
                "($os.TotalVisibleMemorySize/1MB)",
            ],
            text=True, capture_output=True, timeout=60,
        )
        parts = (ps.stdout or "").split()
        if len(parts) >= 2:
            out["free_gb"] = float(parts[0])
            out["total_gb"] = float(parts[1])
    except (subprocess.SubprocessError, ValueError, OSError):
        pass
    try:
        ps = subprocess.run(
            [
                "powershell.exe", "-NoProfile", "-Command",
                "$p=Get-Process -Name vmmem,vmmemWSL -ErrorAction SilentlyContinue;"
                "if ($p) { [math]::Round((($p | Measure-Object WorkingSet64 -Sum).Sum)/1MB) } else { 0 }",
            ],
            text=True, capture_output=True, timeout=60,
        )
        txt = (ps.stdout or "").strip()
        if txt.isdigit():
            out["vmmem_mb"] = int(txt)
    except (subprocess.SubprocessError, OSError):
        pass
    return out


def check_can_run(triangles: int, grid: int, *, label: str = "", log=print) -> dict:
    """Raise RuntimeError if this run is not safe to start. Return the evidence."""
    mem = host_memory()
    evidence = {
        "label": label,
        "triangles": int(triangles),
        "grid": int(grid),
        "memory": mem,
        "limits": {
            "min_free_gb_to_start": MIN_FREE_GB_TO_START,
            "max_triangles": MAX_TRIANGLES,
            "max_grid": MAX_GRID,
            "max_estimated_cells": MAX_ESTIMATED_CELLS,
        },
    }
    reasons: list[str] = []

    if mem["free_gb"] is None:
        reasons.append("could not read host free memory; refusing to launch blind")
    elif mem["free_gb"] < MIN_FREE_GB_TO_START:
        reasons.append(
            f"only {mem['free_gb']:.1f} GB free of {mem['total_gb']:.1f} GB, "
            f"below the {MIN_FREE_GB_TO_START:.1f} GB floor"
        )

    if triangles > MAX_TRIANGLES:
        reasons.append(f"{triangles:,} triangles exceeds the {MAX_TRIANGLES:,} cap")

    if grid > MAX_GRID:
        reasons.append(f"grid {grid} exceeds the {MAX_GRID} cap")

    # snappyHexMesh: background cells plus roughly one level of surface refinement.
    cells = (grid ** 3) * 4
    evidence["estimated_cells"] = cells
    if cells > MAX_ESTIMATED_CELLS:
        reasons.append(
            f"estimated {cells:,} cells exceeds the {MAX_ESTIMATED_CELLS:,} cap"
        )

    evidence["reasons"] = reasons
    evidence["allowed"] = not reasons
    if reasons:
        raise RuntimeError(
            f"REFUSING to launch {label or 'run'}: " + "; ".join(reasons)
            + "  (limits in gd/resource_guard.py; raise them only with measured headroom)"
        )
    log(
        f"[guard] ok: {triangles:,} triangles, grid {grid}, ~{cells:,} cells, "
        f"{mem['free_gb']:.1f} GB free, vmmem {mem['vmmem_mb']} MB"
    )
    return evidence


def write_evidence(path: str, evidence: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(evidence, fh, indent=2, sort_keys=True)