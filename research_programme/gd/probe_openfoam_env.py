"""Verify the OpenFOAM environment is genuinely runnable, end to end.

This exists because an earlier conclusion in this project -- "OpenFOAM cannot run
on this host" -- was wrong. It was drawn from `which sonicFoam` returning nothing
and from a stale distro listing, without ever sourcing the installation's own
environment file. A probe that can distinguish "not installed" from "installed
but not on PATH" is the whole point of this script.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
REPO = os.path.dirname(PROG)
# CLI/ lives at the repo root, one level ABOVE research_programme/ -- getting this
# wrong is what produced ModuleNotFoundError: No module named 'openfoam_case_utils'.
for p in (PROG, REPO, os.path.join(REPO, "CLI")):
    if p not in sys.path:
        sys.path.insert(0, p)

from openfoam_case_utils import run_openfoam_wsl, wsl_env  # noqa: E402


def probe() -> dict:
    distro, bashrc = wsl_env()
    out = {"distro": distro, "bashrc": bashrc, "checks": {}}

    r = run_openfoam_wsl(".", "pwd", distro=distro)
    out["checks"]["shell"] = {"rc": r.returncode, "out": r.stdout.strip()[:200]}

    r = run_openfoam_wsl(".", "echo $WM_PROJECT_VERSION", distro=distro)
    out["checks"]["project_version"] = {"rc": r.returncode, "out": r.stdout.strip()[:100]}

    # Does the environment actually put the solvers on PATH?
    for solver in ("blockMesh", "snappyHexMesh", "checkMesh", "sonicFoam", "simpleFoam"):
        r = run_openfoam_wsl(".", f"command -v {solver}", distro=distro)
        out["checks"][solver] = {
            "rc": r.returncode,
            "path": r.stdout.strip()[:200],
            "found": bool(r.stdout.strip()),
        }

    # The decisive check: a real solve, not a PATH lookup.
    r = run_openfoam_wsl(
        ".",
        "mkdir -p /tmp/foam_probe && cd /tmp/foam_probe && "
        "cp -r $FOAM_TUTORIALS/incompressible/simpleFoam/pitzDaily/* . && "
        "blockMesh > log.blockMesh 2>&1 && simpleFoam > log.simpleFoam 2>&1; "
        "tail -3 log.simpleFoam",
        distro=distro,
        timeout=900,
    )
    tail = (r.stdout or "")[-600:]
    out["checks"]["tutorial_solve"] = {
        "rc": r.returncode,
        "tail": tail,
        "converged_marker": ("SIMPLE solution converged" in tail) or ("Time = " in tail),
    }
    return out


def main() -> int:
    import json

    result = probe()
    path = os.path.join(PROG, "data", "openfoam_env.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, sort_keys=True)

    print("distro:", result["distro"])
    print("bashrc:", result["bashrc"])
    for name, c in result["checks"].items():
        if name == "tutorial_solve":
            print(f"  {name}: rc={c['rc']} converged={c['converged_marker']}")
            print("   ", c["tail"].replace("\n", " | ")[:300])
        elif name in ("shell", "project_version"):
            print(f"  {name}: rc={c['rc']} out={c['out']!r}")
        else:
            print(f"  {name}: found={c['found']} {c['path']}")

    ok = (
        result["checks"]["sonicFoam"]["found"]
        and result["checks"]["simpleFoam"]["found"]
        and result["checks"]["blockMesh"]["found"]
        and result["checks"]["tutorial_solve"]["rc"] == 0
    )
    print("RUNNABLE" if ok else "NOT RUNNABLE")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())