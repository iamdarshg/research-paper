"""Why the snapped case died: the Courant number the solver actually ran at.

The crash is `sigFpe` inside `symGaussSeidelSmoother::smooth` while solving the energy
equation, and the step immediately before it reports `Courant Number mean 0.029 max 4.667`.
The case sets `maxCo = 0.25`. A solver told to hold CFL at 0.25 that reaches 4.667 is not
marching at the stability limit it was configured for; something in the mesh/time-step
coupling is wrong.

The hypothesis: `snappyHexMesh` refinement subdivides cells but the time step is derived from
the BASE grid spacing (`dx = domain_size / grid`), so a cell refined n levels is up to
(2**n) times smaller than the dx used to choose deltaT, and the local Courant number is
(2**n) times the prescribed value. Refinement "1 1" would therefore run at 2*0.25 = 0.5 and
"2 2" at 4*0.25 = 1.0 in the mean, with peaks higher where the surface cuts a cell unevenly.

This script measures the Courant number each shipped case actually reached, from the solver's
own logs, rather than reasoning from the configuration. That distinction matters: the
committed grid ladder was run at refinement "1 1", so if this hypothesis is right the
published numbers were produced by a flow that also exceeded its configured CFL target -- which
would have to be disclosed beside them.

Read-only. Prints a table and writes data/gate_g7_courant.json.
"""
from __future__ import annotations

import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
DATA = os.path.join(PROG, "data")

# Every case directory we have a solver log for, with the refinement it was built at.
#
# CORRECTION RECORDED: the first version of this table labelled the first entry "grid 16".
# That was wrong and would have been a fabricated provenance claim. `gate_g7_resolution.py`
# defaults `--outdir` to `build/g7_resolution`, so that single case directory is REUSED for
# every grid in a ladder run and the retained log belongs to whichever grid ran there last,
# not to grid 16. The log carries no nCells line to identify itself, so the honest label is
# what the directory is -- a reused case dir at refinement "1 1" -- and the peak it records
# is a property of that last run. The claim the artefact supports does not depend on which
# grid it was: the configured maxCo was 0.25, the solver was told 0.35, and it peaked at
# 0.622, all of which are facts about the configuration rather than about the grid.
CASES = [
    ("retained case dir (reused)", "build/g7_resolution", "mach_0.1_sonicFoam", "1 1"),
    ("snapped, refine 2 2", "build/g7_snapped", "mach_0.1_sonicFoam", "2 2"),
    ("snapped, refine 2 2 (2)", "build/g7_snapped2", "mach_0.1_sonicFoam", "2 2"),
]

COURANT = re.compile(r"Courant Number mean:\s*([0-9.eE+-]+)\s*max:\s*([0-9.eE+-]+)")


def scan(root, sub):
    """Return the Courant series from a case's sonicFoam log, plus any fatal marker."""
    out = {"log": None, "n_steps": 0, "mean_max": None, "peak": None, "fatal": None}
    path = os.path.join(PROG, root, sub, "log.sonicFoam")
    if not os.path.exists(path):
        return out
    out["log"] = "%s/%s/log.sonicFoam" % (root, sub)
    means, maxes = [], []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = COURANT.search(line)
            if m:
                means.append(float(m.group(1)))
                maxes.append(float(m.group(2)))
    if maxes:
        out["n_steps"] = len(maxes)
        out["mean_max"] = sum(means) / len(means)
        out["peak"] = max(maxes)
    for marker in ("[stack trace]", "FOAM FATAL ERROR", "FOAM aborting", "sigFpe"):
        with open(path, encoding="utf-8", errors="replace") as fh:
            if marker in fh.read():
                out["fatal"] = marker
                break
    return out


def main() -> int:
    rows = []
    for label, root, sub, refinement in CASES:
        rec = scan(root, sub)
        rec["label"] = label
        rec["refinement"] = refinement
        levels = max((int(x) for x in refinement.split()), default=0)
        rec["refinement_levels"] = levels
        rec["expected_courant"] = 0.25 * (2 ** levels)
        rows.append(rec)

    for r in rows:
        peak = "%.3f" % r["peak"] if r["peak"] is not None else "n/a"
        print("%-28s refine %-4s peak CFL %8s  steps %4d  fatal %s"
              % (r["label"], r["refinement"], peak, r["n_steps"], r["fatal"] or "none"))

    measured = [r for r in rows if r["peak"] is not None]
    crashed = [r for r in measured if r["fatal"]]
    survived = [r for r in measured if not r["fatal"]]

    # The hypothesis predicts the peak scales with 2**levels relative to 0.25. Check the
    # predictive direction only: did the crashed cases run at a higher CFL than the survivor?
    hypothesis = {
        "statement": "the time step is derived from the base grid spacing, so a cell refined n "
                     "levels sees a local Courant number up to 2**n times the configured maxCo",
        "configured_max_co": 0.25,
        "crashed_peak_min": min((r["peak"] for r in crashed), default=None),
        "survived_peak_max": max((r["peak"] for r in survived), default=None),
    }
    if crashed and survived:
        hypothesis["separates"] = (
            hypothesis["crashed_peak_min"] > hypothesis["survived_peak_max"])
        hypothesis["interpretation"] = (
            "the crashed cases ran at a higher Courant number than the case that survived, "
            "consistent with refinement multiplying the local CFL"
            if hypothesis["separates"] else
            "the crashed cases did NOT run at a higher Courant number, so refinement-driven "
            "CFL inflation is not the explanation and the crash cause is still open")
    else:
        hypothesis["separates"] = None
        hypothesis["interpretation"] = "insufficient cases to compare"

    payload = {
        "purpose": "measure the Courant number each shipped sonicFoam case actually reached, "
                   "because the snapped case died at CFL 4.667 while configured for 0.25",
        "configured_max_co": 0.25,
        "written_to_controldict": 0.35,
        "rows": rows,
        "hypothesis": hypothesis,
        "why_it_matters": "the committed grid ladder was run at refinement '1 1', so if local "
                          "CFL inflation is real the published coefficients were produced by a "
                          "flow that exceeded its configured CFL target and that must be "
                          "disclosed beside them",
        "correction_recorded": "an earlier diagnostic said the crash was a 'negative initial "
                               "temperature', which was a different failed attempt; the log for "
                               "this case fails in the energy solve at Courant 4.667",
    }
    os.makedirs(DATA, exist_ok=True)
    with open(os.path.join(DATA, "gate_g7_courant.json"), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")

    print()
    print("hypothesis separates crashed from survived:", hypothesis["separates"])
    print(hypothesis["interpretation"])
    print("wrote data/gate_g7_courant.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())