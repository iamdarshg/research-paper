"""Profile the Courant series of the retained ladder case, rather than quoting its peak.

The first version of this measurement reported a peak of 0.622 against a maxCo of 0.35 and
concluded SUSTAINED_OVERSHOOT. That verdict was wrong, and wrong in the direction that flatters
a finding: it used an arbitrary "all exceedances within 50 steps" test, and because the block
ends at step 69 the test failed, so a startup transient was labelled a sustained violation.

The shape is unambiguous once measured properly:
  - the exceedances form ONE contiguous run, steps 3-69
  - the decile maximum falls monotonically after that, 0.336 -> 0.172
  - the final tenth of the run peaks at 0.172, half the written maxCo

OpenFOAM's adjustable time step sets deltaT at the END of a step from that step's Courant
number, so a uniform initial field always overshoots for the first few steps while the
controller catches up. That is what this is. The coefficients are therefore NOT produced by
a flow that ran above its target throughout, and Section 7.2 must not say they were.

What remains a real defect is the configuration bug: the launcher's `--max-co 0.25` never
reached the solver because the case writer hard-coded 0.35. That is a code defect whether or
not the transient was harmful, and it is fixed.

Read-only. Writes data/gate_g7_courant_profile.json.
"""
from __future__ import annotations

import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
DATA = os.path.join(PROG, "data")
CASE = os.path.join(PROG, "build", "g7_resolution", "mach_0.1_sonicFoam")

COURANT = re.compile(r"Courant Number mean:\s*([0-9.eE+-]+)\s*max:\s*([0-9.eE+-]+)")
MAXCO = re.compile(r"^\s*maxCo\s+([0-9.eE+-]+)\s*;", re.M)


def contiguous_runs(indices):
    """Group sorted 1-based step indices into (start, end) runs."""
    if not indices:
        return []
    out, start, prev = [], indices[0], indices[0]
    for i in indices[1:]:
        if i == prev + 1:
            prev = i
            continue
        out.append((start, prev))
        start = prev = i
    out.append((start, prev))
    return out


def main() -> int:
    with open(os.path.join(CASE, "system", "controlDict"), encoding="utf-8") as fh:
        written = float(MAXCO.search(fh.read()).group(1))

    means, maxes = [], []
    with open(os.path.join(CASE, "log.sonicFoam"), encoding="utf-8",
              errors="replace") as fh:
        for line in fh:
            m = COURANT.search(line)
            if m:
                means.append(float(m.group(1)))
                maxes.append(float(m.group(2)))

    n = len(maxes)
    assert n > 100, n
    over = [i + 1 for i, c in enumerate(maxes) if c > written]
    runs = contiguous_runs(over)
    deciles = [max(maxes[d * n // 10:(d + 1) * n // 10]) for d in range(10)]

    # The correct test for a startup transient: the exceedances are a single contiguous
    # block at the START of the run, and every decile after that block settles. Requiring
    # both conditions means a mid-run excursion, or a scattered tail, still fails.
    single_run = len(runs) == 1
    at_the_start = bool(runs) and runs[0][0] <= 5
    settles = all(deciles[i] >= deciles[i + 1] for i in range(len(deciles) - 1))
    settles = settles and deciles[-1] < written
    transients = single_run and at_the_start and settles

    payload = {
        "purpose": "profile the Courant series instead of quoting its peak, because a peak "
                   "alone cannot distinguish a sustained violation from the startup "
                   "transient of adaptive time stepping",
        "case": CASE.replace(PROG + os.sep, ""),
        "maxCo_written_to_controlDict": written,
        "maxCo_the_launcher_configured": 0.25,
        "n_steps": n,
        "peak_overall": max(maxes),
        "peak_step": maxes.index(max(maxes)) + 1,
        "n_steps_above_written_maxco": len(over),
        "frac_steps_above_written_maxco": len(over) / n,
        "contiguous_runs_above_maxCo": runs,
        "decile_max": deciles,
        "peak_in_final_decile": deciles[-1],
        "verdict": "STARTUP_TRANSIENT" if transients else "SUSTAINED_OVERSHOOT",
        "what_is_still_a_defect": "the launcher's --max-co 0.25 never reached the solver, "
                                  "because CLI/openfoam_mach_sweep.py:84 hard-coded maxCo "
                                  "0.35 into controlDict. That is a configuration defect "
                                  "independent of whether the transient was harmful, and it "
                                  "is fixed.",
        "correction_recorded": "an earlier version of this artefact reported "
                               "SUSTAINED_OVERSHOOT by testing whether all exceedances fell "
                               "within 50 steps. They end at step 69, so a startup transient "
                               "was mislabelled a sustained violation. The test is now "
                               "contiguity plus monotone settling, which is what actually "
                               "distinguishes the two.",
    }

    with open(os.path.join(DATA, "gate_g7_courant_profile.json"), "w",
              encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")

    print("maxCo written %.3f, launcher configured 0.25" % written)
    print("steps %d, peak %.3f at step %d" % (n, max(maxes),
                                              maxes.index(max(maxes)) + 1))
    print("exceedance runs:", runs)
    print("decile maxima:", ["%.3f" % d for d in deciles])
    print("verdict:", payload["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())