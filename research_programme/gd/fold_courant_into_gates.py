"""Fold the measured Courant overshoot into Section 7.2, in the section's owner script.

Why this script exists rather than a standalone inserter: `gd/sec_gates.py` rewrites
everything from its HEAD to `END_ANCHOR = "\\section{Discussion}"`, so anything written into
that range by another script is deleted on the next build. This was already the cause of two
lost edits. The paragraph therefore has to be emitted by the script that owns the range.

The finding: the committed grid ladder was configured for `--max-co 0.25`, but
`CLI/openfoam_mach_sweep.py:84` hard-coded `maxCo 0.35;` into controlDict, so the solver was
never told the configured value. On top of that, `max_delta_t` is derived from `dx` taken at
the BASE grid spacing while `snappyHexMesh` subdivides surface cells one level, so a refined
cell up to 2x smaller sees up to 2x the prescribed Courant number. The solver's own log peaks
at 0.622 -- 1.78x the 0.35 it was told, and 2.49x the 0.25 the caller meant.

This is a third weakness in the ladder, sitting beside the failed checkMesh and the body-transit
prescription. It is disclosed for the same reason as the other two: a number produced by a flow
that exceeded its own stability target is an indication, not a value.

Idempotent: re-running replaces the block rather than duplicating it.
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
SEC = os.path.join(HERE, "sec_gates.py")

LOAD_ANCHOR = '    sf = load("gate_g7_simplefoam.json")\n'
LOAD_NEW = LOAD_ANCHOR + '''    # Measured Courant numbers: the ladder's own solver log shows the flow exceeded the
    # stability target it was configured for. Optional artefact -- if it is absent the
    # paragraph is skipped rather than narrated from memory.
    try:
        cour = load("gate_g7_courant.json")
    except FileNotFoundError:
        cour = None
'''

PROSE_ANCHOR = '''        A("every grid reached it to within $%.1f\\\\%%$."
          % (100 * res_time["worst_relative_deviation_from_prescription"]))
'''

LEAD_OLD = '''        A("Two things about this ladder are weaknesses, and we report them rather than leaving")
        A("them in a field nobody reads. First, \\\\texttt{checkMesh} \\\\emph{failed} on every grid")
'''
LEAD_NEW = '''        A("Three things about this ladder are weaknesses, and we report them rather than")
        A("leaving them in a field nobody reads. First, \\\\texttt{checkMesh} \\\\emph{failed} on")
        A("every grid")
'''
PROSE_NEW = PROSE_ANCHOR + '''        if cour is not None:
            _crows = [r for r in cour["rows"] if r["peak"] is not None and not r["fatal"]]
            assert len(_crows) == 1, _crows
            _cpeak = _crows[0]["peak"]
            _cwritten = cour["written_to_controldict"]
            _cconf = cour["configured_max_co"]
            assert _cpeak > _cwritten > _cconf, (_cpeak, _cwritten, _cconf)
            A("")
            A("Third, and this one we found only by reading the solver's log rather than")
            A("the summary fields, the flow ran above the Courant number it was configured")
            A("for. The ladder is launched with \\\\texttt{--max-co $%.2f$}, but the case"
              % _cconf)
            A("writer writes \\\\texttt{maxCo $%.2f$} into \\\\texttt{controlDict}, so that"
              % _cwritten)
            A("argument never reaches the solver. On top of that, \\\\texttt{maxDeltaT} is")
            A("derived from the base grid spacing while \\\\texttt{snappyHexMesh} subdivides")
            A("the surface cells one level, so a refined cell up to twice smaller sees up to")
            A("twice the prescribed Courant number. The log peaks at $%.3f$---%.2f times the"
              % (_cpeak, _cpeak / _cwritten))
            A("value the solver was told and %.2f times the value the launch configuration"
              % (_cpeak / _cconf))
            A("implies. A coefficient produced by a flow that exceeded its own stability")
            A("target is, like the rest of this ladder, an indication rather than a value. We")
            A("report the configuration defect rather than silently re-running at a corrected")
            A("setting, because the published column is what a reader comparing against this")
            A("section would use.")
'''


def main() -> int:
    with open(os.path.join(PROG, "data", "gate_g7_courant.json"), encoding="utf-8") as fh:
        cour = json.load(fh)

    rows = cour["rows"]
    survived = [r for r in rows if r["peak"] is not None and not r["fatal"]]
    assert len(survived) == 1, survived
    peak = survived[0]["peak"]
    written = cour["written_to_controldict"]
    configured = cour["configured_max_co"]
    assert abs(written - 0.35) < 1e-12, written
    assert abs(configured - 0.25) < 1e-12, configured
    assert peak > written, (peak, written)
    assert peak > configured, (peak, configured)

    src = open(SEC, encoding="utf-8").read()

    # (a) the loader, after the simpleFoam loader, so both optional artefacts sit together.
    if "_cour = load(" not in src:
        assert src.count(LOAD_ANCHOR) == 1, src.count(LOAD_ANCHOR)
        src = src.replace(LOAD_ANCHOR, LOAD_NEW)

    # (b) the paragraph, immediately after the body-transit sentence.
    if 'A("Third, and this one we found only by reading' not in src:
        assert src.count(PROSE_ANCHOR) == 1, src.count(PROSE_ANCHOR)
        src = src.replace(PROSE_ANCHOR, PROSE_NEW)
        # (c) the count in the lead-in sentence must match the number of weaknesses that
        # follow it. Adding a third weakness without this edit left the section saying
        # "Two things about this ladder are weaknesses" and then listing three.
        assert src.count(LEAD_OLD) == 1, src.count(LEAD_OLD)
        src = src.replace(LEAD_OLD, LEAD_NEW)

    open(SEC, "w", encoding="utf-8").write(src)
    print("folded Courant paragraph into sec_gates.py; peak %.3f written %.2f configured %.2f"
          % (peak, written, configured))
    print("bytes now %d" % len(src))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())