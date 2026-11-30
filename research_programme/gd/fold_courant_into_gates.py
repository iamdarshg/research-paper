"""Fold the measured Courant profile into Section 7.2, inside the section's owner script.

Why this script exists rather than a standalone inserter: `gd/sec_gates.py` rewrites
everything from its HEAD to `END_ANCHOR = "\\section{Discussion}"`, so anything written into
that range by another script is deleted on the next build. That has already cost two lost
edits. Text for the range must be emitted by the script that owns it.

What the paragraph now says, and why it changed. The first version quoted the log's peak
Courant number (0.622 against a maxCo of 0.35) as though it characterised the run, and
concluded the published coefficients came from a flow running above its stability target.
Measuring the distribution instead of the maximum showed that reading to be wrong: the
exceedances are one contiguous block over steps 3-69, they never recur, and the decile
maxima fall monotonically to 0.172 -- half the written maxCo. That is the startup transient
of adaptive time stepping from a uniform initial field. The configuration defect is real
(the launcher's --max-co 0.25 never reached the solver, because the case writer hard-coded
0.35, now fixed), but the consequence we first reported was an overclaim.

The block is delimited by sentinels so a later correction replaces it rather than nesting a
second copy -- the failure this repository has hit three times with section text.

Idempotent: re-running rewrites the block in place.
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
SEC = os.path.join(HERE, "sec_gates.py")

LOAD_ANCHOR = '    sf = load("gate_g7_simplefoam.json")\n'
LOAD_NEW = LOAD_ANCHOR + '''    # Courant profile: a real configuration defect, and the correction of our first
    # reading of its consequence. Optional -- if the artefact is absent the paragraph is
    # skipped rather than narrated from memory.
    try:
        prof = load("gate_g7_courant_profile.json")
    except FileNotFoundError:
        prof = None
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

# Sentinels are COMMENTS, not emitted lines. The first version wrapped the block in
# A("@@COURANT-BEGIN@@") / A("@@COURANT-END@@"), which the PDF printed verbatim on page 28 --
# a marker that reaches the reader is not a marker, it is a typo with a long life.
BEGIN = "        # @@COURANT-BEGIN@@"
END = "        # @@COURANT-END@@"

# The superseded paragraph, present in the section from the first fold. It reported the peak
# Courant number as though it characterised the run, which measurement showed to be wrong, so
# it must be DELETED rather than left below the corrected text. Both were visible on page 28,
# the paper contradicting itself two paragraphs apart.
# The dead loader for the peak-only artefact. Once the paragraph reports the profile, the
# section no longer reads `cour`, and a loader for an artefact nothing consumes is a stale
# dependency that will still be present years later.
STALE_LOADER = '''    # Measured Courant numbers: the ladder's own solver log shows the flow exceeded the
    # stability target it was configured for. Optional artefact -- if it is absent the
    # paragraph is skipped rather than narrated from memory.
    try:
        cour = load("gate_g7_courant.json")
    except FileNotFoundError:
        cour = None
'''

STALE_BEGIN = "        if cour is not None:\n"
STALE_MARK = '            A("Third, and this one we found only by reading the solver'
STALE_END = '            A("section would use.")\n'

BLOCK = BEGIN + '''
        if prof is not None:
            _pw = prof["maxCo_written_to_controlDict"]
            _pc = prof["maxCo_the_launcher_configured"]
            _pp = prof["peak_overall"]
            _pdec = prof["decile_max"]
            _pset = prof["peak_in_final_decile"]
            _runs = prof["contiguous_runs_above_maxCo"]
            assert prof["verdict"] == "STARTUP_TRANSIENT", prof["verdict"]
            assert _pp > _pw > _pc, (_pp, _pw, _pc)
            assert len(_runs) == 1 and _runs[0][0] <= 5, _runs
            assert _pset < _pw, (_pset, _pw)
            A("")
            A("Third, we found a configuration defect by reading the solver's log instead of")
            A("its summary fields, and then had to correct our own reading of it. The ladder")
            A("is launched with \\\\texttt{--max-co $%.2f$}, but the case writer hard-codes"
              % _pc)
            A("\\\\texttt{maxCo $%.2f$} into \\\\texttt{controlDict}, so that argument never"
              % _pw)
            A("reaches the solver. That is a real defect and it is fixed. Our first report")
            A("of its consequence was wrong: we quoted the log's peak Courant number,")
            A("$%.3f$, as though it characterised the run. It does not. The exceedances form"
              % _pp)
            A("one contiguous block over steps %d--%d and never recur, and the decile maxima"
              % (_runs[0][0], _runs[0][1]))
            A("fall monotonically from $%.3f$ to $%.3f$ over the final tenth of the run."
              % (_pdec[0], _pdec[-1]))
            A("That is the startup transient of adaptive time stepping from a uniform")
            A("initial field, not a sustained violation: \\\\texttt{adjustTimeStep} sets")
            A("\\\\texttt{deltaT} at the end of a step from that step's Courant number, so a")
            A("uniform field always overshoots for the first few steps while the controller")
            A("catches up. The coefficients were therefore \\\\emph{not} produced by a flow")
            A("running above its target throughout. The paragraph stays because the")
            A("configuration defect is real and the correction is the point: a peak read")
            A("out of a log is not a property of the run.")
''' + END


def _strip_stale_loader(src: str) -> str:
    """Delete the `cour` loader, which nothing reads once the paragraph reports the profile."""
    if STALE_LOADER not in src:
        return src
    assert src.count(STALE_LOADER) == 1, src.count(STALE_LOADER)
    return src.replace(STALE_LOADER, "")


def _strip_stale(src: str) -> str:
    """Delete the superseded peak-based paragraph, if it is still present.

    Guarded by a marker line unique to it rather than by line numbers, and it asserts the
    marker occurs at most once so a future edit cannot silently delete the wrong block.
    """
    if STALE_MARK not in src:
        return src
    assert src.count(STALE_MARK) == 1, src.count(STALE_MARK)
    start = src.index(STALE_BEGIN)
    end = src.index(STALE_END, start) + len(STALE_END)
    # The stale block sits between the corrected paragraph and the next paragraph; removing
    # it must not join the surrounding lines, so keep exactly one blank A("") separator.
    return src[:start] + src[end:]


def _normalise_sentinels(src: str) -> str:
    """Rewrite the old emitted-line sentinels as comments, in place.

    The first version of this script wrapped the block in A("@@COURANT-BEGIN@@") calls, which
    printed the marker into the PDF. Converting them to comments keeps the block locatable
    without emitting anything, and lets the replace path work on a document that still holds
    the old wrapper.
    """
    src = src.replace('        A("@@COURANT-BEGIN@@")', BEGIN)
    src = src.replace('        A("@@COURANT-END@@")', END)
    return src


def _replace_block(src: str) -> str:
    """Replace the sentinel-delimited block in place, or insert it after the anchor."""
    if BEGIN in src:
        i = src.index(BEGIN)
        j = src.index(END, i) + len(END)
        return src[:i] + BLOCK + src[j:]
    assert src.count(PROSE_ANCHOR) == 1, src.count(PROSE_ANCHOR)
    return src.replace(PROSE_ANCHOR, PROSE_ANCHOR + BLOCK + "\n")


def main() -> int:
    with open(os.path.join(PROG, "data", "gate_g7_courant_profile.json"),
              encoding="utf-8") as fh:
        prof = json.load(fh)

    # The prose may only be written if the artefact supports it.
    assert prof["verdict"] == "STARTUP_TRANSIENT", prof["verdict"]
    runs = prof["contiguous_runs_above_maxCo"]
    assert len(runs) == 1 and runs[0][0] <= 5, runs
    assert prof["peak_in_final_decile"] < prof["maxCo_written_to_controlDict"]
    assert prof["peak_overall"] > prof["maxCo_written_to_controlDict"]
    assert prof["maxCo_the_launcher_configured"] < prof["maxCo_written_to_controlDict"]

    src = open(SEC, encoding="utf-8").read()

    if "prof = load(" not in src:
        assert src.count(LOAD_ANCHOR) == 1, src.count(LOAD_ANCHOR)
        src = src.replace(LOAD_ANCHOR, LOAD_NEW)

    src = _strip_stale(src)
    src = _strip_stale_loader(src)
    src = _normalise_sentinels(src)
    src = _replace_block(src)

    # The lead-in count must match the number of weaknesses that follow it. Adding a third
    # weakness without this edit left the section saying "Two things" and listing three.
    if LEAD_OLD in src:
        src = src.replace(LEAD_OLD, LEAD_NEW)

    assert "Two things about this ladder" not in src, "the lead-in count was not updated"
    assert src.count(BEGIN) == 1 and src.count(END) == 1, (src.count(BEGIN), src.count(END))
    # A marker that can reach the reader is not a marker. Both of these were printed on
    # page 28 of the build before this check existed.
    assert 'A("@@COURANT' not in src, "a sentinel is still being emitted as text"
    assert "this one we found only by reading" not in src, "the stale paragraph survived"

    open(SEC, "w", encoding="utf-8").write(src)
    print("folded Courant profile into sec_gates.py; verdict %s, runs %s"
          % (prof["verdict"], runs))
    print("bytes now %d" % len(src))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())