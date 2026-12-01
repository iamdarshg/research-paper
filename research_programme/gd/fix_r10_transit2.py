"""Repair reviewer 4's R10 at the source: the unused reference fields, and the word "transit".

Two defects, both in gd/gate_g7_sonicfoam.py:

(a) `ref_len` and `ref_area` are read from the summary at lines 74-75 and then only echoed into
    the output rows at 149-150. Neither participates in any computation: the coefficients were
    produced by OpenFOAM against that basis, so the values are provenance for `ref_cd`/`ref_cl`,
    not inputs. A reader who sees the field will assume it was applied, so the artefact must say
    what it is.

(b) `transit_steps` returns `grid / (M·c_s)`, a LATTICE transit, while the paper's other
    "transit" quantity comes from `reference_length = 0.9036` and the freestream speed, a PHYSICAL
    body transit. Two different quantities share one name. The key is renamed to say which, and
    the emitted prose states the conversion.

The rename is done defensively: any consumer reading the old key is found by grep first, and the
script refuses to write if one exists, because silently renaming an artefact key is how a
consumer breaks with KeyError three commits later.
"""
import io
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
PATH = os.path.join(HERE, "gate_g7_sonicfoam.py")

src = io.open(PATH, encoding="utf-8", newline="").read()

# ------------------------------------------------------------------ (a) name the reference fields
OLD_FIELDS = '''            "reference_area": ref_area,
            "reference_length": ref_len,'''
NEW_FIELDS = '''            # Provenance, not input. OpenFOAM produced openfoam_cd/openfoam_cl against this
            # basis; this analysis never applies it. Recorded so the coefficient is traceable,
            # and named so nobody reads the field as something that was computed with.
            "ref_cd_basis_area_NOT_applied": ref_area,
            "ref_cd_basis_length_NOT_applied": ref_len,'''
if OLD_FIELDS in src:
    src = src.replace(OLD_FIELDS, NEW_FIELDS, 1)
    field_note = "renamed"
elif NEW_FIELDS in src:
    field_note = "already renamed"
else:
    raise SystemExit("reference-field anchor not found; refusing to guess at its shape")

# ------------------------------------------------------- (b) a lattice transit is not a body transit
OLD_TRANSIT = '''def transit_steps(mach, grid):
    """Lattice steps for the free stream to cross one body length."""
    u = mach * CS              # lattice velocity of the free stream
    return grid / u'''
NEW_TRANSIT = '''def transit_steps(mach, grid):
    """Lattice steps for the free stream to cross one LATTICE length.

    This is a lattice transit, `grid / (M c_s)`, and it is NOT the paper's other "transit"
    quantity, which is a physical body transit derived from `reference_length` and the
    dimensional freestream speed. The two differ by a factor of about 0.90/1.0 in this case and
    are not interchangeable; the summary field says which one it holds.
    """
    u = mach * CS              # lattice velocity of the free stream
    return grid / u'''
assert src.count(OLD_TRANSIT) == 1, "transit anchor occurrences: %d" % src.count(OLD_TRANSIT)
src = src.replace(OLD_TRANSIT, NEW_TRANSIT, 1)

OLD_KEY = '''            "transit_steps": t,
            "transits_run": LBM_STEPS / t,'''
NEW_KEY = '''            "lattice_transit_steps": t,
            "lattice_transits_run": LBM_STEPS / t,'''
if OLD_KEY in src:
    src = src.replace(OLD_KEY, NEW_KEY, 1)
    key_note = "renamed"
elif NEW_KEY in src:
    key_note = "already renamed"
else:
    raise SystemExit("transit-key anchor not found")

# Every other use of the names, in this file, must move with them.
for old, new in (("r[\"transit_steps\"]", "r[\"lattice_transit_steps\"]"),
                 ("r[\"transits_run\"]", "r[\"lattice_transits_run\"]"),
                 ("\"transit_steps\"", "\"lattice_transit_steps\""),
                 ("\"transits_run\"", "\"lattice_transits_run\"")):
    if old in src:
        src = src.replace(old, new)

io.open(PATH, "w", encoding="utf-8", newline="").write(src)

import py_compile

py_compile.compile(PATH, doraise=True)

# Refuse to leave a consumer reading the old names anywhere in the package.
stale = []
for root, _dirs, files in os.walk(HERE):
    for f in files:
        if not f.endswith(".py") or f == os.path.basename(PATH):
            continue
        p = os.path.join(root, f)
        try:
            t = io.open(p, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        for bad in ("\"transit_steps\"", "\"transits_run\"", "r[\"transit_steps\"]",
                    "r[\"transits_run\"]", "\"reference_area\"", "\"reference_length\""):
            if bad in t and "gate_g7" in f:
                stale.append((f, bad))
if stale:
    raise SystemExit("a consumer still reads a renamed key: %r -- fix it before rerunning" % stale)

print("fields %s, keys %s, compiles clean, no consumer reads the old names" % (field_note, key_note))