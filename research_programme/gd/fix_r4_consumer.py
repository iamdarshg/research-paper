"""Point the R4 disclosure at the renamed sonicfoam fields.

I renamed `reference_area`/`reference_length` in gate_g7_sonicfoam.py to
`ref_cd_basis_*_NOT_applied` (reviewer 4 R10: they are provenance for the coefficient, not an
input the analysis applies). My own R4 disclosure in sec_gates.py still read the old names and
now raises KeyError. This is exactly the breakage the rename guard exists to catch, so it is
being fixed by hand and the guard is re-run afterwards.
"""
import io
import os

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, "sec_gates.py")

s = io.open(P, encoding="utf-8", newline="").read()

OLD = (
    '        ship_ref_a = float(_sw["reference_area"])\n'
    '        ship_ref_l = float(_sw["reference_length"])'
)
NEW = (
    '        # Renamed at the source (reviewer 4 R10): this basis is provenance for the shipped\n'
    '        # coefficient, not an input the analysis applies, and the field name now says so.\n'
    '        ship_ref_a = float(_sw["ref_cd_basis_area_NOT_applied"])\n'
    '        ship_ref_l = float(_sw["ref_cd_basis_length_NOT_applied"])'
)

if OLD not in s:
    if NEW in s:
        print("already patched")
        raise SystemExit(0)
    raise SystemExit("anchor not found; refusing to guess")

s = s.replace(OLD, NEW, 1)
io.open(P, "w", encoding="utf-8", newline="").write(s)

import py_compile

py_compile.compile(P, doraise=True)
print("patched and compiles")