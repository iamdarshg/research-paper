"""Check the sonicfoam artefact's schema, not the source text of everything that mentions it.

The first version of this guard walked every gate_g7*.py and failed on any occurrence of
"reference_area" or "transit_steps". That is the wrong instrument: a string in a source file does
not say which artefact it belongs to. It flagged

  - gate_g7_convergence.py, which defines its own `transit_steps()` and emits its own
    "transit_steps" key in its own artefact;
  - gate_g7_resolution.py and gate_g7_simplefoam.py, which record their own reference areas;
  - sec_gates.py, which reads the RESOLUTION artefact's reference_area, a different artefact;
  - and the one-shot fix scripts, which contain the old text by construction.

What actually matters is the emitted artefact: the renamed fields are present, the old names are
gone, and the values still carry the provenance they were renamed to carry. That is checked
directly, against the JSON, which is the thing a consumer reads.
"""
import io
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(os.path.dirname(HERE), "data", "gate_g7_sonicfoam.json")

d = json.load(io.open(ART, encoding="utf-8"))
problems = []

row = d["rows"][0]
for k in ("lattice_transit_steps", "lattice_transits_run"):
    if k not in row:
        problems.append("row is missing the renamed field %r" % k)
for k in ("transit_steps", "transits_run"):
    if k in row:
        problems.append("row still carries the ambiguous name %r" % k)

sw = d["sweep"]
for k in ("ref_cd_basis_area_NOT_applied", "ref_cd_basis_length_NOT_applied"):
    if k not in sw:
        problems.append("sweep is missing %r" % k)
for k in ("reference_area", "reference_length"):
    if k in sw:
        problems.append("sweep still carries the bare name %r, which reads as an applied input" % k)

# The values must be the ones the source summary recorded, so the rename did not silently
# substitute a default. The area is non-null and the length is the unit length used there.
area = sw.get("ref_cd_basis_area_NOT_applied")
length = sw.get("ref_cd_basis_length_NOT_applied")
if area is None:
    problems.append("the recorded reference area is null; a consumer could not recover the basis")
elif abs(float(area) - 0.27734375) > 1e-9:
    problems.append("reference area changed to %r" % (area,))
if length is None or abs(float(length) - 1.0) > 1e-9:
    problems.append("reference length changed to %r" % (length,))

# A lattice transit is `grid/(M c_s)` steps; at M=0.05, grid 32 that is ~1109 steps, not the
# physical body transit. Assert the magnitude so a later refactor cannot quietly redefine it.
ts = row.get("lattice_transit_steps")
if ts is None or not (900.0 < float(ts) < 1300.0):
    problems.append("lattice_transit_steps is %r, outside the 900-1300 steps expected at "
                    "M=0.05/grid 32" % (ts,))
run = row.get("lattice_transits_run")
if run is None or not (0.5 < float(run) < 1.5):
    problems.append("lattice_transits_run is %r, outside the ~1 transit expected" % (run,))

if problems:
    raise SystemExit("sonicfoam artefact schema:\n  " + "\n  ".join(problems))
print("sonicfoam artefact: renamed fields present, old names gone, values unchanged")
print("  area %r  length %r  lattice_transit_steps %.2f  transits_run %.3f"
      % (area, length, ts, run))