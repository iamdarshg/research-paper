"""Disclose reviewer 4's R4(b): the ladder and the shipped column use different reference bases.

The resolution ladder runs on a substituted geometry (the comparison STL was never committed) with
reference_area 0.1197 / reference_length 0.9036, fixed once for the whole ladder. The shipped
sweep the gate grades records reference_area 0.2773 / reference_length 1.0. So the ladder's Cd is
NOT the same coefficient as the shipped column's, and the sentence "both the reference length and
the reference area are fixed once for the whole ladder, so refinement changes the flow and not the
normalisation" is true of the ladder alone while a reader will read it as covering the audited
comparison too.

The fix states both bases and what follows from them: the ladder establishes the MECHANISM (this
reference is not grid-converged at the shipped step budget) and does not reproduce the shipped
column's absolute values. Numbers are read from the two artefacts and asserted, so a re-run that
changes either basis changes the prose instead of leaving it stale.
"""
import io
import os

HERE = os.path.dirname(os.path.abspath(__file__))

PATH = os.path.join(HERE, "sec_gates.py")
src = io.open(PATH, encoding="utf-8", newline="").read()

OLD = '''        A("reference area are fixed once for the whole ladder, so refinement changes the flow")
        A("and not the normalisation.")
'''

NEW = '''        A("reference area are fixed once for the whole ladder, so refinement changes the flow")
        A("and not the normalisation. That basis is however not the basis of the comparison")
        A("being audited: the ladder fixes a reference area of $%.4f$ and length $%.4f$, while the"
          % (res_ref_a, res_ref_l))
        A("shipped sweep the gate grades records $%.4f$ and $%.3f$. The ladder therefore establishes"
          % (ship_ref_a, ship_ref_l))
        A("the \\\\emph{mechanism}---this reference is not grid-converged at the shipped step")
        A("budget---and does not reproduce the shipped column's absolute values; the two $C_d$")
        A("numbers above are different coefficients and are not to be subtracted from one another.")
'''

assert src.count(OLD) == 1, "anchor occurrences: %d" % src.count(OLD)

# Bind the four numbers from the artefacts, right where res_rows is built, so the prose cannot be
# emitted without them having been read.
LOAD_ANCHOR = '''        res_rows = [r for r in resolution["rows"] if r.get("cd") is not None]'''
LOAD_NEW = '''        res_rows = [r for r in resolution["rows"] if r.get("cd") is not None]
        # The reference basis of the ladder, held fixed across its grids (asserted below so a
        # re-run with a different basis cannot leave the disclosure describing the old one).
        _ra = {round(float(r["reference_area"]), 12) for r in res_rows}
        _rl = {round(float(r["reference_length"]), 12) for r in res_rows}
        assert len(_ra) == 1 and len(_rl) == 1, (_ra, _rl)
        res_ref_a = float(res_rows[0]["reference_area"])
        res_ref_l = float(res_rows[0]["reference_length"])
        # ... and the basis of the shipped sweep it is being compared against.
        _sw = load("gate_g7_sonicfoam.json")["sweep"]
        ship_ref_a = float(_sw["reference_area"])
        ship_ref_l = float(_sw["reference_length"])
        assert (res_ref_a, res_ref_l) != (ship_ref_a, ship_ref_l), (
            "the ladder and the shipped sweep now share a reference basis (%r, %r); the "
            "paragraph's disclosure that they differ would be false" % (res_ref_a, res_ref_l)
        )'''

assert src.count(LOAD_ANCHOR) == 1, "load anchor occurrences: %d" % src.count(LOAD_ANCHOR)

src = src.replace(LOAD_ANCHOR, LOAD_NEW, 1)
src = src.replace(OLD, NEW, 1)

io.open(PATH, "w", encoding="utf-8", newline="").write(src)

import py_compile

py_compile.compile(PATH, doraise=True)
print("patched and compiles clean; bytes", len(src))