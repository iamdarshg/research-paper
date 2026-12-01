"""Prove P11 can fail: reintroduce each withdrawn claim and confirm the predicate catches it.

A pin that has never been observed to fail is not known to be a pin. Each case writes a mutated
copy of main.tex, runs the verifier's own semantic_predicates against it, and requires P11 to
report False. The tree is restored from a byte copy in a finally block, and the restore is
verified by hash.

Anchors are taken from the file as it is stored, which is CRLF with the multiplicity sentence's
second half on a single long line; the first version of this probe assumed a line break and its
mutation silently changed nothing, which the "changed nothing" guard caught rather than reporting
a false MISSED.
"""
import hashlib
import io
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

TEX = os.path.join(HERE, "manuscript", "main.tex")
orig = io.open(TEX, "rb").read()
before = hashlib.sha256(orig).hexdigest()
text = orig.decode("utf-8")
NL = "\r\n" if "\r\n" in text else "\n"


def p11():
    for m in list(sys.modules):
        if m.startswith("gd.verify_numbers"):
            del sys.modules[m]
    import gd.verify_numbers as vn
    body = vn.read_tex_tree()
    lines = [ln for ln in body.split("\n") if not ln.lstrip().startswith("%")]
    flat = re.sub(r"\s+", " ", "\n".join(lines).replace("$", ""))
    for name, ok, msg in vn.semantic_predicates(flat):
        if name.startswith("P11"):
            return bool(ok), msg
    raise SystemExit("P11 is not registered")


CASES = [
    # (label, old, new)
    ("C1 drop 'none of the five survives'",
     "\\emph{none} of the five survives: the oracle's",
     "the oracle's"),
    ("C2 restore 'and they do' for raw/white",
     "which is above $0.01$ because the floor of the exact two-sided test,",
     "and they do, because the floor of the exact two-sided test,"),
    ("C3 misuse 'resolution floor'",
     "floor of the exact two-sided test",
     "resolution floor of a six-point permutation test"),
    ("C4 stale strict p with correct verdict",
     "both give $\\rho = -0.94$ at $p = 0.0167$",
     "both give $\\rho = -0.94$ at $p = 0.0028$"),
    ("C5 gauss p reported as strict",
     "$\\rho = -0.83$ gives $p = 0.0583$",
     "$\\rho = -0.83$ gives $p = 0.0333$"),
    ("C6 'while raw and whitened ... which do'",
     "which is above $0.01$ because the floor",
     "which do, because the floor"),
    ("C7 tie count said nine instead of eighteen",
     "eighteen of seven hundred and twenty here, nine at the observed",
     "one of seven hundred and twenty here, nine at the observed"),
]

caught = 0
try:
    ok, msg = p11()
    print("%-44s -> %s  span=%s" % ("baseline (must pass)", "PASSES" if ok else "FAILS",
                                    msg.split()[0]))
    assert ok, "baseline must pass for the probes to mean anything"

    for label, old, new in CASES:
        if text.count(old) != 1:
            print("%-44s -> SKIP  anchor occurs %d times" % (label, text.count(old)))
            continue
        io.open(TEX, "w", encoding="utf-8", newline="").write(text.replace(old, new, 1))
        ok2, msg2 = p11()
        caught += (not ok2)
        print("%-44s -> %s  %s" % (label, "CAUGHT" if not ok2 else "MISSED", msg2[:118]))
        io.open(TEX, "wb").write(orig)
finally:
    io.open(TEX, "wb").write(orig)

after = hashlib.sha256(io.open(TEX, "rb").read()).hexdigest()
print()
print("restored:", "OK (byte-identical)" if after == before else "MISMATCH")
print("caught %d/%d" % (caught, len(CASES)))