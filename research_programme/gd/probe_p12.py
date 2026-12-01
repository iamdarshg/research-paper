"""Prove P12 can fail, using anchors copied from the file rather than composed by hand.

The first version skipped every case with "anchor x0": the manuscript writes `$1.3\\%$` with dollar
signs and a backslash, and its caveat spans CRLF-terminated line breaks, so anchors written as
`converged there to 1.3` and with `\\n` separators matched nothing. The probe reported the skips
honestly instead of scoring them as catches, which is why the failure was visible.

Here each anchor is located by a unique prefix found in the file, and the span replaced is taken
from the file's own bytes, so no separator or macro has to be guessed.
"""
import hashlib
import io
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

TEX = os.path.join(HERE, "manuscript", "main.tex")
orig = io.open(TEX, "rb").read()
before = hashlib.sha256(orig).hexdigest()
text = orig.decode("utf-8")
NL = "\r\n" if "\r\n" in text else "\n"


def p12():
    for m in list(sys.modules):
        if m.startswith("gd.verify_numbers"):
            del sys.modules[m]
    import gd.verify_numbers as vn
    import re as _re
    body = vn.read_tex_tree()
    lines = [ln for ln in body.split("\n") if not ln.lstrip().startswith("%")]
    flat = _re.sub(r"\s+", " ", "\n".join(lines).replace("$", ""))
    for name, ok, msg in vn.semantic_predicates(flat):
        if name.startswith("P12"):
            return bool(ok), msg
    raise SystemExit("P12 not registered")


def span(start_marker, end_marker):
    """The exact bytes from start_marker through end_marker, as they appear in the file."""
    a = text.index(start_marker)
    b = text.index(end_marker, a) + len(end_marker)
    return text[a:b]


# 1. the two percentages: replace the digit inside the shipped sentence only
low = span("converged there to $1.3", "$1.3")
high = span("and at $M=0.10$ to $0.2", "$0.2")
# 2. the caveat sentence, located by its own boundaries
caveat = span("That test is run on a substituted box", "does not reproduce the shipped")

print("low   :", repr(low))
print("high  :", repr(high))
print("caveat:", repr(caveat[:70]), "...", repr(caveat[-40:]))
assert "$1.3" in low and "$0.2" in high and len(caveat) > 120

CASES = [
    ("drift the low-Mach percentage", low, low.replace("$1.3", "$2.9")),
    ("drift the M=0.10 percentage", high, high.replace("$0.2", "$0.6")),
    ("delete the substituted-box caveat", caveat, "That test establishes the"),
]

caught = 0
try:
    ok, msg = p12()
    print()
    print("%-38s -> %s  %s" % ("baseline", "PASSES" if ok else "FAILS", msg[:112]))
    assert ok, msg

    for label, old, new in CASES:
        n = text.count(old)
        assert n == 1, (label, n)
        io.open(TEX, "w", encoding="utf-8", newline="").write(text.replace(old, new, 1))
        ok2, msg2 = p12()
        caught += (not ok2)
        print("%-38s -> %s  %s" % (label, "CAUGHT" if not ok2 else "MISSED", msg2[:112]))
        io.open(TEX, "wb").write(orig)
finally:
    io.open(TEX, "wb").write(orig)

after = hashlib.sha256(io.open(TEX, "rb").read()).hexdigest()
print()
print("restored:", "OK (byte-identical)" if after == before else "MISMATCH")
print("caught %d/%d" % (caught, len(CASES)))