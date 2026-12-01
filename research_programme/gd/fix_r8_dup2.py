"""Remove the duplicated 'produce an error of this size.' left by the R8 patch.

The R8 sentence was inserted before the original continuation instead of after
it, so the clause appears twice and the Reynolds hypothesis lost its own
lead-in. Drop the stale prefix from the Reynolds line.
"""
import os
import py_compile

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "sec_gates.py")
src = open(PATH, encoding="utf-8", newline="").read()

OLD = '    A("produce an error of this size. Reynolds number: holding the'
NEW = '    A("Reynolds number: holding the'

n = src.count(OLD)
print("occurrences of the stale prefix:", n)
assert n == 1, "expected exactly one; got %d" % n

src = src.replace(OLD, NEW)
assert src.count("produce an error of this size.") == 1, (
    "the clause should now appear once, in the corrected under-convergence"
    " sentence; it appears %d times" % src.count("produce an error of this size.")
)

open(PATH, "w", encoding="utf-8", newline="").write(src)
py_compile.compile(PATH, doraise=True)
print("compiles clean; bytes", len(src))