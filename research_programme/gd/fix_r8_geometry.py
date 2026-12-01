"""R8: disclose that the under-convergence refutation rests on substituted geometry.

The reviewer's finding: the paper licenses "converged to 1.3% / 0.2%" from a
study whose own artefact carries a ``geometry_caveat`` saying a box was
substituted because the shipped comparison STL was never committed. The caveat
lives in the JSON and never reached the sentence that needs it.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "sec_gates.py")
src = open(PATH, encoding="utf-8", newline="").read()


def once(old, new, label):
    global src
    n = src.count(old)
    assert n == 1, "label %s matched %d times" % (label, n)
    src = src.replace(old, new)
    print("ok:", label)


# 1. Load the reopened artefact so the caveat is quoted, not typed.
once(
    '    ref_rows = ref["reference_self_convergence"]\n',
    '    _reop = load("gate_g7_convergence_reopened.json")\n'
    '    assert "never committed" in _reop["geometry_caveat"], (\n'
    '        "the convergence caveat no longer names the missing geometry, so the sentence"\n'
    '        " that cites it would be describing something the artefact does not say"\n'
    '    )\n'
    '    ref_rows = ref["reference_self_convergence"]\n',
    "R8 loader")

# 2. Say which geometry the refutation was run on, in the sentence that uses it.
once(
    '    A("budget of $1000$ steps is $0.90$ lattice transits at $M=0.05$ but the run is")\n'
    '    A("converged there to $1.3\\\\%%$, and at $M=0.10$ to $0.2\\\\%%$, so under-convergence cannot")\n',
    '    A("budget of $1000$ steps is $0.90$ lattice transits at $M=0.05$ but the run is")\n'
    '    A("converged there to $1.3\\\\%%$, and at $M=0.10$ to $0.2\\\\%%$, so under-convergence cannot")\n'
    '    A("produce an error of this size. That test is run on a substituted box, not the")\n'
    '    A("shipped geometry---the comparison STL was never committed---so it establishes the")\n'
    '    A("convergence \\\\emph{mechanism} at a fixed budget and does not reproduce the shipped")\n'
    '    A("column\'s absolute values; the caveat is carried in the artefact it came from. It")\n',
    "R8 substituted geometry")

open(PATH, "w", encoding="utf-8", newline="").write(src)
print("bytes", len(src))