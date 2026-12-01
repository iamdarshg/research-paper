"""R10: give "transit" one definition per use, in the generator that owns the text.

The reviewer's finding is that the word names two different units in one paper:
a lattice transit (``N/(M c_s)`` steps) in the hypothesis-refutation paragraph,
and a physical body transit (one body length at the freestream speed) in the
time-budget paragraph. Neither is wrong; using one word for both is.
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


# 1. The time-budget sentence: name the unit and contrast it with the other one.
OLD = (
    '        A("early exit. It is the prescription rather than a step budget that ran out: three")\n'
    '        A("body transits at $M=%.2f$ with a reference length of $%.4f$ give $%.4f$\\\\,s, and"\n'
    '          % (res_mach, res_time["reference_length"], res_time["expected_end_time"]))\n'
)
NEW = (
    '        A("early exit. It is the prescription rather than a step budget that ran out: three")\n'
    '        A("\\\\emph{physical} body transits---each one body length at the freestream"\n'
    '        A("speed, which is a different unit from the lattice transits counted below---at")\n'
    '        A("$M=%.2f$ with a reference length of $%.4f$ give $%.4f$\\\\,s, and"\n'
    '          % (res_mach, res_time["reference_length"], res_time["expected_end_time"]))\n'
)
once(OLD, NEW, "R10 physical transit defined")

# 2. The refutation paragraph: name the lattice unit and say it is a step count.
OLD2 = (
    '    A("as a defect in our own solver, and each hypothesis was killed by its own test. Transit")\n'
    '    A("count: the shipped budget of $1000$ steps is $0.90$ transits at $M=0.05$ but the run is")\n'
)
NEW2 = (
    '    A("as a defect in our own solver, and each hypothesis was killed by its own test.")\n'
    '    A("Lattice transit count, where one lattice transit is $N/(M c_s)$ steps---so unlike")\n'
    '    A("the physical transits above, this unit is a step count in disguise: the shipped")\n'
    '    A("budget of $1000$ steps is $0.90$ lattice transits at $M=0.05$ but the run is")\n'
)
once(OLD2, NEW2, "R10 lattice transit defined")

open(PATH, "w", encoding="utf-8", newline="").write(src)
print("bytes", len(src))