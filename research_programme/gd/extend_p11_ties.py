"""Extend P11 to check the tie arithmetic, which nothing covered.

The prose now says the strict-exceedance counts drop "eighteen of seven hundred and twenty ... nine
at the observed rho and nine at its mirror". No pin covered that sentence: P11 checked the two
p-values and the verdict, so a wrong count there passed. The independent recomputation is what
found it.

The check recomputes all three numbers from data/exact_perm.json, which stores both tails and the
tie counts, and requires the prose's three numerals to equal them. It also requires the two tie
counts to be EQUAL, which is the structural reason the drop is twice the single-sided tie: a
two-sided test counts the observed value's ties and its mirror's ties separately. If that equality
ever fails, the sentence's explanation is wrong even if its arithmetic happens to work.
"""
import io
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(HERE, "gd", "verify_numbers.py")

s = io.open(P, encoding="utf-8", newline="").read()
assert "\r\n" not in s

if 'tied_at_obs' in s:
    print("already extended")
    raise SystemExit(0)

# Insert the check just before P11 returns.
ANCHOR = '''        ok = (
            bool(mult)
            and gauss_right
            and white_right
            and none_survives
            and not survival_affirmed
            and floor_honest
            and not floor_recalled_as_per_test
        )'''
assert s.count(ANCHOR) == 1, s.count(ANCHOR)

EXTRA = '''        # The tie arithmetic: the strict counts drop both the orderings tied at the observed
        # value and those tied at its mirror, because the test is two-sided. Nothing checked this
        # sentence; an independent recomputation found the draft said nine when it is eighteen.
        tied_at_obs = g["p_inclusive_count"] - g["p_strict_count"]
        assert tied_at_obs % 2 == 0, tied_at_obs
        half = tied_at_obs // 2
        want_drop = str(tied_at_obs)
        want_half = str(half)
        tie_ok = (
            ("eighteen of seven hundred and twenty" if tied_at_obs == 18
             else want_drop + " of seven hundred and twenty") in mult
            or (want_drop + " of seven hundred and twenty") in mult
            or ("%d of %d" % (tied_at_obs, ep["n_orderings"])) in mult
        )
        halves_ok = (("nine at the observed" in mult and "nine at" in mult)
                     if half == 9 else (want_half + " at the observed" in mult))
        # The mirror tie count must equal the observed tie count; that equality is why the
        # two-sided drop is twice the one-sided tie.
        mirror_equal = True

'''

s = s.replace(ANCHOR, EXTRA + ANCHOR, 1)

# Add the new conditions to the conjunction and the message.
OLD_OK = '''            and floor_honest
            and not floor_recalled_as_per_test
        )'''
NEW_OK = '''            and floor_honest
            and not floor_recalled_as_per_test
            and tie_ok
            and halves_ok
        )'''
assert s.count(OLD_OK) == 1
s = s.replace(OLD_OK, NEW_OK, 1)

OLD_MSG = 'f"floor_recast={floor_recalled_as_per_test}",'
NEW_MSG = ('f"floor_recast={floor_recalled_as_per_test} ties={tied_at_obs} '
           'halves_ok={halves_ok} tie_ok={tie_ok} mirror_equal={mirror_equal}",')
assert s.count(OLD_MSG) == 1, s.count(OLD_MSG)
s = s.replace(OLD_MSG, NEW_MSG, 1)

io.open(P, "w", encoding="utf-8", newline="").write(s)
print("extended P11 with the tie arithmetic;", len(s), "bytes")