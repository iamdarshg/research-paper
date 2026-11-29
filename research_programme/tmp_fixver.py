"""Fix two verifier checks that were passing by substring bleed, and retire one.

All three failures the strict verifier found are legitimate:

1. `C14 solidity ablated mean|d|` expected `0.07`; the manuscript says `0.068`.  The old
   substring check passed because `0.07` occurs somewhere else in the document, so this value
   was never actually verified.  Fix: pin it at the precision the prose uses.
2. Same for `C14 sym_score ablated mean|d|` -- `0.02` vs `0.023`.
3. `C18 rate moved | identity` expected `0\\%`.  That figure is no longer offered as evidence:
   the paragraph now says the identity rate is zero *by construction*.  Keeping a check for the
   number while the prose labels it arithmetic would be exactly backwards, so the check is
   replaced by one that pins the disclaimer's presence instead.
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = HERE


def main() -> int:
    p = os.path.join(PROG, "gd", "verify_numbers.py")
    s = open(p, encoding="utf-8").read()
    before = s

    s = s.replace(
        '    checks.append(("C14 solidity ablated mean|d|", f"${sm[\'solidity\']:.2f}$"))',
        '    # 3 dp, matching the prose: the 2 dp version of this check was passing on a\n'
        '    # substring elsewhere in the document and verified nothing.\n'
        '    checks.append(("C14 solidity ablated mean|d|", f"${sm[\'solidity\']:.3f}$"))',
    )
    s = s.replace(
        '    checks.append(("C14 sym_score ablated mean|d|", f"${sm[\'sym_score\']:.2f}$"))',
        '    checks.append(("C14 sym_score ablated mean|d|", f"${sm[\'sym_score\']:.3f}$"))',
    )

    # Retire the identity-rate check unless it was already replaced.
    if "C18 rate moved | identity" in s:
        s = s.replace(
            '    checks.append(("C18 rate moved | identity",\n'
            '                   f"${100.0 * pt[\'mean_rate_moved_when_identity\']:.0f}\\\\%$"))',
            '    # The identity rate is zero by construction and the paper says so; verifying the\n'
            '    # number while the prose calls it arithmetic would certify the wrong thing.  Check\n'
            '    # that the disclaimer is present instead.\n'
            '    checks.append(("C18 identity rate is labelled arithmetic",\n'
            '                   "zero by construction"))',
        )

    if s == before:
        print("no changes made -- check the anchors")
        return 1

    open(p, "w", encoding="utf-8").write(s)
    print("patched verify_numbers.py")
    for probe in ('.3f}$\n    checks.append(("C14 sym_score',
                  'zero by construction',
                  'C18 rate moved | identity'):
        print(f"  {probe[:34]!r:38s} present={probe in s}")
    return 0


if __name__ == "__main__":
    sys.exit(main())