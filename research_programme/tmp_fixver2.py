"""Pin each C14 ablation mean at the precision the prose actually uses.

The prose says: rotor radius 1.04 and 15.95, arm width 6.14 and 134.2, arm count 0.58 and 11,
solidity 0.068 and 1.90, symmetry score 0.023 and 0.75.  Two of those are 3 dp while the rest
are 2 dp, and the single `.2f` format happened to produce `0.07` and `0.02`, which occur
elsewhere in the document -- so the old check passed without verifying anything.  The strict
verifier caught it.
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = HERE

OLD = """        for k in ("rotor_r", "arm_width", "n_arms", "solidity", "sym_score"):
            checks.append((f"C14 {k} ablated mean|d|",
                           f"${a['no_reduction'][k]['mean_abs_delta']:.2f}$"))"""

NEW = """        # Precision per key, matching the prose.  A single `.2f` produced 0.07 for solidity
        # and 0.02 for symmetry, both of which exist elsewhere in the document, so those two
        # checks were passing on substrings and verifying nothing (found by the strict
        # verifier).
        for k, dp in (("rotor_r", 2), ("arm_width", 2), ("n_arms", 2),
                      ("solidity", 3), ("sym_score", 3)):
            checks.append((f"C14 {k} ablated mean|d|",
                           f"${a['no_reduction'][k]['mean_abs_delta']:.{dp}f}$"))"""


def main() -> int:
    p = os.path.join(PROG, "gd", "verify_numbers.py")
    s = open(p, encoding="utf-8").read()
    if OLD not in s:
        print("anchor not found")
        return 1
    s = s.replace(OLD, NEW, 1)
    open(p, "w", encoding="utf-8").write(s)
    print("patched per-key precision")
    return 0


if __name__ == "__main__":
    sys.exit(main())