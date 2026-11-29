"""Replace the false "OpenFOAM cannot run here" claim with the corrected finding.

The original text said the CFD gate could not be evaluated because no runnable
OpenFOAM existed on this host. That was wrong: it was inferred from `which` on an
unsourced PATH plus a stale distro name. OpenFOAM 2406 is installed and runs, and
the real reason the gate is unevaluable is different -- the shipped reference is
not grid-converged. This script rewrites the claim in the three places it survives.

Idempotent: each replacement is anchored, counted, and skipped if already applied.
"""
from __future__ import annotations

import io
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)

STALE = (
    "which is not available on this host ",
    "(OpenFOAM has no runnable WSL distribution here).",
)
CORRECTED = (
    "which the shipped sweep did not achieve, and which the reference's own "
    "two grid columns show it did not achieve. OpenFOAM is installed and runs on "
    "this host (Section~\\ref{sec:gates}); the gate fails on the reference's "
    "resolution, not on tool availability."
)


def apply(path: str, pairs: list[tuple[str, str]]) -> int:
    full = os.path.join(PROG, path)
    src = io.open(full, encoding="utf-8").read()
    changed = 0
    for old, new in pairs:
        if old not in src:
            continue
        src = src.replace(old, new, 1)
        changed += 1
    if changed:
        io.open(full, "w", encoding="utf-8").write(src)
    print(f"{path}: {changed} replacement(s)")
    return changed


def main() -> int:
    # claims_gates.py builds a multi-line string; the stale claim spans two literals.
    apply(
        "gd/claims_gates.py",
        [
            (
                'which is not available on this host "\n            "(OpenFOAM has no runnable WSL distribution here).',
                'which the shipped sweep did not achieve, and which the reference\'s "\n            "own two grid columns show it did not achieve. OpenFOAM is installed "\n            "and runs on this host (Section~\\\\ref{sec:gates}); the gate fails on "\n            "the reference\'s resolution, not on tool availability.',
            )
        ],
    )
    apply(
        "gd/make_acceptance.py",
        [
            (
                "reference exists on this host (OpenFOAM has no runnable WSL distribution here), so the",
                "reference exists on this host, so the",
            )
        ],
    )
    apply(
        "gd/patch_acceptance.py",
        [
            (
                "reference exists on this host (OpenFOAM has no runnable WSL distribution here), so the\\n",
                "reference exists on this host, so the\\n",
            )
        ],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())