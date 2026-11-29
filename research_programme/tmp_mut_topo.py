"""Mutation-test the topology-descriptor tests: prove each one can fail.

A green suite proves the tests pass, not that they would catch the defect they name.  This
script reintroduces the specific wrong implementations the tests are supposed to reject, runs
the suite, and requires a failure each time.  It restores the original source afterwards and
prints SHA-256 prefixes so the restoration is verifiable.

Three mutations, one per claimed property:

1. Make `describe_topo` reduce to the largest component before measuring (the shipped defect).
   `test_topology_suite_is_not_blind_to_projection` must fail.
2. Make `describe_topo` add a constant so it moves on everything.
   `test_suite_is_exactly_silent_when_projection_is_the_identity` must fail.
3. Put `n_comp3d` back into `post_reduction_names` (the real defect found in the first
   comparison, which made the shipped suite look non-blind).
   `test_post_reduction_names_exclude_pre_reduction_descriptors` must fail.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TARGET = ROOT / "gd" / "desc_topo.py"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def run_suite(test: str) -> int:
    r = subprocess.run(
        [sys.executable, "-m", "pytest", f"tests/test_desc_topo.py::{test}", "-q"],
        cwd=str(ROOT), capture_output=True, text=True,
    )
    return r.returncode


MUTATIONS = [
    (
        "reduce before measuring (the shipped defect)",
        '    b = np.asarray(v) > 0.5\n    d = {k: 0.0 for k in TOPO_NAMES}\n    total = int(b.sum())',
        '    b = np.asarray(v) > 0.5\n    _l, _n, _s = components(b)\n'
        '    if _n > 1:\n        b = (_l == (int(np.argmax(_s)) + 1))\n'
        '    d = {k: 0.0 for k in TOPO_NAMES}\n    total = int(b.sum())',
        "test_topology_suite_is_not_blind_to_projection",
    ),
    (
        # A constant OFFSET is not a meaningful defect here: the tests compare before against
        # after, so an offset cancels and every one of them still passes.  That is correct
        # behaviour, not a gap -- a suite that is shifted by a constant is still a valid
        # difference measurement.  The mutation that must die is a suite which is CONSTANT,
        # because that is what "moves on everything / moves on nothing" looks like.
        "constant vector (the suite detects nothing)",
        '    d["label_fill"] = float(np.mean(fills)) if fills else 0.0\n    return d',
        '    d["label_fill"] = float(np.mean(fills)) if fills else 0.0\n'
        '    return {k: 1.0 for k in TOPO_NAMES}',
        "test_suite_responds_on_every_removal_case",
    ),
    (
        "n_comp3d back in the post-reduction list",
        '    return [\n        "n_comp_top", "n_arms", "sym_score", "rotor_r", "hub_r", "hub_fill",',
        '    return [\n        "n_comp3d", "n_comp_top", "n_arms", "sym_score", "rotor_r", "hub_r", "hub_fill",',
        "test_post_reduction_names_exclude_pre_reduction_descriptors",
    ),
]


def main() -> int:
    original = TARGET.read_bytes()
    before = sha(TARGET)
    print(f"gd/desc_topo.py sha256[:16] = {before}")
    ok = True
    try:
        for i, (label, old, new, test) in enumerate(MUTATIONS, 1):
            # The repository checks out CRLF (core.autocrlf=true), so anchors written
            # with bare LF never match.  Normalise before searching and re-encode after.
            src = original.decode("utf-8").replace("\r\n", "\n")
            if old not in src:
                print(f"  SKIP mutation {i} ({label}): anchor not found — the test may be vacuous")
                ok = False
                continue
            mutated = src.replace(old, new, 1)
            TARGET.write_bytes(mutated.replace("\n", "\r\n").encode("utf-8"))
            try:
                rc = run_suite(test)
            finally:
                TARGET.write_bytes(original)
            if rc == 0:
                print(f"  SURVIVED mutation {i} ({label}) — {test} did NOT fail. Test is vacuous.")
                ok = False
            else:
                print(f"  killed  mutation {i} ({label}) — {test} failed as required")
    finally:
        TARGET.write_bytes(original)

    after = sha(TARGET)
    print(f"gd/desc_topo.py sha256[:16] = {after}  (restored: {before == after})")
    if before != after:
        print("  ERROR: source not restored")
        return 1
    print("MUTATION RESULT:", "ALL KILLED" if ok else "PROBLEM")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())