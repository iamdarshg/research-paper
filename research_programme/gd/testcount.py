"""One definition of "how many tests does this package ship".

Three places need the number -- `gd/update_state2.py`, `gd/make_acceptance.py` and
`tests/test_documented_counts.py` -- and they drifted apart twice: once because two
of them counted a working tree that held untracked modules, so the shipped
documents described tests that were not in the commit, and once because one of them
counted a file the other did not.

The rule that removes the ambiguity: count the tests **git tracks**. An untracked
test module is not part of the deliverable, so a document that counts it describes a
tree no reader can obtain. Restricting collection to tracked files makes the number
reproducible from a clean checkout, which is the only tree the documents describe.

If git is unavailable the helper falls back to a plain collection and says so in its
return value, so a caller can choose to be strict.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)


def tracked_test_files(prog: str = PROG) -> list:
    """Tracked files under tests/ that pytest would collect, or [] if git fails."""
    try:
        out = subprocess.run(
            ["git", "-C", prog, "ls-files", "--", "tests/"],
            capture_output=True, text=True, timeout=120,
        )
    except Exception:
        return []
    if out.returncode != 0:
        return []
    files = []
    for line in (out.stdout or "").splitlines():
        line = line.strip()
        if not line.endswith(".py"):
            continue
        base = os.path.basename(line)
        if base.startswith("test_") or base.endswith("_test.py"):
            if os.path.exists(os.path.join(prog, line)):
                files.append(line)
    return sorted(files)


def collected_tests(prog: str = PROG, strict: bool = False):
    """Return (count, source) where source says how the count was obtained."""
    files = tracked_test_files(prog)
    if files:
        cmd = [sys.executable, "-m", "pytest", "--collect-only", "-q"] + files
        source = "tracked"
    else:
        if strict:
            raise SystemExit("no tracked test files found by git; refusing to guess")
        cmd = [sys.executable, "-m", "pytest", "tests/", "--collect-only", "-q"]
        source = "all-on-disk"
    out = subprocess.run(cmd, cwd=prog, capture_output=True, text=True, timeout=900)
    text = (out.stdout or "") + (out.stderr or "")
    # A collection count that differs between platforms is not a fact about the package.
    # The documents pin this number, so when pytest reports skips or errors at collection
    # time, say so instead of quoting a total that excludes them.
    if os.environ.get("TESTCOUNT_EXPLAIN"):
        for line in text.splitlines():
            if any(k in line.lower() for k in ("skip", "error", "collected")):
                print("  [collect] " + line.strip()[:160])
    m = re.search(r"(\d+) tests? collected", text)
    if not m:
        tail = ((out.stdout or "") + (out.stderr or ""))[-1500:]
        raise SystemExit("could not parse a collection count:\n" + tail)
    return int(m.group(1)), source


if __name__ == "__main__":
    n, src = collected_tests(strict=True)
    print("collected %d tests (%s)" % (n, src))