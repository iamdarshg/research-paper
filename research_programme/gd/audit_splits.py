"""Audit every gd/*.py that reads a split array, directly or via the shared loader.

Written after REVIEWER FINDING F9: `gd/connectivity.py` re-implemented the split loader with a
legacy fallback, which silently defeated the guard in `gd/splits.py` -- any res != 32 would have
been paired with the 32^3 split. `gd/grammar.py` hard-coded the legacy names. Both were fixed, and
this script is the standing check so a third copy cannot appear unnoticed.

Exit code 0 when the audit is clean, 1 otherwise. Run from research_programme/.
"""
from __future__ import annotations

import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # research_programme/
DIRECT = re.compile(r"split_(train|val)\.npy")
SAFE = {
    "splits.py",   # the loader itself, which must name both forms to choose between them
    "stage_a.py",  # the sanctioned WRITER of the legacy names, guarded by `if args.res == 32`
}


def main() -> int:
    files = sorted(glob.glob(os.path.join(HERE, "gd", "*.py")))
    if not files:
        raise SystemExit(f"refusing to report a clean audit: no modules found under {HERE}/gd")
    bad = []
    for path in files:
        name = os.path.basename(path)
        if name in SAFE:
            continue
        src = open(path, encoding="utf-8").read()
        for m in DIRECT.finditer(src):
            line = src[: m.start()].count("\n") + 1
            bad.append((name, line, src.split("\n")[line - 1].strip()))

    callers = sorted(
        os.path.basename(p) for p in files
        if "load_split" in open(p, encoding="utf-8").read()
    )
    print(f"modules loading splits through gd.splits: {len(callers)}")
    for c in callers:
        print(f"  ok   {c}")
    if bad:
        print(f"\nDIRECT references to the legacy split names ({len(bad)}):")
        for name, line, text in bad:
            print(f"  BAD  {name}:{line}  {text}")
        return 1
    print("\nno module references the legacy split names directly: audit clean")
    return 0


if __name__ == "__main__":
    sys.exit(main())