"""Acceptance criterion 11: prove gd/verify_numbers.py rejects a reintroduced F5 defect.

F5 was the class of error the presence checks could not see: both numbers real and individually
present, the comparison between them false. This probe reintroduces that exact sentence and
requires the verifier to fail. It also re-checks a plain numeric perturbation.

main.tex is restored in a finally block and its hash re-asserted.
"""
import hashlib
import io
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
MAIN = os.path.join(PROG, "manuscript", "main.tex")

src = io.open(MAIN, encoding="utf-8").read()
h0 = hashlib.sha256(src.encode("utf-8")).hexdigest()

# (a) the F5 sentence, restored verbatim in spirit: call the seed-0 k=64 cell a width mean
F5_OLD = ("though it is above the worst reconstruction\nwidth mean ($0.516$ at $k=8$)---an "
          "overlap we state rather than suppress")
F5_NEW = ("still below the worst of the six census widths ($0.728$)---so there is no overlap")

# (b) a plain numeric drift the presence checks are supposed to catch
NUM_OLD = "$0.117$"
NUM_NEW = "$0.217$"

probes = [("F5 relation reintroduced", F5_OLD, F5_NEW),
          ("numeric drift", NUM_OLD, NUM_NEW)]

results = []
try:
    for name, old, new in probes:
        if old not in src:
            results.append({"probe": name, "skipped": "anchor not found"})
            continue
        io.open(MAIN, "w", encoding="utf-8").write(src.replace(old, new, 1))
        p = subprocess.run([sys.executable, os.path.join(PROG, "gd", "verify_numbers.py")],
                           cwd=PROG, capture_output=True, text=True)
        tail = (p.stdout or "").strip().splitlines()
        results.append({"probe": name, "verifier_failed": p.returncode != 0,
                        "tail": tail[-3:]})
        io.open(MAIN, "w", encoding="utf-8").write(src)
finally:
    io.open(MAIN, "w", encoding="utf-8").write(src)

h1 = hashlib.sha256(io.open(MAIN, encoding="utf-8").read().encode("utf-8")).hexdigest()
print(json.dumps(results, indent=1, ensure_ascii=False))
print(f"\nmain.tex restored: {h0 == h1}")
caught = sum(1 for r in results if r.get("verifier_failed"))
print(f"verifier caught {caught}/{len(results)} probes")
sys.exit(0 if (caught == len(results) and h0 == h1) else 1)