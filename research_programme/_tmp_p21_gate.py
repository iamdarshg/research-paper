"""Throwaway: prove a corrupted caption makes the WHOLE verifier fail, exit code and all.

Copies main.tex to a temp file, mutates only the 75-epoch rung, and points V.TEX at the
copy. No tracked file is modified.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, ".")
from gd import verify_numbers as V

src = V.TEX
tmpdir = tempfile.mkdtemp(prefix="p21gate_")
bad = os.path.join(tmpdir, "main.tex")
text = open(src, encoding="utf-8").read()
mutated = text.replace("$0.689$ at 75", "$0.700$ at 75", 1)
assert mutated != text, "the 0.689 rung was not found in the source as expected"
open(bad, "w", encoding="utf-8", newline="\n").write(mutated)

# Child process so the module constants start clean, then override TEX.
driver = r'''
import re, sys
sys.path.insert(0, ".")
from gd import verify_numbers as V
V.TEX = r"%s"
raise SystemExit(V.main())
''' % bad
drv_path = os.path.join(tmpdir, "drive.py")
open(drv_path, "w", encoding="utf-8", newline="\n").write(driver)

print("=== mutated caption through the real main() ===")
r = subprocess.run([sys.executable, drv_path], capture_output=True, text=True)
tail = [ln for ln in (r.stdout + r.stderr).splitlines() if ln.strip()][-4:]
print("\n".join(tail))
print("exit code:", r.returncode)
print("P21 named in output:", "P21" in r.stdout)
shutil.rmtree(tmpdir, ignore_errors=True)
