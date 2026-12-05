"""Throwaway probe: which occurrences satisfy P21's token checks?"""
import re
import sys

sys.path.insert(0, ".")
from gd import verify_numbers as V

raw = V.read_tex_tree()
body = "\n".join("" if ln.lstrip().startswith("%") else V.strip_comment(ln)
                 for ln in raw.splitlines())
flat = re.sub(r"\s+", " ", body.replace("$", ""))

for tok in ("0.753", "0.677", "0.706"):
    print(f"\n=== occurrences of {tok} in flat text ===")
    for m in re.finditer(re.escape(tok), flat):
        a = max(0, m.start() - 95)
        b = min(len(flat), m.end() + 95)
        print("  ..." + flat[a:b].strip() + "...")
