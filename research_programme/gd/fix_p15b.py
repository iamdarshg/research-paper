"""Second pass on P15: the non-greedy decimal group ate the span.

`([0-9.]+?)--([0-9.]+?)\.` matched ('0.34', '0') on "0.34--0.90." because the
character class includes the period, so the shortest "number" before a period is
the single digit 0. Require a decimal point and at least one digit on each side,
and assert the parsed tuple before writing anything.
"""
import io
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VF = os.path.join(HERE, "gd", "verify_numbers.py")
TEX = os.path.join(HERE, "manuscript", "main.tex")
B = chr(92)

body = io.open(TEX, encoding="utf-8", newline="").read()
body = "\n".join(ln for ln in body.splitlines() if not ln.lstrip().startswith("%"))
flat = re.sub(r"\s+", " ", body.replace("$", ""))

PAT_18 = r"eighteen \(width, seed\) cells spans ([0-9]+\.[0-9]+)--([0-9]+\.[0-9]+)\."
PAT_6 = r"only ([0-9]+\.[0-9]+)--([0-9]+\.[0-9]+) of cases"
h18, h6 = re.findall(PAT_18, flat), re.findall(PAT_6, flat)
print("hits18", h18, "hits6", h6)
if h18 != [("0.34", "0.90")] or h6 != [("0.52", "0.85")]:
    sys.exit("patterns do not extract the real spans; refusing to write")

src = io.open(VF, encoding="utf-8", newline="").read()
for old, new in (
    ('r"eighteen \\(width, seed\\) cells spans ([0-9.]+?)--([0-9.]+?)\\."',
     'r"eighteen \\(width, seed\\) cells spans ([0-9]+\\.[0-9]+)--([0-9]+\\.[0-9]+)\\."'),
    ('r"only ([0-9.]+?)--([0-9.]+?) of cases"',
     'r"only ([0-9]+\\.[0-9]+)--([0-9]+\\.[0-9]+) of cases"'),
):
    if src.count(old) != 1:
        sys.exit("anchor not found exactly once: %r (%d)" % (old, src.count(old)))
    src = src.replace(old, new, 1)

io.open(VF, "w", encoding="utf-8", newline="").write(src)
chk = io.open(VF, encoding="utf-8", newline="").read()
i = chk.index("        m18 = re.findall")
print(repr(chk[i:i + 220]))
print("P15 patterns corrected")