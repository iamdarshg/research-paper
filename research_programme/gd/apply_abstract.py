"""Apply the abstract from its owner generator `gd/shorten_abstract.py`.

The build pipeline regenerates the result sections but never the abstract, so the
corrected literal in `shorten_abstract.py` (R3's named bounds, R4's substituted
geometry and mesh caveat) had no path into `main.tex`. This applies it and asserts
that what landed is what the generator holds, so the two cannot drift silently.
"""

import importlib.util
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX = os.path.join(HERE, "manuscript", "main.tex")

spec = importlib.util.spec_from_file_location(
    "shorten_abstract", os.path.join(HERE, "gd", "shorten_abstract.py")
)
SA = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SA)

NEW = SA.NEW
BEGIN = SA.BEGIN
END = SA.END

src = open(TEX, encoding="utf-8").read()
i = src.index(BEGIN)
j = src.index(END, i)
old = src[i + len(BEGIN): j]

if old.strip() == NEW.strip():
    print("abstract already current; nothing to do")
    sys.exit(0)

# Every correction must be in the text being written, or the generator itself is stale.
for needle in [
    "two of its bounds",
    "discrimination threshold of $0.25$",
    "stable from $0.15$ to $0.40$",
    "substituted geometry",
    "failed \\texttt{checkMesh} on every grid",
    "worst single cell $0.91$",
]:
    assert needle in NEW, "the generator's abstract lacks %r" % needle

out = src[:i + len(BEGIN)] + NEW + src[j:]
open(TEX, "w", encoding="utf-8", newline="").write(out)

check = open(TEX, encoding="utf-8").read()
assert "reduces to one check once calibrated" not in check, "the retracted framing survived"
assert "two of its bounds" in check, "the named bounds did not land"
assert "substituted geometry" in check, "the geometry caveat did not land"

plain = re.sub(r"\\[a-zA-Z]+\{?", "", NEW)
print("abstract applied: %d -> %d chars of source; %d chars as a reader sees it"
      % (len(old), len(NEW), len(plain)))