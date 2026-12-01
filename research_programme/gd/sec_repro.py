"""Emit the reproducibility appendix's coverage sentence from a measurement.

Reviewer R1 established that the verifier pins a sample of the numbers, not all of them. The
correction states the true fraction, which made those figures typed numbers about the package
itself -- and they drifted twice within one session, because any prose edit changes the
denominator they report. A pinned-but-typed number is still a typed number; the fix is the same
one used everywhere else in this package: measure it and emit the sentence.

Owns exactly one paragraph of manuscript/main.tex, between SENT_A and SENT_B.
"""
import io
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
TEX = os.path.join(PROG, "manuscript", "main.tex")

SENT_A = "\\texttt{gd/verify\\_numbers.py}, which rereads"
SENT_B = "Splits are committed as arrays so every reported number is traceable to"

import sys

sys.path.insert(0, PROG)
from gd import verify_numbers as V  # noqa: E402

DEC = re.compile(r"[0-9]+\.[0-9]+")
KEY = "rereads "
END = "The unit-test suite"
FOOT = "124 of them are pinned"


def strip_coverage(text):
    """Remove the two places that state these figures, so they do not measure themselves."""
    i = text.find(KEY)
    if i >= 0:
        j = text.find(END, i)
        if j >= 0:
            text = text[:i] + text[j:]
    k = text.find(FOOT)
    if k >= 0:
        a = text.rfind("Manuscript produced by", 0, k)
        b = text.find("see Appendix", k)
        if a >= 0 and b >= 0:
            b = text.find("}", b)
            if b >= 0:
                text = text[:a] + text[b + 1:]
    return text


checks = V.build_checks()
n_pins = len(checks)
pinned = set(DEC.findall(" ".join(n for _, n in checks)))
all_tokens = set(DEC.findall(strip_coverage(V.read_tex_tree())))

tex_src = io.open(TEX, encoding="utf-8", newline="").read()
prose_src = strip_coverage(tex_src)
prose_only = "\n".join(ln for ln in prose_src.splitlines()
                       if not ln.lstrip().startswith("\\input{"))
prose_tokens = set(DEC.findall(prose_only))

n_cover = len(pinned & all_tokens)
n_prose = len(pinned & prose_tokens)
pct_all = 100.0 * n_cover / max(1, len(all_tokens))
pct_prose = 100.0 * n_prose / max(1, len(prose_tokens))

# Sanity: the coverage can only be sensible if the denominators are non-trivial and the
# covered count is not larger than either.
assert n_cover > 0 and n_cover <= len(all_tokens), (n_cover, len(all_tokens))
assert n_prose <= len(prose_tokens), (n_prose, len(prose_tokens))
assert n_cover == n_prose, (n_cover, n_prose)

NL = "\r\n" if "\r\n" in tex_src else "\n"

block = NL.join([
    "\\texttt{gd/verify\\_numbers.py}, which rereads %d reported values from the records and" % n_pins,
    "aborts the build if any of them is absent from the manuscript or disagrees with its",
    "record. That check is a \\emph{sample, not a census}, and the distinction matters:",
    "the manuscript contains %d distinct decimal tokens, of which the pin set covers %d" % (len(all_tokens), n_cover),
    "(%.1f\\%%). The remaining %d are covered only by the generator that emits them---a" % (pct_all, len(all_tokens) - n_cover),
    "number typed into a generator is regenerated every build, but a number typed into prose",
    "is not, and a reader should not assume the pin set would catch the latter. We report the",
    "wider denominator; counting prose alone the figure is %d of %d (%.1f\\%%)." % (n_prose, len(prose_tokens), pct_prose),
])

a = tex_src.find(SENT_A)
b = tex_src.find(SENT_B)
if a < 0 or b < 0 or b < a:
    raise SystemExit("cannot locate the coverage paragraph (A at %d, B at %d)" % (a, b))
out = tex_src[:a] + block + NL + tex_src[b:]

# The title footnote quotes the same pin count, in a different sentence, and it drifted too: it
# read 124 while build_checks() had grown to 131. Same measurement, so same owner -- otherwise
# the two places drift independently and only one of them is checked.
_foot = re.search(r"(\d+) of them are pinned", out)
if not _foot:
    raise SystemExit("cannot find the title footnote's pin count; refusing to leave it unowned")
if int(_foot.group(1)) != n_pins:
    out = out[:_foot.start(1)] + str(n_pins) + out[_foot.end(1):]
    print("title footnote pin count %s -> %d" % (_foot.group(1), n_pins))

io.open(TEX, "w", encoding="utf-8", newline="").write(out)
print("coverage paragraph emitted: %d pins, %d/%d tokens (%.1f%%), prose %d/%d (%.1f%%)"
      % (n_pins, n_cover, len(all_tokens), pct_all, n_prose, len(prose_tokens), pct_prose))
