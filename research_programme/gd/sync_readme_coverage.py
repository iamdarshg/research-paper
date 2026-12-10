"""Put the README's coverage figures under the same generator as the manuscript's.

ISSUE #54'S THIRD COMPLAINT
---------------------------
The README said "the manuscript carries 603 distinct decimal tokens and the pins cover 94 of
them (15.6%; 94 of 376, or 25.0%, counting prose alone)" while the manuscript itself said
655 tokens / 102 pins / 15.6% / 436 prose / 23.4%. Four numbers hand-typed into the README had
drifted from the figures `gd/sec_repro.py` emits into the manuscript on every build. The
instruction was explicit: do not fix this by copying either string.

HOW THIS AVOIDS A SECOND TRANSCRIPTION
--------------------------------------
The first attempt imported gd.sec_repro to reuse its measurement, which does not work: that
module measures and REWRITES main.tex at import time, so importing it from a second process
would re-emit the paragraph as a side effect of a sync. Instead this reads the four numbers
back out of the coverage paragraph that sec_repro already wrote into the manuscript. The
README then states exactly what the manuscript states, because it is parsed from it rather
than measured a second time. If sec_repro changes its denominators, this follows automatically;
if the sentence structure changes, this fails closed instead of writing a stale number.
"""
import io
import os
import re

PROG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX = os.path.join(PROG, "manuscript", "main.tex")
README = os.path.join(PROG, "README.md")


def manuscript_coverage():
    """Read the four coverage numbers out of the paragraph sec_repro emitted."""
    t = io.open(TEX, encoding="utf-8").read()

    # "the manuscript contains 655 distinct decimal tokens, of which the pin set covers 102
    #  (15.6%)." -- the percentage is written "15.6\%" in LaTeX source.
    m1 = re.search(
        r"the manuscript contains (\d+) distinct decimal tokens, of which the pin set covers "
        r"(\d+)\s*\((\d+\.\d+)\\?%\)", t)
    # "counting prose alone the figure is 102 of 436 (23.4\%)."
    m2 = re.search(
        r"counting prose alone the figure is (\d+) of (\d+)\s*\((\d+\.\d+)\\?%\)", t)
    if not m1 or not m2:
        raise SystemExit("ERROR: the coverage paragraph is not in the expected form in "
                         "main.tex (all-text found=%s, prose found=%s), so the README's "
                         "figures cannot be taken from it" % (bool(m1), bool(m2)))
    n_all, n_cov, pct_all = int(m1.group(1)), int(m1.group(2)), float(m1.group(3))
    n_prose, n_prose_all, pct_prose = int(m2.group(1)), int(m2.group(2)), float(m2.group(3))
    return n_all, n_cov, pct_all, n_prose, n_prose_all, pct_prose


def main():
    n_all, n_cov, pct_all, n_prose, n_prose_all, pct_prose = manuscript_coverage()
    if n_all <= 0 or n_prose_all <= 0:
        raise SystemExit("ERROR: the manuscript reports a zero denominator, so the coverage "
                         "sentence is broken and must not be copied into the README")

    rd = io.open(README, encoding="utf-8").read()
    pat = re.compile(
        r"the manuscript carries \d+ distinct decimal tokens and the pins cover "
        r"\d+ of them \(\d+\.\d+%; \d+ of \d+, or \d+\.\d+%, counting prose alone\)")
    m = pat.search(rd)
    if not m:
        raise SystemExit("ERROR: the README's coverage sentence is not in the expected form, "
                         "so it cannot be kept current")

    new = ("the manuscript carries %d distinct decimal tokens and the pins cover "
           "%d of them (%.1f%%; %d of %d, or %.1f%%, counting prose alone)"
           % (n_all, n_cov, pct_all, n_prose, n_prose_all, pct_prose))

    if m.group(0) == new:
        print("README coverage already matches the manuscript: %d/%d (%.1f%%), prose %d/%d "
              "(%.1f%%)" % (n_cov, n_all, pct_all, n_prose, n_prose_all, pct_prose))
        return

    io.open(README, "w", encoding="utf-8", newline="\n").write(rd[:m.start()] + new + rd[m.end():])
    print("README coverage rewritten from the manuscript: %d/%d (%.1f%%), prose %d/%d (%.1f%%)"
          % (n_cov, n_all, pct_all, n_prose, n_prose_all, pct_prose))


if __name__ == "__main__":
    main()