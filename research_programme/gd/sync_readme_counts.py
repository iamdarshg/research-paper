"""Write the README headline counts from the artefacts it describes, as a build step.

WHY THIS IS A BUILD STEP AND NOT A THING I RUN BY HAND
------------------------------------------------------
The README states "`manuscript/main.pdf` -- N pages, N tables, N figures". Each of those was
wrong at some point, and each time the fix was for me to run a script and retype. The page
count changes whenever a paragraph grows, so a manual sync is guaranteed to drift again --
this session alone the PDF went 49 -> 50 pages while I was fixing something else, and the
README was stale within one build.

A number that must be updated whenever anything changes belongs in the build. This is also
what makes the audit's check meaningful: the audit can only require agreement because the
build writes the number from the same measurement the audit takes.

The counting logic is deliberately identical to the audit's so the two cannot disagree.
"""
import io
import os
import re

import pymupdf

PROG = r"D:\CodeProjects\research-paper\research_programme"
MS = os.path.join(PROG, "manuscript")
README = os.path.join(PROG, "README.md")


def float_count(env):
    """Labelled floats plus unlabelled float environments, across main.tex and its inputs."""
    t = io.open(os.path.join(MS, "main.tex"), encoding="utf-8").read()
    alltex = t
    for m in re.findall(r"\\input\{([^}]+)\}", t):
        cand = m if m.endswith(".tex") else m + ".tex"
        fp = os.path.join(MS, cand)
        if os.path.exists(fp):
            alltex += io.open(fp, encoding="utf-8").read()
    labels = set(re.findall(r"\\label\{(%s:[^}]+)\}" % env, alltex))
    packed = len(re.findall(r"\\begin\{%s\*?\}" % env, alltex))
    return max(len(labels), packed)


def sync():
    npages = pymupdf.open(os.path.join(MS, "main.pdf")).page_count
    if npages <= 0:
        raise SystemExit("ERROR: main.pdf reports zero pages; refusing to write 0 to README")
    ntab = float_count("table")
    nfig = float_count("figure")
    if ntab <= 0 or nfig <= 0:
        raise SystemExit("ERROR: counted %d tables / %d figures; a zero count means the "
                         "measurement is broken, not that the paper has no floats"
                         % (ntab, nfig))

    rd = io.open(README, encoding="utf-8").read()
    pat = re.compile(r"(`manuscript/main\.pdf` [\u2014-] )\d+ pages, \d+ tables, \d+ figures\.")
    m = pat.search(rd)
    if not m:
        raise SystemExit("ERROR: the README summary line is not in the expected form, so its "
                         "counts cannot be kept current")
    line = "%s%d pages, %d tables, %d figures." % (m.group(1), npages, ntab, nfig)
    if m.group(0) == line:
        print("README already current: %d pages, %d tables, %d figures"
              % (npages, ntab, nfig))
        return
    io.open(README, "w", encoding="utf-8", newline="\n").write(rd[:m.start()] + line + rd[m.end():])
    print("README updated from the artefacts: %d pages, %d tables, %d figures"
          % (npages, ntab, nfig))


if __name__ == "__main__":
    sync()