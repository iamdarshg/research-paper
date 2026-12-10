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
import sys

import pymupdf
# Resolve git from PATH: the Windows installer path hard-coded here made every
# census test fail on any other host, including CI.
import shutil as _shutil
_GIT = _shutil.which("git") or r"D:\Git\cmd\git.exe"


PROG = os.path.dirname(os.path.abspath(__file__))
# The path used to be hard-coded to the authoring tree, so in any other worktree this
# script measured a different repository than the one it was run from - and in the
# isolated release worktree it silently reported the live tree's census.
PROG = os.path.dirname(PROG)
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


def data_file_census():
    """How many files under data/ are tracked, from git rather than from a number typed by hand.

    The README carried "87 of the 112 files in data/ are tracked" in two places, and by the time
    it was read the measurement was 98 of 138. Nothing checked it: the audit checks the numbers
    the *audit* knows about, and this sentence was not one of them.

    Only the *tracked* count is stable enough to publish. The number of files present on disk
    differs between the authoring tree and a fresh clone -- a clone has exactly the tracked ones,
    while the authoring tree also holds derived outputs -- so any sentence of the form "T of P
    files are tracked" is false in one of the two trees. It was: it said 98 of 138 while the clone
    that ships it contains 98 files and no more. The tracked count is the one a reader can check,
    so that is the one stated.
    """
    import subprocess
    r = subprocess.run([_GIT, "-C", PROG, "ls-files", "--", "data/"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("ERROR: git could not list tracked data files: %s" % r.stderr.strip())
    tracked = len([l for l in r.stdout.splitlines() if l.strip()])
    if tracked <= 0:
        raise SystemExit("ERROR: git reports no tracked files under data/, which cannot be right")
    untracked_here = 0
    for root, _dirs, files in os.walk(os.path.join(PROG, "data")):
        untracked_here += len(files)
    untracked_here -= tracked
    if untracked_here < 0:
        raise SystemExit("ERROR: the tracked census (%d) exceeds the files present (%d); the "
                         "measurement is broken" % (tracked, tracked + untracked_here))
    return tracked


def commits_ahead():
    """How far the candidate branch is ahead of main, from git.

    The README said "121 commits ahead of main" and the number became 128 as work continued. A
    reader uses that number to size the change; a stale one misleads about how much there is to
    review, which is the opposite of what the sentence is for.
    """
    import subprocess
    r = subprocess.run([_GIT, "-C", PROG, "rev-list", "--count",
                        "origin/main..HEAD"], capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip().isdigit():
        raise SystemExit("ERROR: cannot count commits ahead of origin/main: %s"
                         % (r.stderr or r.stdout).strip())
    n = int(r.stdout.strip())
    if n <= 0:
        raise SystemExit("ERROR: HEAD is not ahead of origin/main, so the branch is either "
                         "merged or the remote is stale; refusing to write a candidate claim")
    return n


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
        rd = _sync_pin_count(rd)
        _sync_data_census(rd)
        return
    rd = rd[:m.start()] + line + rd[m.end():]
    rd = _sync_pin_count(rd)
    _sync_data_census(rd)
    io.open(README, "w", encoding="utf-8", newline="\n").write(rd)
    print("README updated from the artefacts: %d pages, %d tables, %d figures"
          % (npages, ntab, nfig))


def _sync_pin_count(rd):
    """Keep the README's pinned-value count current. Returns the (possibly rewritten) text.

    Found stale at 134 while the verifier held 135, the morning after a pin was added: the
    manuscript's footnote and `FINAL_ACCEPTANCE.md` are both generated from
    `len(build_checks())`, and the README was the one place the number was typed. A count with
    three owners has two that drift, so the README count is now read from the verifier as well.
    """
    try:
        sys.path.insert(0, PROG)
        from gd.verify_numbers import build_checks
        n_pins = len(build_checks())
    except Exception as exc:                                     # pragma: no cover
        raise SystemExit("ERROR: the pin count could not be read from gd/verify_numbers.py "
                         "(%s); refusing to leave the README's count unverified" % exc)
    pat = re.compile(r"\b\d+ pinned values\b")
    if not pat.search(rd):
        raise SystemExit("ERROR: the README no longer states a pinned-value count, so it "
                         "cannot be kept current")
    out = pat.sub("%d pinned values" % n_pins, rd)
    if out != rd:
        io.open(README, "w", encoding="utf-8", newline="\n").write(out)
        print("README pin count updated: %d" % n_pins)
    else:
        print("README pin count already current: %d" % n_pins)
    return out


def _sync_data_census(rd):
    """Keep both data-census sentences current. Returns the (possibly rewritten) text.

    Both sentences state the *tracked* count only. An "N of M present" sentence cannot be true in
    both the authoring tree and a clone, and the clone is the tree a reader receives.
    """
    tracked = data_file_census()
    new = "%d files under `data/` are tracked" % tracked
    lay = "%d files tracked" % tracked
    pat_a = re.compile(r"\d+ of the \d+ files in `data/` are tracked|\d+ files under `data/` are tracked")
    pat_b = re.compile(r"\d+ of \d+ files tracked|\d+ files tracked")
    if not pat_a.search(rd):
        raise SystemExit("ERROR: the README no longer states the data-file census in the "
                         "expected form; its counts cannot be kept current")
    if not pat_b.search(rd):
        raise SystemExit("ERROR: the README layout block lost its data-file census")
    out = pat_a.sub(new, rd)
    out = pat_b.sub(lay, out)
    if out != rd:
        io.open(README, "w", encoding="utf-8", newline="\n").write(out)
        print("README data census updated: %d tracked" % tracked)
    rd = out
    # The commit distance is deliberately NOT written as a number. A committed literal is stale
    # by construction -- writing it is a commit, which changes it -- so it was 121, then 128,
    # then 129, wrong every time. The README now states the command that measures it, and all
    # this function does is check that the sentence has not regressed to a number.
    n_ahead = commits_ahead()
    pat_c = re.compile(r"is \d+ commits ahead of")
    if pat_c.search(rd):
        raise SystemExit(
            "ERROR: the README states the commit distance as a literal (%r). It cannot be "
            "correct: committing the number changes it. State the command "
            "`git rev-list --count origin/main..HEAD` instead." % pat_c.search(rd).group(0))
    if "git rev-list --count origin/main..HEAD" not in rd:
        raise SystemExit("ERROR: the README no longer tells a reader how to measure how far "
                         "ahead of main the branch is")
    print("README commit distance is stated as a command (%d at this moment)" % n_ahead)
    return rd


if __name__ == "__main__":
    sync()
