r"""Structural sanity gate for main.tex, because PowerShell mangles Python escapes.

Why this exists
---------------
`main.tex` is edited from PowerShell heredocs, and two independent things can silently
corrupt LaTeX through that path:

1. **A double-quoted PowerShell here-string is live.** `` `t `` becomes a TAB, `` `r `` a
   carriage return, `` `0 `` a NUL. Worse, Python's own escapes are applied first: a patch
   script containing ``"\textbf{mean}"`` collapses `\t` to a TAB *in the Python string*, so
   the file receives `TAB + "extbf{mean}"` -- the command loses its backslash and gains a
   control character, and the PDF still compiles because LaTeX reads the tab as space and
   prints the literal word "extbf{mean}". This actually happened to `main.tex` on
   2026-12-05 while fixing a reviewer finding.
2. `\ref` collapsed to CR + "ef{" the same way, which also inserted a paragraph break
   inside a cross-reference.

Both were invisible to `verify_numbers.py` (it strips whitespace and `$`, and it looks for
numbers, not commands) and invisible to the strict presence check. Only the symptom gave
them away: the rendered paragraph read "among	extbf{mean}".

What it checks
--------------
Structural invariants that any escape corruption breaks and that legitimate prose never
breaks: no raw control bytes, no tabs, no lone CR, balanced braces, even dollar count, no
bare command word where a backslash should be, and no doubled `\\_` (which is what `\_`
becomes when a naive unescape is applied to an already-correct file).

Exits non-zero on any failure so it can be a build step. Run it after EVERY edit to
main.tex, and again after any script that rewrites the file.
"""
import re
import sys
import os

PROG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX = os.path.join(PROG, "manuscript", "main.tex")

# Command names that must always be preceded by a backslash. If one appears bare it means
# the backslash was eaten (see the docstring). `textbf` is excluded from the bare-word check
# because it also appears inside \texttt{...} argument text legitimately? No -- it does not;
# \texttt does not contain "textbf". Keep the full list.
BARE = ("textbf", "texttt", "textit", "emph", "ref", "label", "cite", "frac",
        "mathrm", "section", "subsection", "times", "toprule", "midrule", "bottomrule")

# (phrase, why) pairs the manuscript must not contain.
BANNED_TERMS = [
    ("singly connected",
     "Section 3 says this phrase is avoided: in topology it means beta_1 = 0, the "
     "opposite of the measured property. Use 'a single 26-connected component'."),
]


def main():
    raw = open(TEX, "rb").read()
    txt = raw.decode("utf-8")
    problems = []

    bad_bytes = sorted({b for b in raw if b < 32 and b not in (9, 10, 13)})
    if bad_bytes:
        problems.append("raw control bytes present: %r" % bad_bytes)

    n_tab = raw.count(b"\t")
    if n_tab:
        idx = [i for i, ch in enumerate(txt) if ch == "\t"][:5]
        problems.append("%d TAB character(s), e.g. at %r" % (n_tab, idx))

    lone_cr = sum(1 for i in range(len(txt) - 1) if txt[i] == "\r" and txt[i + 1] != "\n")
    if lone_cr:
        problems.append("%d lone CR (a collapsed \\r escape)" % lone_cr)

    if txt.count("{") != txt.count("}"):
        problems.append("braces unbalanced: %d { vs %d }" % (txt.count("{"), txt.count("}")))
    if txt.count("$") % 2:
        problems.append("odd number of $ (%d): an escape ate one" % txt.count("$"))

    # a bare command word: not preceded by a backslash, not part of a longer word
    pat = re.compile(r"(?<![\\A-Za-z])(%s)\s*\{" % "|".join(BARE))
    bare = [m.group(1) for m in pat.finditer(txt)]
    if bare:
        first = pat.search(txt)
        problems.append("%d bare command word(s) %r, first at char %d"
                        % (len(bare), sorted(set(bare)), first.start()))

    # A term the manuscript declares it avoids must not appear anywhere in it. Section 3
    # states "'singly connected' is avoided deliberately ... in topology that phrase normally
    # means beta_1 = 0, which is the opposite of what we measure", and a table caption still
    # used the phrase ten pages later. Twice now a front-matter fix and a body sentence have
    # disagreed about the same term, so the disagreement is a build failure rather than a
    # thing to notice on the page.
    # NOTE: matched with FLEXIBLE WHITESPACE, not as a raw substring. main.tex is hard-wrapped,
    # so a raw `txt.count(phrase)` misses every occurrence that straddles a line break -- the
    # first version of this check did exactly that, the same way the 0.077 arm missed a LaTeX
    # sequence and reported green. A quoted mention is legitimate: the definitional paragraph in
    # Section 3 must be able to name the phrase while saying it is avoided, so TeX-quoted
    # occurrences (``...'') are excused and everything else fails.
    for phrase, why in BANNED_TERMS:
        words = [re.escape(w) for w in phrase.split()]
        pat_term = re.compile(r"\b%s\b" % r"\s+".join(words))
        bad_hits = []
        for m in pat_term.finditer(txt):
            if "``" in txt[max(0, m.start() - 3): m.start()]:
                continue  # the definitional paragraph naming the phrase it avoids
            bad_hits.append(m.start())
        if bad_hits:
            line = txt.count("\n", 0, bad_hits[0]) + 1
            problems.append("%r appears %d time(s) unquoted, first at line %d: %s"
                            % (phrase, len(bad_hits), line, why))

    # doubled backslash-underscore: correct TeX is \_, damaged is \\_
    if "\\\\_" in txt:
        problems.append("doubled \\\\_ found (%d times): an already-escaped _ was re-escaped"
                        % txt.count("\\\\_"))

    if problems:
        print("PATCH GUARD FAILED for %s" % TEX)
        for p in problems:
            print("  - " + p)
        print("\nThis file was probably written through a PowerShell double-quoted here-string")
        print("or a Python string with unescaped backslashes. Repair the bytes, then re-run.")
        return 1

    print("patch guard OK: %d bytes, %d lines, braces balanced, no control bytes, "
          "no bare commands" % (len(raw), txt.count("\r\n") + 1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
