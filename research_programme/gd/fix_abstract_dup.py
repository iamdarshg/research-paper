"""Remove the duplicate QD sentence and the stray control space left by fix_abstract.py.

fix_abstract.py restored the dropped subject but its replacement string ended with a partial
tail ("It reduces each") that re-stated the sentence it had just completed, so the abstract now
says the same thing twice. It also left a lone `\\` as the last line before \\end{abstract}.

Both are my own edits; this removes them and asserts the abstract reads as prose.
"""
from __future__ import annotations

import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
TEX = os.path.join(PROG, "manuscript", "main.tex")

DUP = (
    "probability one. It reduces each\n"
    "shape to its largest component before measuring, so a fragmented shape and its repair receive\n"
    "identical descriptor vectors and collide in the same archive cell with probability one. The\n"
)
DEDUP = "probability one. The\n"


def main() -> int:
    with open(TEX, encoding="utf-8") as fh:
        text = fh.read()
    before = len(text)

    a = text.index("\\begin{abstract}")
    b = text.index("\\end{abstract}")
    head, abstract, tail = text[:a], text[a:b], text[b:]

    n = abstract.count(DUP)
    assert n <= 1, "the duplicate appears %d times; inspect before editing" % n
    if n == 1:
        abstract = abstract.replace(DUP, DEDUP, 1)

    # Drop a trailing control-space line immediately before \end{abstract}.
    stripped = abstract.rstrip()
    if stripped.endswith("\\"):
        stripped = stripped[:-1].rstrip()
        abstract = stripped + "\n"

    # Post-conditions.
    assert abstract.count("collide in the same archive cell") == 1, (
        "the descriptor sentence still appears more than once")
    assert abstract.count("largest connected component before measuring") == 1
    assert not abstract.rstrip().endswith("\\"), "a stray control space survives"
    assert "audit two validity gates" in abstract
    assert "36.3" in abstract and "0.2642" in abstract

    text = head + abstract + tail
    with open(TEX, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print("abstract de-duplicated: bytes %d -> %d" % (before, len(text)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())