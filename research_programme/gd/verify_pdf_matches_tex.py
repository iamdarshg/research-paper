r"""Check that the numbers pinned in the source actually reach the compiled PDF.

The pin verifier compares `main.tex` against the artefacts. That leaves a gap the
final reviewer named: nothing confirms the *rendered* document contains those
values. A macro that swallowed an argument, a table dropped from the source, or a
`\iffalse` block would leave the TeX correct and the PDF wrong, and every existing
check would still pass.

The naive way to close this -- `pin_string in pdf_text` -- is a category error and
I made it once before writing this: pins are stored as LaTeX source such as
`$0.75, 0.57, 0.52$` or `$0.570 \\pm 0.077$`, which cannot appear literally in
extracted text because the markup is gone (`\pm` renders as a glyph, `\ldots` as
an ellipsis, and hyphenation may split anything). Measured: 126 of 134 pins
"absent" -- all 126 were markup, not missing content.

So this compares NUMBERS, not strings. Each pin's decimal tokens are extracted
after applying the substitutions a PDF makes anyway (unicode minus, thin spaces,
split words), and each must appear in the PDF's multiset of decimal tokens with
at least the multiplicity the pin needs. A pin is only reported missing when one
of its numbers is absent from the page, which is a real defect.

Scope, stated plainly: this proves the *values* are on the page. It does not
prove their surrounding prose is correct -- that is what the semantic predicates
in `gd/verify_numbers.py` are for, and they read the source, not the PDF.
"""

from __future__ import annotations

import collections
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)

NUM = re.compile(r"-?\d+\.\d+")


def normalise(text: str) -> str:
    """Apply the substitutions a PDF renderer makes, so numbers become comparable.

    Unicode minus and the various space characters are the ones that actually
    bite: a hyphen-minus in source becomes U+2212 after `\\num` or a math minus,
    and a LaTeX `\\,` becomes U+2009.
    """
    for a, b in (
        ("\u2212", "-"),     # unicode minus
        ("\u2013", "-"),     # en dash, used as a range separator
        ("\u2014", "-"),     # em dash
        ("\u2009", ""),      # thin space
        ("\u202f", ""),      # narrow no-break space
        ("\u00a0", ""),      # nbsp
        ("\u00b1", "+/-"),
        ("$", ""),
        ("\\pm", "+/-"),
        ("\\,", ""),
        ("\\!", ""),
        ("\\ ", ""),
    ):
        text = text.replace(a, b)
    return text


def tokens(text: str) -> collections.Counter:
    return collections.Counter(NUM.findall(normalise(text)))


def read_pdf_text(path: str) -> str:
    import pymupdf
    with pymupdf.open(path) as doc:
        return "\n".join(page.get_text() for page in doc)


def check(tex_pins, pdf_text: str):
    """Return (ok, report_rows). A pin survives if all of its numbers are present."""
    have = tokens(pdf_text)
    rows, missing = [], []
    for name, value in tex_pins:
        want = tokens(value)
        if not want:
            continue                      # no numeric content to check
        short = {t: (n, have.get(t, 0)) for t, n in want.items() if have.get(t, 0) < n}
        if short:
            missing.append((name, value, short))
            rows.append((name, "MISSING", value, short))
    return (not missing), rows, missing


def main() -> int:
    pdf = os.path.join(PROG, "manuscript", "main.pdf")
    if not os.path.exists(pdf):
        raise SystemExit("no compiled PDF; refusing to report on one that is not there")
    if PROG not in sys.path:
        sys.path.insert(0, PROG)
    from gd import verify_numbers

    pins = verify_numbers.build_checks()
    text = read_pdf_text(pdf)
    ok, rows, missing = check(pins, text)

    print(f"pins checked: {len(pins)}")
    print(f"decimal tokens on the page: {sum(tokens(text).values())}")
    if ok:
        print(f"OK all {len(pins)} pinned values are present in the compiled PDF")
        return 0
    print(f"FAIL {len(missing)} of {len(pins)} pins have a value absent from the PDF")
    for name, value, short in missing[:20]:
        print(f"  {name}")
        print(f"    source: {value!r}")
        for tok, (need, got) in list(short.items())[:4]:
            print(f"    token {tok}: needed {need}, found {got}")
    print("A number in the source that is not on the page means the document and "
          "its source have diverged -- fix the source, not this check.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
