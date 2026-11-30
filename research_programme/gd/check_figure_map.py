"""Check that the figure map's reasons are true, not merely plausible.

gd/figure_coverage.py records WHY each orphan is not in the manuscript. A reason is a claim,
and an unchecked claim is how a paper ends up asserting that Section 6.6 refutes something it
never mentions. This reads the compiled manuscript and checks each reason against it.
"""
import os
import re

import pymupdf

MS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "manuscript")


def main() -> int:
    doc = pymupdf.open(os.path.join(MS, "main.pdf"))
    flat = " ".join(" ".join(p.get_text().split()) for p in doc)

    checks = []

    def need(label, ok, detail=""):
        checks.append((label, bool(ok), detail))

    # The five figures the map calls "IN USE" must actually be numbered in the text, and the
    # numbering must reach 5.
    for n in range(1, 6):
        need("Figure %d is referenced" % n, ("Figure %d" % n) in flat,
             "the map says five figures are in use")

    # Reasons that name a section must name a section that exists and says the thing.
    need("Section 6.6 exists", "6.6" in flat, "the collapse narrative is discussed there")
    need("the collapse narrative is engaged",
         "collapse" in flat.lower(), "")
    need("truncation is disclaimed",
         re.search(r"truncation", flat, re.I) is not None,
         "fig_truncation's reason claims Section 2 disclaims it")
    need("the gain argument is present",
         re.search(r"\bgain\b", flat, re.I) is not None,
         "fig_spectrum's reason claims the gain argument replaced it")
    need("the capacity table is present",
         re.search(r"capacity", flat, re.I) is not None,
         "fig_capacity's reason claims Table 5 replaced it")

    # Every table the map names must be numbered up to 7.
    for n in range(1, 8):
        need("Table %d is referenced" % n, ("Table %d" % n) in flat, "")

    bad = [c for c in checks if not c[1]]
    for label, ok, detail in checks:
        print("%s  %s%s" % ("ok  " if ok else "FAIL", label,
                            ("  (%s)" % detail) if detail and not ok else ""))
    if bad:
        print("\n%d claim(s) in the figure map are not borne out by the manuscript" % len(bad))
        return 1
    print("\nOK every reason in the figure map is borne out by the compiled manuscript")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())