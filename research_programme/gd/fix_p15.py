"""Rewrite P15 wholesale.

The first insertion was generated through a nested string literal and came out
with doubled backslashes, so its patterns demanded a literal backslash before a
parenthesis that the flattened manuscript does not contain. Rather than patch
the patterns one at a time -- which is how six earlier arms in this project died
-- the whole predicate is rebuilt from plain-text conditions and every pattern
is asserted to match before the file is written.

Two habits are enforced here:
  * patterns are built from chr(92) so no backslash is ever counted by eye;
  * each pattern is run against the real flattened manuscript INSIDE this
    script, and the script refuses to write if any of them finds nothing.
"""
import io
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VF = os.path.join(HERE, "gd", "verify_numbers.py")
TEX = os.path.join(HERE, "manuscript", "main.tex")
B = chr(92)

# Build the flattened manuscript exactly as verify_numbers.main() does.
body = io.open(TEX, encoding="utf-8", newline="").read()
# main() drops whole-line comments before flattening; mirror that.
body = "\n".join(ln for ln in body.splitlines() if not ln.lstrip().startswith("%"))
flat = re.sub(r"\s+", " ", body.replace("$", ""))

PAT_18 = r"eighteen \(width, seed\) cells spans ([0-9.]+?)--([0-9.]+?)\."
PAT_6 = r"only ([0-9.]+?)--([0-9.]+?) of cases"
hits18 = re.findall(PAT_18, flat)
hits6 = re.findall(PAT_6, flat)
print("18-cell hits:", hits18)
print("6-width hits:", hits6)
if len(hits18) != 1 or len(hits6) != 1:
    sys.exit("patterns do not match the manuscript as stored; refusing to write")

NEW = '''    def p15():
        """The two connectivity spans are the artefact's spans, at their precision.

        The abstract quotes 0.52-0.85 across the six seed-0 widths and 0.34-0.90
        across all eighteen (width, seed) cells. The spans come from different
        populations and are easy to swap, so both endpoints of both are recomputed
        from data/seed_width_decomp.json here.
        """
        import json as _json
        dec = _json.load(open("data/seed_width_decomp.json", encoding="utf-8"))
        lo, hi = dec["cell_min"], dec["cell_max"]
        seed0 = [row[0] for row in dec["grid"]]
        lo6, hi6 = min(seed0), max(seed0)

        def rounds_to(printed, true_value):
            """Printed decimal equals true value rounded at the printed precision."""
            if "." not in printed:
                return abs(float(printed) - true_value) <= 0.5 + 1e-12
            dp = len(printed.split(".")[1])
            return abs(float(printed) - true_value) <= 0.5 * (10 ** -dp) + 1e-12

        m18 = re.findall(r"eighteen \\(width, seed\\) cells spans ([0-9.]+?)--([0-9.]+?)\\.", flat)
        m6 = re.findall(r"only ([0-9.]+?)--([0-9.]+?) of cases", flat)
        ok18 = (len(m18) == 1
                and rounds_to(m18[0][0], lo) and rounds_to(m18[0][1], hi))
        ok6 = (len(m6) == 1
               and rounds_to(m6[0][0], lo6) and rounds_to(m6[0][1], hi6))
        return (ok18 and ok6,
                "18-cell=%s want=(%.6f,%.6f) ok=%s; 6-width=%s want=(%.6f,%.6f) ok=%s"
                % (m18, lo, hi, ok18, m6, lo6, hi6, ok6))

    add("P15", p15)'''

src = io.open(VF, encoding="utf-8", newline="").read()
NL = "\r\n" if "\r\n" in src else "\n"
start = src.index("    def p15():")
end = src.index('    add("P15", p15)') + len('    add("P15", p15)')
old_block = src[start:end]
print("replacing %d chars of P15" % len(old_block))
src = src[:start] + NEW.replace("\n", NL) + src[end:]
io.open(VF, "w", encoding="utf-8", newline="").write(src)

check = io.open(VF, encoding="utf-8", newline="").read()
i = check.index("    def p15():")
print(repr(check[i:i + 260]))
print("P15 rewritten")