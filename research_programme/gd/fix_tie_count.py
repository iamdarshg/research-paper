"""Correct the tie count: the two-sided drop is 18/720, because both mirrors are counted.

The prose said the strict counts "drop the orderings tied with the observed value, which here is
nine of seven hundred and twenty". Nine is the number of orderings whose rho EQUALS the observed
rho; the two-sided test also counts the nine whose rho equals its mirror, so the actual difference
between the inclusive and strict counts is 18:

    inclusive |rho_perm| >= |rho_obs| = 42
    strict    |rho_perm| >  |rho_obs| = 24
    difference                        = 18 = 9 at +rho_obs plus 9 at -rho_obs

The independent recomputation found this; no pin covered it, because P11 checks the two p-values
and the verdict but not the explanation of how the two definitions differ.

Anchors are always written with LF, because they are matched against the newline-normalised body.
The first attempt built the anchor with whatever newline the file used and then matched it against
the normalised text, so a CRLF file could never match.
"""
import io
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX = os.path.join(HERE, "manuscript", "main.tex")

s = io.open(TEX, encoding="utf-8", newline="").read()
NL = "\r\n" if "\r\n" in s else "\n"
body = s.replace("\r\n", "\n")

OLD = ("they drop\nthe orderings tied with the observed value, which here is nine of seven "
       "hundred and twenty,\nand they are the reason that draft could say two of the five "
       "survived.")

NEW = ("they drop the orderings tied with the observed value ---\n"
       "eighteen of seven hundred and twenty here, nine at the observed $\\rho$ and nine at\n"
       "its mirror, since the test is two-sided --- and they are the reason that draft could\n"
       "say two of the five survived.")

if "eighteen of seven hundred" in body:
    print("already corrected")
    raise SystemExit(0)

n = body.count(OLD)
if n != 1:
    i = body.find("they drop")
    print("anchor count:", n, "live text:")
    print(repr(body[i:i + 340]))
    raise SystemExit(1)

body = body.replace(OLD, NEW, 1)
io.open(TEX, "w", encoding="utf-8", newline="").write(body.replace("\n", NL))
print("tie count corrected to 18 (nine at rho_obs, nine at its mirror)")