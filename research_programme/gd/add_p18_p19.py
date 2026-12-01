"""P18 and P19: two true claims that nothing read back.

The body-mutation probe reported these among its silent values, and unlike the
table cells (which a reader can spot-check) they are prose assertions about spread:

  "per-configuration means spanning 0.481 to 0.747 and per-configuration sd of
   0.028--0.055"  -- over the eighteen oracle configurations.
  "median volume retention is 0.999--1.000 at every width" -- for the Gaussian
   oracle, over the six widths.

Both are correct as written when recomputed (0.480794--0.746745, sd
0.028307--0.055239, retention 0.999402--1.000000), which is exactly why they are
worth pinning: a true number that no check defends becomes false the first time an
artefact is regenerated, and nothing would say so.

Each pattern is matched against the real flattened text before the file is written.
"""
import io
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VF = os.path.join(HERE, "gd", "verify_numbers.py")
TEX = os.path.join(HERE, "manuscript", "main.tex")

o = json.load(open(os.path.join(HERE, "data", "oracle_ci.json"), encoding="utf-8"))
cm = [r["A_posterior"]["mean"] for r in o["rows"]]
cs = [r["A_posterior"]["sd"] for r in o["rows"]]
lo, hi = min(cm), max(cm)
slo, shi = min(cs), max(cs)
print("cell means %.6f..%.6f  sd %.6f..%.6f  n=%d" % (lo, hi, slo, shi, len(cm)))

rep = json.load(open(os.path.join(HERE, "data", "repair_all.json"), encoding="utf-8"))["rows"]
g = [x for x in rep if x["arm"].endswith("_gauss")]
rlo = min(x["vol_retained_median"] for x in g)
rhi = max(x["vol_retained_median"] for x in g)
print("gauss median retention %.6f..%.6f over %d widths" % (rlo, rhi, len(g)))

if not (abs(lo - 0.480794) < 1e-5 and abs(hi - 0.746745) < 1e-5):
    sys.exit("cell means no longer 0.481..0.747; refusing to write")
if not (abs(slo - 0.028307) < 1e-5 and abs(shi - 0.055239) < 1e-5):
    sys.exit("cell sds no longer 0.028..0.055; refusing to write")
if not (abs(rlo - 0.999402) < 1e-5 and abs(rhi - 1.0) < 1e-9):
    sys.exit("gauss retention no longer 0.999..1.000; refusing to write")
if len(g) != 6 or len(cm) != 18:
    sys.exit("unexpected population size: %d gauss arms, %d cells" % (len(g), len(cm)))

src = io.open(TEX, encoding="utf-8", newline="").read()
body = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith("%"))
flat = re.sub(r"\s+", " ", body.replace("$", ""))

P_SPAN = r"per-configuration means spanning ([0-9]+\.[0-9]+) to ([0-9]+\.[0-9]+) and per-configuration sd of ([0-9]+\.[0-9]+)--([0-9]+\.[0-9]+)"
P_RET = r"median volume retention is ([0-9]+\.[0-9]+)--([0-9]+\.[0-9]+) at every width"
h1 = re.findall(P_SPAN, flat)
h2 = re.findall(P_RET, flat)
print("span hits", h1)
print("retention hits", h2)
if h1 != [("0.481", "0.747", "0.028", "0.055")]:
    sys.exit("span pattern does not extract the sentence")
if h2 != [("0.999", "1.000")]:
    sys.exit("retention pattern does not extract the sentence (may be table-only)")

BLOCK = '''
    def p18():
        """The oracle's per-configuration span and sd, both endpoints.

        0.481--0.747 and 0.028--0.055 describe the eighteen cell means and their
        standard deviations, not the pooled draw spread (which is 0.077). Nothing
        read either range back before this pin.
        """
        import json as _json
        o = _json.load(open("data/oracle_ci.json", encoding="utf-8"))
        cm = [r["A_posterior"]["mean"] for r in o["rows"]]
        cs = [r["A_posterior"]["sd"] for r in o["rows"]]
        m = re.findall(
            r"per-configuration means spanning ([0-9]+\\.[0-9]+) to ([0-9]+\\.[0-9]+) "
            r"and per-configuration sd of ([0-9]+\\.[0-9]+)--([0-9]+\\.[0-9]+)", flat)
        ok = (len(m) == 1
              and abs(float(m[0][0]) - min(cm)) <= 5e-4
              and abs(float(m[0][1]) - max(cm)) <= 5e-4
              and abs(float(m[0][2]) - min(cs)) <= 5e-4
              and abs(float(m[0][3]) - max(cs)) <= 5e-4)
        return ok, (f"span={m} want=({min(cm):.6f},{max(cm):.6f},"
                    f"{min(cs):.6f},{max(cs):.6f}) over n={len(cm)}")

    add("P18", p18)

    def p19():
        """Median volume retention for the Gaussian oracle, all six widths.

        Pinned because "0.999--1.000" is the strongest cost claim in the repair
        section and no script compared it to data/repair_all.json.
        """
        import json as _json
        rep = _json.load(open("data/repair_all.json", encoding="utf-8"))["rows"]
        g = [x for x in rep if x["arm"].endswith("_gauss")]
        vals = [x["vol_retained_median"] for x in g]
        m = re.findall(
            r"median volume retention is ([0-9]+\\.[0-9]+)--([0-9]+\\.[0-9]+) at every width",
            flat)
        ok = (len(m) == 1
              and abs(float(m[0][0]) - min(vals)) <= 5e-4
              and abs(float(m[0][1]) - max(vals)) <= 5e-4)
        return ok, f"retention={m} want=({min(vals):.6f},{max(vals):.6f}) over {len(vals)} widths"

    add("P19", p19)
'''

s = io.open(VF, encoding="utf-8", newline="").read()
NL = "\r\n" if "\r\n" in s else "\n"
ANCHOR = '    add("P17", p17)'
if 'add("P18", p18)' in s:
    sys.exit("P18 already present")
if ANCHOR not in s:
    sys.exit("P17 anchor missing")
s = s.replace(ANCHOR, ANCHOR + BLOCK.replace("\n", NL), 1)
io.open(VF, "w", encoding="utf-8", newline="").write(s)
compile(io.open(VF, encoding="utf-8").read(), "v", "exec")
print("P18 and P19 inserted; compiles")