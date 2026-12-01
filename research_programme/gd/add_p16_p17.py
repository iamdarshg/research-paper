"""Add P16 and P17: the two abstract values no pin could see.

The abstract-mutation probe (gd/probe_abstract_mutation.py) mutates each decimal
token in the abstract and asks the shipped verifier. Two survived, i.e. could be
changed to a false value without objection:

  * 0.067 -- the between-configuration spread of the oracle's eighteen cell means.
    P7 only asserts that the prose does not call it a standard error; it never
    recomputes the number, so 0.570 +- 0.067 could drift to 0.068 silently.
  * 1.00  -- the top of the claim that largest-component projection repairs
    arm-mean connectivity to 0.96-1.00 (worst single cell 0.91). Both endpoints
    and the worst cell are in data/repair_all.json and nothing read them back.

Both predicates are built here with every pattern matched against the real
flattened manuscript before the file is written, because six earlier arms in this
project died on a pattern that could never match and reported silence as success.
"""
import io
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VF = os.path.join(HERE, "gd", "verify_numbers.py")
TEX = os.path.join(HERE, "manuscript", "main.tex")

# ---- measure first -------------------------------------------------------
oracle = json.load(open(os.path.join(HERE, "data", "oracle_ci.json"), encoding="utf-8"))
rows = oracle["rows"]
cell_means = [r["A_posterior"]["mean"] for r in rows]
g = sum(cell_means) / len(cell_means)
sd = (sum((x - g) ** 2 for x in cell_means) / (len(cell_means) - 1)) ** 0.5
print("oracle cell-mean grand %.6f sd %.6f n %d" % (g, sd, len(cell_means)))
if abs(g - 0.570385) > 1e-5 or abs(sd - 0.067354) > 1e-5:
    sys.exit("oracle_ci.json no longer yields 0.570/0.067; refusing to write a pin")

rep = json.load(open(os.path.join(HERE, "data", "repair_all.json"), encoding="utf-8"))
rrows = rep["rows"]
by_arm = {}
for r in rrows:
    by_arm.setdefault(r["arm"].split("_s")[0], []).append(r["after"]["frac_single"])
arm_means = [sum(v) / len(v) for v in by_arm.values()]
lo, hi = min(arm_means), max(arm_means)
worst = min(r["after"]["frac_single"] for r in rrows)
print("repair arm-mean %.6f..%.6f worst cell %.6f" % (lo, hi, worst))
if abs(lo - 0.941406) > 1e-5 or abs(hi - 0.994141) > 1e-5 or abs(worst - 0.914062) > 1e-5:
    sys.exit("repair_all.json no longer yields 0.94/0.99/0.91; refusing to write")

# ---- check the prose patterns against the real text ----------------------
body = io.open(TEX, encoding="utf-8", newline="").read()
body = "\n".join(ln for ln in body.splitlines() if not ln.lstrip().startswith("%"))
flat = re.sub(r"\s+", " ", body.replace("$", ""))

P_SPREAD = r"reaches ([0-9]+\.[0-9]+) \\pm ([0-9]+\.[0-9]+) over 432"
P_REPAIR = r"repairs arm-mean connectivity to ([0-9]+\.[0-9]+)--([0-9]+\.[0-9]+) \(worst single cell ([0-9]+\.[0-9]+)\)"
h_s = re.findall(P_SPREAD, flat)
h_r = re.findall(P_REPAIR, flat)
print("spread hits", h_s)
print("repair hits", h_r)
if h_s != [("0.570", "0.067")]:
    sys.exit("spread pattern does not extract the abstract sentence")
if h_r != [("0.96", "1.00", "0.91")]:
    sys.exit("repair pattern does not extract the abstract sentence")

BLOCK = '''
    def p16():
        """The oracle's mean and between-configuration spread, recomputed.

        0.570 +- 0.067 is the mean and standard deviation over the eighteen cell
        means in data/oracle_ci.json -- NOT the pooled spread over 432 draws, which
        is a different and wider quantity. P7 forbids calling 0.067 a standard
        error; this recomputes it, because the mutation probe showed 0.067 could
        be changed with nothing objecting.
        """
        import json as _json
        o = _json.load(open("data/oracle_ci.json", encoding="utf-8"))
        cm = [r["A_posterior"]["mean"] for r in o["rows"]]
        g = sum(cm) / len(cm)
        sd = (sum((x - g) ** 2 for x in cm) / (len(cm) - 1)) ** 0.5
        n = len(cm)
        assert abs(g - 0.570385) < 1e-5 and abs(sd - 0.067354) < 1e-5
        m = re.findall(r"reaches ([0-9]+\\.[0-9]+) \\\\pm ([0-9]+\\.[0-9]+) over 432", flat)
        ok = (len(m) == 1
              and abs(float(m[0][0]) - g) <= 5e-4
              and abs(float(m[0][1]) - sd) <= 5e-4)
        return ok, f"spread={m} want=({g:.6f},{sd:.6f}) over n={n}"

    add("P16", p16)

    def p17():
        """The repair range and its worst cell, from data/repair_all.json.

        Largest-component projection is reported as repairing arm-mean connectivity
        to 0.96-1.00 with a worst single cell of 0.91. Both endpoints are means over
        widths per arm, and the worst cell is a single row; all three are recomputed
        here rather than quoted.
        """
        import json as _json
        r = _json.load(open("data/repair_all.json", encoding="utf-8"))["rows"]
        by = {}
        for x in r:
            by.setdefault(x["arm"].split("_s")[0], []).append(x["after"]["frac_single"])
        am = [sum(v) / len(v) for v in by.values()]
        lo, hi = min(am), max(am)
        worst = min(x["after"]["frac_single"] for x in r)
        m = re.findall(
            r"repairs arm-mean connectivity to ([0-9]+\\.[0-9]+)--([0-9]+\\.[0-9]+) "
            r"\\(worst single cell ([0-9]+\\.[0-9]+)\\)", flat)
        ok = (len(m) == 1
              and abs(float(m[0][0]) - lo) <= 5e-3
              and abs(float(m[0][1]) - hi) <= 5e-3
              and abs(float(m[0][2]) - worst) <= 5e-3)
        return ok, f"repair={m} want=({lo:.6f},{hi:.6f},{worst:.6f})"

    add("P17", p17)
'''

src = io.open(VF, encoding="utf-8", newline="").read()
NL = "\r\n" if "\r\n" in src else "\n"
ANCHOR = '    add("P15", p15)'
if ANCHOR not in src:
    sys.exit("P15 anchor missing")
if 'add("P16", p16)' in src:
    sys.exit("P16 already present")
src = src.replace(ANCHOR, ANCHOR + BLOCK.replace("\n", NL), 1)
io.open(VF, "w", encoding="utf-8", newline="").write(src)
print("P16 and P17 inserted")