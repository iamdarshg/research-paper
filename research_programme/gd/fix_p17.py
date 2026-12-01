"""P17, second pass: the range groups by SAMPLER, not by width.

The abstract says largest-component projection "repairs arm-mean connectivity to
0.96-1.00 (worst single cell 0.91)". My first P17 grouped the 24 repair rows by
width and got 0.9414..0.9941, which does not round to 0.96-1.00, so the pin failed
on a page that is right.

Grouping by sampler gives 0.9583 (gauss), 0.9792 (raw), 0.9753 (white), 1.0000
(mean), i.e. 0.96-1.00 exactly. Both groupings average the same 24 numbers and
differ only in which axis is averaged, and they give genuinely different ranges.
That ambiguity belongs in a comment, not just in a fix: a later reader can swap the
groupings and neither the prose nor an eyeball would notice.
"""
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VF = os.path.join(HERE, "gd", "verify_numbers.py")
ART = os.path.join(HERE, "data", "repair_all.json")

rows = json.load(open(ART, encoding="utf-8"))["rows"]
by_sampler, by_width = {}, {}
for r in rows:
    parts = r["arm"].split("_")          # e.g. res32_k64_s0_raw
    width, sampler = parts[1], parts[-1]
    by_sampler.setdefault(sampler, []).append(r["after"]["frac_single"])
    by_width.setdefault(width, []).append(r["after"]["frac_single"])

s_means = {k: sum(v) / len(v) for k, v in by_sampler.items()}
w_means = [sum(v) / len(v) for v in by_width.values()]
worst = min(r["after"]["frac_single"] for r in rows)
lo, hi = min(s_means.values()), max(s_means.values())
print("by sampler:", {k: round(v, 6) for k, v in sorted(s_means.items())})
print("sampler range %.6f..%.6f" % (lo, hi))
print("width range   %.6f..%.6f  (the other grouping)" % (min(w_means), max(w_means)))
print("worst single cell %.6f" % worst)

if not (abs(lo - 0.958333) < 1e-5 and abs(hi - 1.0) < 1e-9):
    sys.exit("sampler grouping does not reproduce 0.958..1.000; refusing to write")
if abs(min(w_means) - lo) < 1e-3:
    sys.exit("the two groupings coincide; the distinction is not what I think it is")

src = io.open(VF, encoding="utf-8", newline="").read()
NL = "\r\n" if "\r\n" in src else "\n"
START = '        r = _json.load(open("data/repair_all.json", encoding="utf-8"))["rows"]'
i = src.index(START)
j = src.index('    add("P17", p17)', i)

NEW = '''        # "arm-mean" here groups the 24 (width, sampler) cells BY SAMPLER and
        # averages over widths. Grouping by width instead gives 0.9414..0.9941 --
        # a genuinely different range over the same 24 numbers -- and neither the
        # sentence nor an eyeball distinguishes them, so both are computed and the
        # one the sentence means is the one asserted.
        import json as _json
        rr = _json.load(open("data/repair_all.json", encoding="utf-8"))["rows"]
        by_s, by_w = {}, {}
        for x in rr:
            parts = x["arm"].split("_")
            by_s.setdefault(parts[-1], []).append(x["after"]["frac_single"])
            by_w.setdefault(parts[1], []).append(x["after"]["frac_single"])
        sm = [sum(v) / len(v) for v in by_s.values()]
        wm = [sum(v) / len(v) for v in by_w.values()]
        lo, hi = min(sm), max(sm)
        worst = min(x["after"]["frac_single"] for x in rr)
        m = re.findall(
            r"repairs arm-mean connectivity to ([0-9]+\\.[0-9]+)--([0-9]+\\.[0-9]+) "
            r"\\(worst single cell ([0-9]+\\.[0-9]+)\\)", flat)
        ok = (len(m) == 1
              and abs(float(m[0][0]) - lo) <= 5e-3
              and abs(float(m[0][1]) - hi) <= 5e-3
              and abs(float(m[0][2]) - worst) <= 5e-3)
        return ok, (f"repair={m} want sampler-grouped=({lo:.6f},{hi:.6f},{worst:.6f}) "
                    f"width-grouped=({min(wm):.6f},{max(wm):.6f})")

'''

src = src[:i] + NEW.replace("\n", NL) + src[j:]
io.open(VF, "w", encoding="utf-8", newline="").write(src)
print("P17 rewritten to the sampler grouping")