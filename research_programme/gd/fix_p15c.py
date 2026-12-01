"""P15, third pass: the six-width span is over WIDTH MEANS, not over seed 0.

grid is indexed [width][seed], so grid[row][0] is seed 0 and its span is
0.3369-0.8953. The abstract's 0.52-0.85 is the span of the three-seed means per
width, i.e. width_means = [0.7497, 0.5700, 0.5162, 0.5600, 0.8536, 0.6783], whose
min/max are 0.516245/0.853590. The two are genuinely different populations and
the artefact names both (range_6_widths_seed0 versus width_means), so the pin
must read the one the sentence means. Asserting this before writing is the whole
point: my first two attempts encoded an assumption, not a measurement.
"""
import io
import os
import json

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VF = os.path.join(HERE, "gd", "verify_numbers.py")
DEC = os.path.join(HERE, "data", "seed_width_decomp.json")

dec = json.load(open(DEC, encoding="utf-8"))
wm = dec["width_means"]
print("width_means:", wm)
print("span of width means: %.6f .. %.6f" % (min(wm), max(wm)))
print("range_6_widths_seed0:", dec.get("range_6_widths_seed0"))
if not (abs(min(wm) - 0.516245) < 1e-5 and abs(max(wm) - 0.85359) < 1e-5):
    raise SystemExit("width_means are not what the abstract quotes; refusing to write")

src = io.open(VF, encoding="utf-8", newline="").read()
OLD = '''        seed0 = [row[0] for row in dec["grid"]]
        lo6, hi6 = min(seed0), max(seed0)'''
NEW = '''        # grid is [width][seed]; the abstract's six-width span is over the
        # three-seed means per width (width_means), NOT over seed 0
        # (range_6_widths_seed0 is 0.3369-0.8953 and is a different population).
        wm = dec["width_means"]
        lo6, hi6 = min(wm), max(wm)'''
if src.count(OLD) != 1:
    raise SystemExit("seed0 block not found exactly once (%d)" % src.count(OLD))
src = src.replace(OLD, NEW, 1)

OLD2 = '''        The abstract quotes 0.52-0.85 across the six seed-0 widths and 0.34-0.90'''
NEW2 = '''        The abstract quotes 0.52-0.85 across the six widths (three-seed means) and 0.34-0.90'''
if src.count(OLD2) != 1:
    raise SystemExit("docstring anchor not found (%d)" % src.count(OLD2))
src = src.replace(OLD2, NEW2, 1)

io.open(VF, "w", encoding="utf-8", newline="").write(src)
print("P15 now reads width_means")