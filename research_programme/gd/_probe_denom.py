import json
from fractions import Fraction

d = json.load(open("data/connectivity_all3.json"))
print("=== is frac_single an integer count over 128 (n field) or over 384 (3 seeds)? ===")
bad128 = bad384 = 0
for r in d["rows"]:
    for arm, v in r["gen"].items():
        f = v["frac_single_component"]
        n = v["n"]
        c128 = f * 128
        c384 = f * 384
        ok128 = abs(c128 - round(c128)) < 1e-6
        ok384 = abs(c384 - round(c384)) < 1e-6
        if not ok128:
            bad128 += 1
        if not ok384:
            bad384 += 1
        if not ok128:
            print("k=%-3s %-6s f=%.9f  n_field=%s  x128=%.4f (NON-INT)  x384=%.1f (int=%s)" % (
                r["k"], arm, f, n, c128, c384, ok384))
print()
print("cells where f*128 is non-integer: %d / 24" % bad128)
print("cells where f*384 is non-integer: %d / 24" % bad384)

print()
print("=== empty_frac and ncomp_mean also check ===")
for r in d["rows"]:
    for arm in ("mean", "gauss"):
        v = r["gen"][arm]
        print("k=%-3s %-6s frac=%.9f empty=%.9f  f*384=%.2f  empty*384=%.2f" % (
            r["k"], arm, v["frac_single_component"], v["empty_frac"],
            v["frac_single_component"] * 384, v["empty_frac"] * 384))