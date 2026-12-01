"""Add P14: the 25->75 epoch pair must be printed at a precision that re-derives.

The defect P14 guards is narrow and specific. The artefact says the gain is
+0.204861 and +0.003472. The manuscript printed +0.21 and +0.004, so both digits
were rounded UP past the measurement -- visibly wrong to anyone who recomputes,
and wrong in the direction that flatters the dissociation. A presence pin cannot
catch this because "+0.21" is a prefix of "+0.205"; the predicate has to compare
the printed value to the artefact's value at the printed precision.
"""
import io
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VF = os.path.join(HERE, "gd", "verify_numbers.py")

src = io.open(VF, encoding="utf-8", newline="").read()
NL = "\r\n" if "\r\n" in src else "\n"

ANCHOR = '    add("P13", p13)'
if ANCHOR not in src:
    raise SystemExit("anchor for P13 not found")

BLOCK = '''
    def p14():
        """The 25->75 epoch pair is printed at a precision the artefact supports.

        Both printed digits were once rounded up past the measurement: +0.21 for
        +0.204861 and +0.004 for +0.003472. A presence pin cannot see that, because
        "+0.21" is a prefix of "+0.205". So compare numerically at the precision the
        page uses, in both the abstract and the results body.
        """
        import json as _json
        art = _json.load(open("data/capacity_all3.json", encoding="utf-8"))
        cells = {(c["base"], c["epochs"]): c for c in art["cells"]}
        a, b = cells[(12, 25)], cells[(12, 75)]
        gain_r = b["recon_single_mean"] - a["recon_single_mean"]
        gain_o = b["oracle_single_mean"] - a["oracle_single_mean"]
        base_r = a["recon_single_mean"]
        # the artefact values this predicate is about, so a change upstream is loud
        assert abs(gain_r - 0.204861) < 1e-5, gain_r
        assert abs(gain_o - 0.003472) < 1e-5, gain_o
        assert abs(base_r - 0.576389) < 1e-5, base_r

        def printed_value(text, dp):
            """The numeric value of a printed decimal with `dp` places, or None."""
            m = re.fullmatch(r"([+-]?)(\\\\d+)\\\\.(\\\\d{%d})" % dp, text)
            if not m:
                return None
            return float(m.group(1) + m.group(2) + "." + m.group(3))

        def matches(text, actual, dp):
            v = printed_value(text, dp)
            return v is not None and abs(v - actual) < 0.5 * 10 ** (-dp) + 1e-12

        # every printed reconstruction gain in the abstract and the results body
        gm = re.findall(r"moves reconstruction by at most \\\\$([+-]?[0-9.]+)\\\\$", flat)
        om = re.findall(r"moving the oracle by \\\\$([+-]?[0-9.]+)\\\\$", flat)
        body = re.findall(r"moves the oracle by \\\\$([+-]?[0-9.]+)\\\\$ while moving reconstruction by \\\\$([+-]?[0-9.]+)\\\\$", flat)
        base = re.findall(r"from a \\\\$([0-9.]+)\\\\$ base", flat)

        ok_g = all(matches(t, gain_r, len(t.split(".")[1])) for t in gm) if gm else False
        ok_o = all(matches(t, gain_o, len(t.split(".")[1])) for t in om) if om else False
        ok_base = all(matches(t, base_r, len(t.split(".")[1])) for t in base) if base else False
        ok_body = (len(body) == 1
                   and matches(body[0][0], gain_o, len(body[0][0].split(".")[1]))
                   and matches(body[0][1], gain_r, len(body[0][1].split(".")[1])))
        ok = bool(gm) and bool(om) and ok_g and ok_o and ok_base and ok_body
        return (ok, f"abstract recon={gm} oracle={om} body={body} base={base} "
                    f"g_ok={ok_g} o_ok={ok_o} base_ok={ok_base} body_ok={ok_body}")

    add("P14", p14)
'''

src = src.replace(ANCHOR, ANCHOR + BLOCK.replace("\n", NL), 1)
io.open(VF, "w", encoding="utf-8", newline="").write(src)
print("P14 inserted")