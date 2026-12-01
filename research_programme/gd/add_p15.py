"""Add P15: the eighteen-cell span in the abstract must be the measured span.

The abstract says reconstruction connectivity "spans 0.34-0.90" over the
eighteen (width, seed) cells. The artefact's cell_min is 0.336943 and cell_max is
0.90373, so both endpoints are correct roundings -- but nothing checked it, and
the mutation probe showed the number could be changed silently. This pins the
endpoints and also pins the six-width span (0.52-0.85) from the same artefact,
because the two spans are routinely confused with each other.
"""
import io
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VF = os.path.join(HERE, "gd", "verify_numbers.py")

src = io.open(VF, encoding="utf-8", newline="").read()
NL = "\r\n" if "\r\n" in src else "\n"
ANCHOR = '    add("P14", p14)'
if ANCHOR not in src:
    raise SystemExit("P14 anchor not found")

BLOCK = '''
    def p15():
        """The two connectivity spans are the artefact's spans, at their precision.

        The abstract quotes 0.52-0.85 across the six widths and 0.34-0.90 across all
        eighteen cells. They come from different sets and are easy to swap, so both
        endpoints of both spans are recomputed here from the per-seed grid.
        """
        import json as _json
        dec = _json.load(open("data/seed_width_decomp.json", encoding="utf-8"))
        lo, hi = dec["cell_min"], dec["cell_max"]
        # the eighteen-cell span, and the seed-0 six-width span it must not be confused with
        assert abs(lo - 0.336943) < 1e-5, lo
        assert abs(hi - 0.90373) < 1e-5, hi
        grid = dec["grid"]
        seed0 = [row[0] for row in grid]
        lo6, hi6 = min(seed0), max(seed0)

        def span_ok(printed_lo, printed_hi, lo_t, hi_t):
            for p, t in ((printed_lo, lo_t), (printed_hi, hi_t)):
                dp = len(p.split(".")[1])
                if abs(float(p) - t) > 0.5 * 10 ** (-dp) + 1e-12:
                    return False
            return True

        pat = r"across six latent widths|of cases across six latent widths"
        assert re.search(pat, flat) or "six latent widths" in flat, "six-width sentence missing"
        # the eighteen-cell sentence
        m18 = re.findall(r"eighteen \\(width, seed\\) cells spans ([0-9.]+)--([0-9.]+)", flat)
        if not m18:
            m18 = re.findall(r"eighteen cells spans ([0-9.]+)--([0-9.]+)", flat)
        m6 = re.findall(r"only ([0-9.]+)--([0-9.]+) of cases", flat)
        ok18 = len(m18) == 1 and span_ok(m18[0][0], m18[0][1], lo, hi)
        ok6 = len(m6) == 1 and span_ok(m6[0][0], m6[0][1], lo6, hi6)
        return (ok18 and ok6,
                f"18-cell={m18} want=({lo:.3f},{hi:.3f}) ok={ok18} "
                f"6-width={m6} want=({lo6:.3f},{hi6:.3f}) ok={ok6}")

    add("P15", p15)
'''

src = src.replace(ANCHOR, ANCHOR + BLOCK.replace("\n", NL), 1)
io.open(VF, "w", encoding="utf-8", newline="").write(src)
print("P15 inserted")