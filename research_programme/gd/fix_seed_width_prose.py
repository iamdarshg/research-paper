"""Replace the two prose sites that misread the within-width variance share.

What was wrong
--------------
The number 57% is right: seed effect (2.2%) plus width x seed interaction
(55.1%) is 57.3% of the total sum of squares, so 57% of the variance really is
*within* a width. But both sites glossed "within width" as "between seeds", and
that names the seed MAIN effect, which is 2.2% -- an order of magnitude off.
What actually fills the within-width share is interaction: the seed that leads at
one width trails at another (seed 1 is 1st at k=2 and k=64 and 3rd at k=4, 16,
32). So the contrast "between seeds, not widths" is not available for this grid
at all, and the abstract's version of it was never measured by any script.

The replacement states the share, separates the two quantities it conflates, and
reports the interaction that explains it. Anchors are matched newline-agnostically
because manuscript/main.tex is CRLF and has flipped before; each must occur
exactly once or the script refuses to write.
"""
from __future__ import annotations

import io
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
TEX = os.path.join(PROG, "manuscript", "main.tex")
DEC = os.path.join(PROG, "data", "seed_width_decomp.json")

D = json.load(open(DEC, encoding="utf-8"))
SH_W = round(100 * D["share_width"])
SH_S = round(100 * D["share_seed"])
SH_I = round(100 * D["share_interaction"])
SH_IN = round(100 * D["share_within_width_of_total_ss"])
sw = D["per_width_seed_swing"]
K = D["widths"]
rank = D["seed_rank_per_width"]
# name the two widths with the largest within-width seed swing, from the data
order = sorted(range(len(sw)), key=lambda i: -sw[i])
k_hi = [K[i] for i in order[:2]]
sw_hi = [round(sw[i], 3) for i in order[:2]]
lead_1 = [K[i] for i in range(len(K)) if rank["1"][i] == 1]
trail_1 = [K[i] for i in range(len(K)) if rank["1"][i] == 3]


def flex(pattern_text):
    """A regex matching `pattern_text` across arbitrary whitespace/newlines."""
    parts = [re.escape(w) for w in pattern_text.split()]
    return re.compile(r"\s+".join(parts))


def sub_once(src, pattern_text, new, label):
    pat = flex(pattern_text)
    hits = list(pat.finditer(src))
    if len(hits) != 1:
        raise SystemExit("%s: anchor matched %d times, need exactly 1" % (label, len(hits)))
    return src[: hits[0].start()] + new + src[hits[0].end():]


ABSTRACT_OLD = (
    r"emits single-component geometry in only $0.52$--$0.85$ of cases across six latent "
    r"widths; $57\%$ of that variance is between seeds, not widths."
)
ABSTRACT_NEW = (
    r"emits single-component geometry in only $0.52$--$0.85$ of cases across six latent "
    r"widths, and over all eighteen (width, seed) cells spans $0.34$--$0.90$. "
    r"$%d\%%$ of that variance is \emph{within} a width rather than across widths, but not "
    r"as a seed effect ($%d\%%$): it is width$\times$seed interaction ($%d\%%$), because the "
    r"seed that leads at one width trails at another." % (SH_IN, SH_S, SH_I)
)

BODY_OLD = (
    r"and the reason is variance: $57\%$ of reconstruction-connectivity variance is "
    r"\emph{within} width, i.e.\ between training seeds (seed spreads of $0.454$ and "
    r"$0.562$ at $k=2$ and $k=4$ against an across-width range of $0.34$)."
)
BODY_NEW = (
    r"and the reason is variance: the width main effect is only $%d\%%$ of "
    r"reconstruction-connectivity variance, while $%d\%%$ is \emph{within} a width. That "
    r"within-width share is not a seed effect---the seed main effect is $%d\%%$---but "
    r"width$\times$seed interaction at $%d\%%$: the seed ranking inverts with width, seed~1 "
    r"leading at $k=%s$ and trailing at $k=%s$ (the largest within-width seed swings are "
    r"$%s$ at $k=%s$ and $%s$ at $k=%s$, against an across-width range of $%s$). "
    r"A width-level summary therefore cannot stand in for the individual cells."
    % (
        SH_W,
        SH_IN,
        SH_S,
        SH_I,
        "$,k=$".join(str(x) for x in lead_1),
        "$,k=$".join(str(x) for x in trail_1),
        sw_hi[0],
        k_hi[0],
        sw_hi[1],
        k_hi[1],
        round(D["width_mean_swing"], 2),
    )
)


def main():
    src = io.open(TEX, encoding="utf-8", newline="").read()
    if ABSTRACT_NEW.split("$")[1][:6] in src and "the seed that leads at one width" in src:
        print("already applied")
        return
    n0 = len(src)
    src = sub_once(src, ABSTRACT_OLD, ABSTRACT_NEW, "abstract")
    src = sub_once(src, BODY_OLD, BODY_NEW, "body")
    io.open(TEX, "w", encoding="utf-8", newline="").write(src)
    print("abstract: %d -> %d chars" % (n0, len(src)))
    print("  within %d%%  seed %d%%  interaction %d%%  width %d%%" % (SH_IN, SH_S, SH_I, SH_W))


if __name__ == "__main__":
    main()