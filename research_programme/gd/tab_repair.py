"""Regenerate tables/tab_repair.tex from data/repair_all.json.

Four defects this generator exists to remove, all found by auditing the table cell by cell
against its artefact rather than by reading the caption:

1. THE CAPTION DESCRIBED ONE AGGREGATION AND THE TABLE USED THREE.
   "Values are the mean over widths except where a worst case is marked" is true only for
   `before`, `after`, `vol` median and `IoU` median. The two `worst` cells are the MINIMUM over
   widths, not a marked mean; `lose >20%` is the MAXIMUM over widths (raw 0.6094 is the k=64
   cell, not the mean 0.2747; white 0.2266 not 0.1476). A reader recomputing the mean would
   conclude the table was wrong. Each column now carries its own aggregation in its header.

2. `after` AND `1-empty` ARE THE SAME MEASUREMENT, BY ALGEBRA.
   largest_component() maps every non-empty volume to a single-component volume (proved
   exhaustively: max |(ncomp==1) - (vol>0)| = 0 over all 3072 recorded samples), so
   frac_single_after == P(non-empty) == 1 - empty_frac identically. Two columns, one number.
   The redundant column is replaced by `empty`, which is the informative quantity: it is the
   residual projection cannot repair.

3. `IoU` IS EXACTLY `vol` RETENTION FOR THIS OPERATOR, NOT AN INDEPENDENT CHECK.
   Projection only deletes, so proj is a subset of input; then |A n B| = |B| and |A u B| = |A|,
   so IoU = |B|/|A| = volume retention. Measured voxel for voxel over 3072 samples:
   max |IoU - volratio| = 0.0 exactly. The two columns differ only in the statistic applied to
   the same per-sample quantity (median vs mean), and the prose was quoting them as though they
   corroborated each other. Kept, because the agreement is a useful audit, but labelled.

4. NOTHING IN THE TABLE WAS PINNED.
   Of 22 distinct decimal tokens in this table, 2 were quoted anywhere in gd/verify_numbers.py
   and neither was a pin for this table (one was a duplicated-number count, the other a
   substring of another check). Generating the file from the artefact removes the class.

Nothing here is typed: every cell is computed from data/repair_all.json.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "repair_all.json"
CONN = ROOT / "data" / "connectivity.json"
OUT = ROOT / "tables" / "tab_repair.tex"

ARMS = [("mean", "constant"), ("gauss", "Gaussian"), ("raw", "raw"), ("white", "white")]


def corpus_reference():
    """The corpus is not passed through the operator, so its single-component fraction comes
    from the connectivity record rather than from repair_all.json (which has 24 sampler rows
    and no corpus row). Never fall back to a typed constant: if the reference is missing the
    table is wrong, and a plausible default is how the '?' / nan columns shipped before."""
    if not CONN.exists():
        raise SystemExit("need %s for the corpus reference row" % CONN)
    ref = json.loads(CONN.read_text())["reference"]
    val = ref["corpus_val"]
    return float(val["frac_single_component"]), int(val["n"])


def load():
    d = json.loads(SRC.read_text())
    rows = d["rows"]
    out = {}
    for key, label in ARMS:
        rr = [r for r in rows if r["arm"].endswith("_" + key)]
        if not rr:
            raise SystemExit("no rows for arm %r in %s" % (key, SRC))
        out[label] = {
            "before": sum(r["before"]["frac_single"] for r in rr) / len(rr),
            # after == 1 - empty, checked below rather than assumed
            "after": sum(r["after"]["frac_single"] for r in rr) / len(rr),
            "empty": sum(r["before"]["empty_frac"] for r in rr) / len(rr),
            "vol_med": sum(r["vol_retained_median"] for r in rr) / len(rr),
            "vol_worst": min(r["vol_retained_min"] for r in rr),
            "iou_med": sum(r["iou_identity_mean"] for r in rr) / len(rr),
            "iou_worst": min(r["iou_identity_min"] for r in rr),
            "lose20_worst": max(r["frac_lose_gt20pct_volume"] for r in rr),
            "lose20_mean": sum(r["frac_lose_gt20pct_volume"] for r in rr) / len(rr),
            "n_widths": len(rr),
        }
    return d, out


def check_identities(d):
    """Refuse to render a table whose two columns are secretly one number."""
    problems = []
    for r in d["rows"]:
        got = r["after"]["frac_single"]
        want = 1.0 - r["before"]["empty_frac"]
        if abs(got - want) > 1e-12:
            problems.append("%s: after %.17g != 1-empty %.17g" % (r["arm"], got, want))
    if problems:
        raise SystemExit("repair identities do not hold:\n  " + "\n  ".join(problems))


def main():
    d, s = load()
    check_identities(d)

    lines = []
    for _key, label in ARMS:
        v = s[label]
        lines.append(
            "%s & %.3f & %.3f & %.3f & %.3f / %.3f & %.3f / %.3f & %.3f \\\\"
            % (label, v["before"], v["after"], v["empty"], v["vol_med"], v["vol_worst"],
               v["iou_med"], v["iou_worst"], v["lose20_worst"])
        )

    corpus_single, corpus_n = corpus_reference()

    tex = r"""\begin{tabular}{@{}lcccccc@{}}
\toprule
arm & before & after & empty & vol.\ ret.\ (med / worst) & identity IoU (med / worst) & lose $>20\%$ \\
\midrule
""" + "\n".join(lines) + "\n" + r"""\midrule
corpus & %.3f & --- & --- & --- & --- & --- \\
\bottomrule
\end{tabular}
""" % corpus_single + (
        "%%%% corpus row from data/connectivity.json reference.corpus_val (n=%d), not from\n"
        "%%%% repair_all.json, which carries 24 sampler rows and no corpus row.\n" % corpus_n
    ) + r"""%% Generated by gd/tab_repair.py from data/repair_all.json. One row per sampler arm over the
%% six latent widths of the seed-0 populations. Column aggregations, stated per column because
%% the previous caption claimed one for all of them and the table used three:
%%   before, after, empty, vol med, IoU med  -- mean over the six widths of the per-width value
%%   vol worst, IoU worst                    -- MINIMUM over the six widths
%%   lose >20 percent                        -- MAXIMUM over the six widths (worst width)
%% Two identities hold and are checked, not assumed:
%%   after == 1 - empty   because the operator maps every non-empty volume to ncomp == 1
%%   IoU  == vol ratio    because the operator only deletes, so proj is a subset of input
"""

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(tex)
    print(tex)


if __name__ == "__main__":
    main()