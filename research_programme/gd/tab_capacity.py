"""Regenerate tables/tab_capacity.tex from the recorded capacity JSON.

Prefers `data/capacity_all3.json` (12 cells x 3 training seeds, pooled) and falls back to
`data/capacity.json` (seed 0 only) so the build still works on a partial checkout. Every
number in the rendered table comes from the JSON; nothing is typed here.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALL3 = ROOT / "data" / "capacity_all3.json"
SEED0 = ROOT / "data" / "capacity.json"

if ALL3.exists():
    d = json.loads(ALL3.read_text())
    cells = d["cells"]
    corpus = d["corpus"]
    pooled = d["pooled"]
    rows = []
    for c in cells:
        rows.append(
            "{base} & {ep} & {p:.2f} & {iou:.3f} & {acc:.4f} & {rs:.3f} & {gs:.3f} \\\\".format(
                base=c["base"], ep=c["epochs"], p=c["n_params"] / 1e6,
                iou=c["recon_iou_mean"], acc=c["recon_acc_mean"],
                rs=c["recon_single_mean"], gs=c["oracle_single_mean"],
            )
        )
    rmean = pooled["recon_single_mean"]
    gmean = pooled["oracle_single_mean"]
    gmin, gmax = pooled["oracle_single_min"], pooled["oracle_single_max"]
    rmax = pooled["recon_single_max"]
    sd_note = ("three independent training seeds" if pooled.get("n_seeds", 1) > 1
               else "one training seed")
else:
    d = json.loads(SEED0.read_text())
    cells = d["cells"]
    corpus = d["corpus"]
    rows = []
    for c in cells:
        rows.append(
            "{base} & {ep} & {p:.2f} & {iou:.3f} & {acc:.4f} & {rs:.3f} & {gs:.3f} \\\\".format(
                base=c["base"], ep=c["epochs"], p=c["n_params"] / 1e6,
                iou=c["recon_iou"], acc=c["recon_acc"],
                rs=c["recon_conn"]["frac_single"], gs=c["gauss_conn"]["frac_single"],
            )
        )
    rmean = sum(c["recon_conn"]["frac_single"] for c in cells) / len(cells)
    gmean = sum(c["gauss_conn"]["frac_single"] for c in cells) / len(cells)
    gmin = min(c["gauss_conn"]["frac_single"] for c in cells)
    gmax = max(c["gauss_conn"]["frac_single"] for c in cells)
    rmax = max(c["recon_conn"]["frac_single"] for c in cells)
    sd_note = "one training seed"

tex = r"""\begin{tabular}{@{}rrrrrrr@{}}
\toprule
width & epochs & params (M) & recon IoU & recon acc & recon single & oracle single \\
\midrule
%s
\midrule
mean & & & & & %.3f & %.3f \\
corpus & & & & & %.3f & --- \\
\bottomrule
\end{tabular}
%% cells: %d, seeds: %s. oracle range over cells: %.3f--%.3f; recon max %.3f.
""" % ("\n".join(rows), rmean, gmean, corpus["frac_single"],
       len(cells), sd_note, gmin, gmax, rmax)

out = ROOT / "tables" / "tab_capacity.tex"
out.write_text(tex)
print(tex)