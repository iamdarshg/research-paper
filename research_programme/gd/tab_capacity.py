"""Regenerate table/tab_capacity.tex from data/capacity.json. Reads only recorded JSON."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
d = json.loads((ROOT / "data" / "capacity.json").read_text())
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
%% oracle range over cells: %.3f--%.3f
""" % ("\n".join(rows), rmean, gmean, corpus["frac_single"], gmin, gmax)

out = ROOT / "tables" / "tab_capacity.tex"
out.write_text(tex)
print(tex)