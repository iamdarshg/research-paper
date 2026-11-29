"""Rewrite the joint-gate paragraphs after REVIEWER FINDINGS F4, F10 and F12.

The old text made three claims that measurement does not support:

  * "the pair rejects all four emitters we constructed" -- now there are six attackers, and one
    (128 distinct solid ellipsoids, novel, unique, connected, not aircraft) passes both arms.
  * "rejecting none of the six honest arms, whose yield spans 0.477--0.586" -- the calibration
    population was the six seed-0 gaussian arms only. Over all 18 learned arms the band is
    0.117--0.586, so the separation is 15x, not 61x.
  * the corpus row was hard-coded at 1.000 for all three statistics; measured, it is 0.9976.

The corrected text says what the gate is (necessary, not sufficient), states the surviving attack
explicitly, and reports the band over the full population. Idempotent: replaced in place if the new
marker is already present.
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
DATA = os.path.join(PROG, "data")
TEX = os.path.join(PROG, "manuscript", "main.tex")

NEW_MARKER = (r"\paragraph{The joint scalar is easy to write down, and it closes part of the gap, "
              r"not all of it.}")
OLD_MARKERS = [
    r"\paragraph{The joint scalar is easy to write down, and it closes the gap.}",
    NEW_MARKER,
]
END_ANCHOR = r"Honest interpretation, at the strength the evidence carries:"


def build() -> str:
    g = json.load(open(os.path.join(DATA, "topo_gate.json"), encoding="utf-8"))
    y = json.load(open(os.path.join(DATA, "topo_yield.json"), encoding="utf-8"))
    s, c = g["summary"], g["corpus"]
    by = {r["emitter"]: r for r in g["emitters"]}
    rep = by["repeat_one128"]
    memo_v = by["memorise_val128"]
    memo_t = by["memorise_train128"]
    scat = by["scatter_novel_fragmented"]
    ell = by["ellipsoid_solid128"]
    blend = by["blend_memo64_ell64"]

    per_arm = {k: v for k, v in y["summary"].items() if isinstance(v, dict)
               and "topo_yield_mean" in v}

    def arm_mean(name):
        return per_arm[name]["topo_yield_mean"] if name in per_arm else float("nan")

    return f"""{NEW_MARKER} The standard fix for
a distributional metric is to pair a distance with a spread; the analogue here is to count the
samples that are \\emph{{both}} connected \\emph{{and}} not a copy of another sample in the batch:
\\begin{{equation}}
\\label{{eq:topoyield}}
\\mathrm{{topo\\_yield}}(S) \\;=\\;
\\frac{{\\bigl|\\{{\\,\\text{{distinct }} x \\in S : x \\text{{ is a single 26-connected body}}\\,\\}}\\bigr|}}{{|S|}}.
\\end{{equation}}
It is the conjunction the constant emitter fails by construction rather than by threshold: a
generator that repeats one volume contributes exactly one distinct connected sample however many
times it repeats, so its yield is $1/|S|$ regardless of its frac\\_single. Measured over the
recorded populations ($128$ samples per arm, seed $0$), the constant arm drops from $1.000$ at
$k=2$ on frac\\_single to $\\mathbf{{{rep['topo_yield']:.3f}}}$ on yield, while the Gaussian oracle
keeps {by['arm_res32_k2_s0_gauss']['topo_yield']:.3f} and the whitened sampler
{by['arm_res32_k2_s0_white']['topo_yield']:.3f} at the same width; averaged over widths the four
arms score {arm_mean('mean'):.3f}, {arm_mean('gauss'):.3f}, {arm_mean('raw'):.3f} and
{arm_mean('white'):.3f} for constant, Gaussian, raw and whitened, against
{c['topo_yield']:.4f} for the held-out corpus---not $1.000$, because the corpus itself contains
duplicate arrays, a fact the earlier version of this paragraph asserted away and which we now
measure. Counting invariants hold in all $24$ recorded arms: yield never exceeds either marginal,
as it must.

This is a scalar that is not gameable by \\emph{{repetition}}. It is still gameable by
\\emph{{memorisation}}, and we built that attacker rather than merely naming it: $128$ distinct
held-out corpus shapes score ${memo_v['topo_yield']:.3f}$ on yield. The nearest-neighbour statistic
the battery already computes catches it at the same threshold the rest of the paper uses
(${memo_v['nn_val_frac_gt_095_ge']:.2f}$ of samples at or above $0.95$ IoU), and so does the
training-set version (${memo_t['nn_train_frac_gt_095_ge']:.2f}$). The pair therefore rejects the
repeater (${rep['topo_yield']:.3f}$ yield), both memorisers, and a novel-but-fragmented scatter
({scat['nn_val_iou_mean']:.3f} nn-val IoU, ${scat['topo_yield']:.3f}$ yield). \\emph{{Neither
statistic alone rejects all of them}}: yield misses the two memorisers, novelty misses the
fragmented scatter.

It does \\emph{{not}} reject everything, and the case it misses is the interesting one. A population
of $128$ distinct solid ellipsoids---novel, unique, every one a single connected body, and not an
aircraft---scores ${ell['topo_yield']:.3f}$ on yield and ${ell['nn_val_frac_gt_095_ge']:.2f}$ on
the novelty test, so it passes both arms. We found this only because a reviewer constructed it after
we had written that the pair rejected every emitter we could build; the corrected claim is that the
pair is \\emph{{necessary but not sufficient}}. The same reviewer broke the earlier novelty test at
exactly the boundary---it read $>0.5$, so a blend of $64$ memorised held-out shapes with $64$
ellipsoids reached ${blend['nn_val_frac_gt_095_ge']:.2f}$ and passed; the test now reads $\\geq$,
and the blend is a standing attacker that pins the fix.

A structural statistic we hoped would close this does not. Learned samples are denser inside their
own bounding box than real aircraft are (corpus mean fill {c['bbox_fill_mean']:.3f},
$1$st--$99$th percentile {c['bbox_fill_p01']:.3f}--{c['bbox_fill_p99']:.3f}), so a floor at the
corpus envelope rejects the ellipsoids ({ell['bbox_fill_mean']:.3f}) and every honest arm as well
({s['structure_floor_rejects_honest']} of {s['n_honest']}). A statistic that rejects the population
it is meant to accept is not a defence, and we report it as a diagnostic rather than shipping it as
part of the gate.

The yield cut is the single free parameter, and we place it by mechanism rather than by quantile: a
generator that emits $n$ copies of one body scores exactly $1/n$, so we cut at
${g['definition']['yield_cut']:.1f}$---an order of magnitude above the repeater
(${s['repeater_yield']:.3f}$) and below every learned arm, whose band over the full population of
${{{s['n_honest']}}}$ arms is ${s['honest_yield_min']:.3f}$--${s['honest_yield_max']:.3f}$, a margin
of ${s['honest_yield_min'] / s['repeater_yield']:.0f}$ times. An earlier draft quoted $61\\times$
because the band was computed over the six seed-$0$ Gaussian arms only; over all four samplers and
six widths it is ${s['honest_yield_min'] / s['repeater_yield']:.0f}\\times$, and we report the
smaller number. We first placed the cut at $0.5$, which rejected two of the six real arms; that is a
threshold fitted to noise, and the band should be reported rather than thresholded. The gate is,
like everything else here, a statement about connectivity and uniqueness and nothing about
aerodynamic quality. We did not validate it as an archive objective.

"""


def main() -> int:
    src = open(TEX, encoding="utf-8").read()
    nl = "\r\n" if "\r\n" in src else "\n"
    s = src.replace("\r\n", "\n")

    start = None
    for m in OLD_MARKERS:
        if m in s:
            start = s.index(m)
            break
    if start is None:
        raise SystemExit("neither the old nor the new marker is present; refusing to guess")
    end = s.index(END_ANCHOR, start)
    s = s[:start] + build() + s[end:]

    if not s.rstrip().endswith("\\end{document}"):
        raise SystemExit("refusing to write: document no longer ends with \\end{document}")
    if s.count(NEW_MARKER) != 1:
        raise SystemExit(f"marker count {s.count(NEW_MARKER)} != 1")
    out = s.replace("\n", nl) if nl != "\n" else s
    open(TEX, "w", encoding="utf-8", newline="").write(out)
    print(f"rewrote the joint-gate block ({len(out)} bytes, markers=1)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())