"""Correct the three remaining places that overstate the joint gate (reviewer F4/F10/F12).

  1. Abstract: "reported jointly with a diversity statistic" is right, but the claim that the pair
     is sufficient is not, and the ellipsoid counterexample must be disclosed where the recommendation
     is first made.
  2. Limitation 2: said the yield fix "closes the repetition attack but not memorisation"; it must
     also concede the novel-and-connected-but-implausible population, which passes both arms.
  3. Conclusion: "the two together reject every emitter we could construct while rejecting none of
     the real arms" was true of four attackers. A fifth was constructed and passes, so the sentence
     is false as written.

Every edit is anchored exactly once and the result must still end in \\end{document}.
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
DATA = os.path.join(PROG, "data")
TEX = os.path.join(PROG, "manuscript", "main.tex")


def main() -> int:
    g = json.load(open(os.path.join(DATA, "topo_gate.json"), encoding="utf-8"))
    s = g["summary"]
    by = {r["emitter"]: r for r in g["emitters"]}
    ell = by["ellipsoid_solid128"]
    rep = by["repeat_one128"]

    src = open(TEX, encoding="utf-8").read()
    nl = "\r\n" if "\r\n" in src else "\n"
    text = src.replace("\r\n", "\n")
    lines = text.split("\n")

    edits = [
        # 1. abstract
        ("statistic---and we give the joint scalar, which costs one pass over the batch and drops that", 2, [
            "statistic. The joint scalar costs one pass over the batch and drops that same emitter",
            f"from $1.000$ to ${rep['topo_yield']:.3f}$, but we also show it is necessary rather than",
            "sufficient: a population of distinct, connected, novel and entirely implausible solids",
            f"passes both arms (yield ${ell['topo_yield']:.3f}$, novelty margin",
            f"${ell['nn_val_frac_gt_095_ge']:.2f}$), which is why we report the gate with its",
            "counterexample rather than as a solved problem.",
        ]),
        # 2. limitation
        ("drops that same emitter from $1.000$ to $0.008$ at the width where it was perfect. That closes", 6, [
            f"drops that same emitter from $1.000$ to ${rep['topo_yield']:.3f}$ at the width where it",
            "was perfect. That closes the repetition attack but not the memorisation attack ($128$",
            "distinct corpus shapes would score $1.000$ on yield as well), and it does not close the",
            "attack a reviewer then constructed against the pair: $128$ distinct, connected, novel",
            "solid ellipsoids satisfy both arms and are not aircraft. The gate is necessary, not",
            "sufficient; it has not been validated as an archive objective, and it",
        ]),
        # 3. conclusion
        ("alone---and the two together reject every emitter we could construct while rejecting none of", 2, [
            "alone. The two together reject every emitter we could construct except one, which a",
            "reviewer built against our own recommendation: distinct, connected, novel and",
            "entirely implausible solids pass both arms. We therefore give the pair as necessary",
            "rather than sufficient, and report the counterexample beside the recommendation. It",
            "costs one pass over the batch.",
        ]),
    ]

    for anchor, consume, new in edits:
        hits = [i for i, l in enumerate(lines) if anchor in l]
        if len(hits) != 1:
            raise SystemExit(f"anchor matched {len(hits)} lines: {anchor[:70]!r}")
        i = hits[0]
        lines[i:i + consume] = new
        print(f"  ok  {anchor[:56]!r} -> {len(new)} line(s), consumed {consume}")

    out = "\n".join(lines)
    if not out.rstrip().endswith("\\end{document}"):
        raise SystemExit("refusing to write: document no longer ends with \\end{document}")
    open(TEX, "w", encoding="utf-8", newline="").write(
        out.replace("\n", nl) if nl != "\n" else out)
    print(f"wrote {TEX} ({len(out)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())