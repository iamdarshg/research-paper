"""Insert C24 -- the measured 70% dominance claim -- into CLAIMS_EVIDENCE_MATRIX.md.

This claim was measured (gd/gate_g1_seventy.py) and written into the Discussion, and the
verifier pins three of its numbers, but it never got a matrix entry. That is the gap this
file closes: a pinned claim with no declared statement is exactly the situation the matrix
exists to prevent.

Idempotent: re-running replaces the C24 block in place, and it inserts BEFORE C25 so the
section order stays numeric.
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
DATA = os.path.join(PROG, "data")
MATRIX = os.path.join(PROG, "CLAIMS_EVIDENCE_MATRIX.md")

HEAD = "## C24 — The 70% dominance rule is satisfiable by a population with zero single-component fraction"
ANCHOR = "## C25 —"
FALLBACK = "# Claims deliberately NOT made"


def load(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as fh:
        return json.load(fh)


def block(sev):
    dom = sev["dominant_check_pass_frac_after"]
    single = sev["frac_samples_single_component_after"]
    comp = sev["shipped_pass_frac_after"]
    comp_before = sev.get("shipped_pass_frac_before")
    n = sev["n"]
    min_dom = sev.get("min_dominant_fraction_after")

    L = []
    A = L.append
    A(HEAD)
    A("")
    A("**Statement.** The shipped composite validity gate includes a dominant-connected-airframe "
      "rule at a 70%% threshold. We measured whether that tolerance is exploitable rather than "
      "asserting it: taking %d held-out aircraft and redistributing 25%% of each body's mass "
      "into isolated satellite voxels leaves **%.0f%%** of the population satisfying the "
      "dominant-component rule, while the single-component fraction of that same population "
      "falls to **%.3f**. The rule and the population-level census are therefore not "
      "interchangeable measures of the same property." % (n, 100.0 * dom, single))
    A("")
    A("**Evidence.**")
    A("")
    A("| quantity | measured |")
    A("|---|---|")
    A("| held-out aircraft perturbed | %d |" % n)
    A("| mass moved into isolated satellites | 25% of each body |")
    A("| dominant-component rule pass, after | %.3f |" % dom)
    A("| single-component fraction, after | %.3f |" % single)
    if min_dom is not None:
        A("| lowest dominant fraction observed | %.3f |" % min_dom)
    A("| composite gate pass, after | %.3f |" % comp)
    if comp_before is not None:
        A("| composite gate pass, before | %.3f |" % comp_before)
    A("")
    A("**Why the composite gate still rejects them, and why that is not a defence.** "
      + sev.get("why_composite_rejects", "").strip())
    A("")
    A("**What the 0.75 is.** A lower bound on the blindness, not an estimate of it. Moving 25% "
      "of a body's mass disconnects the body itself in some shapes, which drops the dominant "
      "fraction below 0.70 for a reason unrelated to the satellites. "
      + sev.get("min_dominant_fraction_after_note", "").strip())
    A("")
    A("**Correction recorded.** The first version of this module reduced the whole result to a "
      "single boolean, `claim_upheld = (dom_ok > 0.9 and single_after < 0.05)`. That flag would "
      "have been false, and reporting only the flag would have hidden the measured split that is "
      "the actual finding: the rule is blind here, and the composite gate rejects for an "
      "unrelated reason. The artefact therefore carries the two halves separately.")
    A("")
    A("**Not claimed.** That the dominant-component rule is useless. It is a real check on real "
      "geometry. What is claimed is narrower: a threshold on the largest component's *share* is "
      "not a test of whether the geometry is connected, and the two can diverge by the entire "
      "range.")
    A("")
    A("**Raw artefact.** `data/gate_g1_seventy_rule.json`.")
    A("")
    A("**Regenerate.** `python gd/gate_g1_seventy.py`.")
    A("")
    A("**Displayed in.** Section 8, the Discussion paragraph on what the gate tolerates.")
    A("")
    A("**Seed scope.** Deterministic given the fixed perturbation seeds; %d shapes." % n)
    A("")
    A("**Status.** `verified`.")
    A("")
    return "\n".join(L)


def main() -> int:
    sev = load("gate_g1_seventy_rule.json")
    assert sev["dominant_rule_is_satisfiable_by_fragmented_population"] is True, (
        "the Discussion sentence is false and must be rewritten")
    assert sev["frac_samples_single_component_after"] == 0.0, (
        "the fragmentation construction no longer fragments the population, so the claim "
        "would be vacuous")
    assert sev["composite_gate_rejects_them"] is True
    assert sev["n"] == 60

    with open(MATRIX, encoding="utf-8") as fh:
        text = fh.read()
    assert "\\end{document}" not in text

    new = block(sev)
    if HEAD in text:
        start = text.index(HEAD)
        nxt = min(
            [text.index(a) for a in (ANCHOR, FALLBACK) if a in text and text.index(a) > start]
            or [len(text)]
        )
        text = text[:start] + new + "\n" + text[nxt:]
        action = "replaced"
    else:
        # Insert before C25 if present, else before the 'not made' anchor.
        if ANCHOR in text:
            text = text.replace(ANCHOR, new + "\n" + ANCHOR, 1)
        else:
            assert text.count(FALLBACK) == 1
            text = text.replace(FALLBACK, new + "\n" + FALLBACK, 1)
        action = "inserted"

    with open(MATRIX, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print("%s C24; %d bytes" % (action, len(text)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())