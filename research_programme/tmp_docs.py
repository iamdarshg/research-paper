"""Add C18 (the topology-aware descriptor suite) and refresh the stale limitations register.

Two things are wrong with the current document that this fixes:

1. It has no record of the topology-aware descriptor suite, which is now a manuscript
   paragraph, so the claim-evidence chain is broken for that section.
2. Its limitations register is stale in four places, each of which the paper has since closed:
   L1 still says the matched control "failed to run", L2 still says descriptor blindness is
   seed-0/32³ only, L3 still says the optimism is unmeasured, L5 still says the capacity grid is
   one run per cell.

The script is idempotent: it refuses to add C18 twice and replaces the register wholesale.
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = HERE  # the doc lives beside this script, in research_programme/
DOC = os.path.join(ROOT, "CLAIMS_EVIDENCE_MATRIX.md")

C18 = """## C18 — The descriptor blindness is fixable, and the fix is measurable

**Statement.** A topology-aware descriptor suite that measures components before any reduction
(class count, largest-component share, count and mass of pieces below a 2% floor, entropy of the
component-size distribution, bounding-box fill per substantial label) responds to projection on
100% of the 1,722 samples where projection removed something, against 0% for the shipped suite
on all 3,072 samples. Only one of its entries is a severity measure: the entropy shift
correlates 0.96 with the deleted mass fraction, while component count correlates 0.27 and
bounding-box fill 0.35.

**Evidence.** `data/desc_topo.json` — `per_arm` carries, for each of 24 arms, the shipped
identity fraction, the counts of identity and removal samples, the response rates on each
partition, and the three correlations; `pooled` carries the aggregate.
**Regenerate.** `python gd/desc_topo.py` (needs `data/populations_s0.npz`).
**Displayed.** §6.5, final paragraph.
**Seed scope.** Seed-free; a pure function of the recorded arrays and the source.
**Status: verified.**

**What this claim deliberately does not say.** That the suite is a better archive objective.
It is more expensive than the shipped one (full-resolution labelling rather than planform), and
it is blind to whether the largest surviving body is a plausible aircraft — the same limit the
shipped suite has, and not one any descriptor in either suite can lift.

**A vacuous claim caught by mutation testing, and corrected in place.** The first version of
this paragraph reported "moves in 0% of identity cases and 100% of removal cases: exactly the
partition it is supposed to respect", and offered both numbers as evidence of discrimination.
The 0% figure is arithmetic, not measurement: when projection is the identity the input and the
output are the same array, so every deterministic function agrees with itself. The mutation test
that pinned it (add a constant offset) SURVIVED, which is how we found out. The paragraph now
states that the identity figure is zero by construction and its only role is to certify the
partition is real; the response rate and the correlations carry the argument. Recorded here
because it is the fourth error of our own that only adversarial checking found, and the same
class as the other three: a number that looks like evidence and is definitional.

**Tests.** `tests/test_desc_topo.py`, 10 tests. Three mutations, all killed:
`describe_topo` reduced to the largest component before measuring; the suite replaced by a
constant vector; `n_comp3d` put back into the post-reduction list (a real defect in the first
version of the comparison, which made the shipped suite look non-blind).

---

"""

REGISTER = """# Limitations register

- **L1** Slit corruption is a worst case, placed by a heuristic at the narrowest cross-section.
  **Measured, not merely disclosed:** the volume-matched random-slab control runs over all 831
  held-out shapes x 4 repetitions and the slit/random ratio is 2.6e3 vs 1.3e2 at 32³ and
  9.8e3 vs 4.4e2 at 48³, so the adversarial advantage is a factor of ~20 in the ratio, not the
  effect. What remains open is how often a *natural* generator failure removes little enough
  volume to be invisible.
- **L2** Descriptor blindness is established by source-level ablation (C7), which is seed-free,
  and the replacement suite is measured at 32³ over 24 arms (C18). It is demonstrated on one
  descriptor suite shape (reduce-then-describe); a suite that measured before reducing would not
  have the defect and this paper does not claim all suites do.
- **L3** Matched-occupancy thresholds selected on the same samples they are evaluated on.
  **Measured:** split-half re-selection gives optimism +0.004 mean / +0.029 max for
  reconstruction and -0.000 / +0.005 for the oracle (`data/thr_heldout.json`), i.e. within noise
  and in the opposite direction to the disclosure we first wrote.
- **L4** Three seeds, one architecture family. 18 clusters at 32³, 12 at 48³, not 1,800.
- **L5** Capacity grid is **three** seeds per cell, 36 runs (`data/capacity_all3.json`); the
  qualitative dissociation reproduces, the precise ordering of cells does not (recon seed spread
  0.180 mean / 0.302 max; oracle 0.080 / 0.146).
- **L6** Two resolutions (32³ and 48³, the latter block-max pooled from 96³), one corpus family
  (multirotor UAVs). Training at 96³ is untested: a compute limit, not a logical one.
- **L7** Corpus licence inconsistent between upstream artefacts; ships STEP/STL not voxels, so
  our corpus is matched in provenance, not representation. 13.5% of arrays unmanifested; the
  corpus is rejection-filtered upstream at a 70% largest-component criterion, which is stated in
  the paper.
- **L8** No physics of any kind. No CFD was run; no aerodynamic claim is made anywhere.
- **L9** Novelty exposure: the thesis-as-observation is 2019 prior art (`behandish2019topological`
  and five others, all cited and conceded); the instrument findings are what we defend.
- **L10** Our own proposed remedy is gameable. **Closed for the attacks we could construct**
  (C16, C17): the joint scalar drops a repeater from 1.000 to 0.008 and the pair rejects all four
  constructed attackers while rejecting none of six real arms. Not closed: the scalar has not
  been validated inside an archive search, and a memoriser defeats the connectivity half alone,
  which is why the pair is the recommendation.
"""


def main() -> int:
    s = open(DOC, encoding="utf-8").read()

    if "## C18" not in s:
        anchor = "## C10 — The historical collapse narrative does not reproduce"
        if anchor not in s:
            print("anchor for C18 not found")
            return 1
        s = s.replace(anchor, C18 + anchor, 1)
        print("added C18")
    else:
        # replace an existing C18 block wholesale, bounded by its own trailing separator
        i = s.index("## C18")
        j = s.index("## C10 —", i)
        s = s[:i] + C18 + s[j:]
        print("replaced C18")

    if "# Limitations register" in s:
        i = s.index("# Limitations register")
        s = s[:i] + REGISTER
        print("replaced the limitations register")
    else:
        s = s.rstrip("\n") + "\n\n---\n\n" + REGISTER
        print("appended the limitations register")

    open(DOC, "w", encoding="utf-8").write(s)
    print(f"{DOC} is now {len(s)} bytes; C18 count = {s.count('## C18')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())