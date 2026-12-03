"""Record which generated figures the manuscript uses, so an orphan cannot masquerade as evidence.

Nine of the fourteen generated figures are not in the manuscript: four were superseded by
tables when the results were reorganised (the census, the oracle gap, the repair panel and the
capacity grid each became a table row set), and five are from the earlier truncation /
spectrum / grammar programme that the paper no longer makes claims about. Leaving that
unrecorded is how a stale figure later gets cited as though it were part of the argument.

Reasons cite LaTeX LABELS, not printed numbers. The first version of this map named "Table 5"
and "Table 4" by number; inserting one table earlier in the paper shifted the capacity grid
to 6 and repair-by-arm to 5, and every reason became wrong while still looking checked.
gd/check_figure_map.py resolves each label to the number LaTeX actually printed.

Read-only. Writes data/figure_coverage.json and prints the mapping.
"""
from __future__ import annotations

import glob
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
DATA = os.path.join(PROG, "data")
MS = os.path.join(PROG, "manuscript")

# Why each orphan is not in the manuscript. Named per figure rather than by a blanket
# "unused", because "superseded by a table" and "belongs to a retired claim" are different
# facts and only one of them could later be reinstated.
#
# Labels, not numbers: see the module docstring.
WHY = {
    "fig_capacity": "superseded by the capacity grid in tab:capacity",
    "fig_oracle_gap": "superseded by the matched-occupancy control in tab:matched and the "
                      "cluster statistics in sec:results:oracle",
    "fig_topo_repair": "superseded by the repair-by-arm panel in tab:repair",
    "fig_topo_census": "IN USE",
    "fig_topo_threshold": "superseded by the corruption calibration in tab:blind and the "
                          "blindness law in tab:blind_res",
    "fig_collapse_vs_k": "retired: the collapse narrative does not reproduce in sec:results",
    "fig_grammar_vs_latent": "retired: the grammar arm is not a claim in this paper",
    "fig_spectrum": "retired: the spectrum analysis became the decoder-gain argument in "
                    "sec:method",
    "fig_truncation": "retired: truncation is prior art, disclaimed in sec:related",
    "fig_corpus": "retired: corpus statistics are reported as prose and as the census in "
                  "tab:census",
    "fig_blindness": "IN USE",
    "fig_res48": "IN USE",
    "fig_repair_all": "IN USE",
    "fig_mechanism": "IN USE",
    "fig_voxel_gallery": "IN USE",
    "fig_voxel_subtypes": "IN USE",
    "fig_voxel_failure": "IN USE",
}


def main() -> int:
    tex = open(os.path.join(MS, "main.tex"), encoding="utf-8").read()
    inc = {os.path.basename(p).replace(".pdf", "")
           for p in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)}
    staged = {os.path.basename(p).replace(".pdf", "")
              for p in glob.glob(os.path.join(MS, "figs", "*.pdf"))}
    generated = {os.path.basename(p).replace(".pdf", "")
                 for p in glob.glob(os.path.join(PROG, "figs", "*.pdf"))}

    orphans = sorted(staged - inc)
    missing = sorted(inc - staged)
    unaccounted = [o for o in orphans if o not in WHY or WHY[o].startswith("IN USE")]

    payload = {
        "purpose": "record which generated figures the manuscript uses, so a superseded or "
                   "retired figure cannot later be cited as though it were part of the "
                   "argument",
        "n_generated": len(generated),
        "n_staged": len(staged),
        "n_included": len(inc),
        "included": sorted(inc),
        "orphaned": orphans,
        "missing": missing,
        "why": {k: WHY.get(k, "UNEXPLAINED") for k in orphans},
        "reasons_cite_labels": True,
        "unaccounted_orphans": unaccounted,
        "note": "An orphan is not an error: the results it carried may live in a table. What "
                "would be an error is an orphan with no recorded reason, because a reader "
                "reproducing the figures would produce a picture the paper does not use. "
                "Reasons name LaTeX labels, not printed numbers, because a number written "
                "into a reason goes stale the moment a float is inserted above it.",
    }
    with open(os.path.join(DATA, "figure_coverage.json"), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")

    print("generated %d, staged %d, included %d"
          % (len(generated), len(staged), len(inc)))
    for name in sorted(inc):
        print("  IN   %-24s %s" % (name, WHY.get(name, "")))
    for name in orphans:
        print("  out  %-24s %s" % (name, WHY.get(name, "UNEXPLAINED")))
    if missing:
        print("MISSING (included but not staged): %s" % missing)
    if unaccounted:
        print("UNACCOUNTED ORPHANS: %s" % unaccounted)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
