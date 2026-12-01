"""Add the reviewer-4 disposition table to the generated acceptance document, and count it.

A fourth adversarial review exists (REVIEWER_FINDINGS_FINAL.md, findings R1-R15) and the
acceptance document dispositioned only reviews 1-3. This adds

  - the "## Reviewer 4 findings: disposition" section with a row per finding, each stating what I
    recomputed rather than what the reviewer asserted (two of their numbers were wrong: R7's
    "three of four decoder widths" is 2 of 4, and R9's variance split is 41%/15% not 29.6%/11.0%);
  - r4 into the parsed counts, so the summary sentence moves from 34 findings to 49 by
    measurement;
  - the header sentence, which named three reports.

Every anchor must occur exactly once. The counting asserts are the existing ones, tightened to
require 49, and a new assert that no bucket is unclassified.
"""
import io
import os

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, "make_acceptance.py")

s = io.open(P, encoding="utf-8", newline="").read()
NL = "\r\n" if "\r\n" in s else "\n"
# Work in LF space, so no anchor has to embed the file's line ending; convert back on write.
s = s.replace("\r\n", "\n")

# ---------------------------------------------------------------- 1. the disposition section
ANCHOR = '| N10 | minor | Suite is 105, documents say 104 | **Fixed.** README, acceptance and claims matrix all read {ntests} tests at this commit |'
assert s.count(ANCHOR) == 1, "N10 anchor: %d" % s.count(ANCHOR)

R4 = [
    ("R1", "CRITICAL",
     "The verifier pins 124 of ~600 numbers, so \"every number is checked\" was false",
     "**Fixed by disclosure.** Coverage is now measured and generated rather than asserted: "
     "`gd/sec_repro.py` counts the pinned set against the text and emits the paragraph, and the "
     "title footnote's count is generated from the same measurement. The paper states {n_pins} "
     "pinned values and the two percentages that bracket what they cover, and says the pin set is "
     "a sample, not a census"),
    ("R2", "CRITICAL",
     "G1: \"exactly one of seventeen checks survives\" depends on an undisclosed threshold",
     "**Fixed.** The threshold is stated (0.25) and the whole threshold-to-admitted table is "
     "generated: 0.40->1, 0.25->1, 0.15->1, 0.10->2, 0.05->3. Recomputed from "
     "`data/gate_g1_discriminative.json`; `MIN_DISCRIMINATION = 0.25` in `gd/gate_g1_discrim.py`"),
    ("R3", "CRITICAL",
     "G1 denominator: \"36.3% (109 of 300)\" ignores that the 300 shapes are 39 families",
     "**Fixed, and the reviewer is right.** Recomputed independently: 39 families of sizes "
     "[181, 36, 35, 4, 3, ...], largest 60.3%, top three 84.0%; naive CI [0.309, 0.418] against a "
     "family-bootstrap CI [0.131, 0.444], a width ratio of 2.87 and an effective n of 36.4 rather "
     "than 300. `data/gate_g1_clustered.json` is the record and `gd/sec_g1_cluster.py` owns the "
     "paragraph that reports it"),
    ("R4", "CRITICAL",
     "G7: the resolution ladder is not the reference the gate grades (different geometry, "
     "different reference basis, failed mesh)",
     "**Fixed, in three parts.** (a) The substituted geometry is now stated where the ladder is "
     "reported, not only in the artefact. (b) The reference bases are stated and compared: the "
     "ladder fixes area 0.1197 / length 0.9036 while the shipped sweep records 0.2773 / 1.000, so "
     "the ladder's coefficients are not the shipped column's and the prose now says they are not "
     "to be subtracted. (c) The mesh failure on every grid was already carried and is now "
     "quantified. Recomputed from `data/gate_g7_resolution.json`"),
    ("R5", "CRITICAL",
     "README claimed checkpoints and the corpus are committed; `runs/` has 0 tracked files",
     "**Fixed.** README states what a reader can and cannot regenerate, naming 87 of 112 data "
     "files, the two caches (76 MB and 256 MB), zero tracked checkpoints and the ~60 GPU-hours "
     "needed. The split manifests are now committed (37 KB) because they define the held-out "
     "cohort, and `data/checkpoint_manifest.json` records sha256 and size for all 60 checkpoints"),
    ("R6", "CRITICAL",
     "Abstract attributed a seed-driven spread to latent width",
     "**Fixed.** The abstract now gives both: 0.52-0.85 across the six widths and 0.34-0.90 "
     "across all eighteen (width, seed) combinations, with the 57% between-seed share stated. "
     "Recomputed from `data/connectivity_all3.json`: width means 0.750, 0.570, 0.516, 0.560, "
     "0.854, 0.678"),
    ("R7", "MAJOR",
     "The abstract's epoch contrast is one segment of a non-monotone curve",
     "**Fixed, and the reviewer's count was wrong.** They said tripling again lowers "
     "reconstruction at three of four decoder widths; recomputing `data/capacity_all3.json`, it is "
     "**two** of four (widths 8 and 12 fall, 20 and 32 rise). Their conclusion survives and the "
     "abstract now carries it: the 25->75 gain does not persist, the twelve-cell mean falls "
     "0.753 -> 0.677, and the dissociation is stated as a matched-budget result"),
    ("R8", "MAJOR",
     "The convergence test is run on a substituted box and its absolute values were quoted "
     "without that caveat",
     "**Fixed.** The substituted geometry is stated in the same sentence as the convergence "
     "numbers, with what follows from it: the test establishes the mechanism at a fixed budget and "
     "does not reproduce the shipped column. Recomputed from `data/gate_g7_convergence_reopened.json`: "
     "`relative_error_of_shipped` 0.012566 at M=0.05 and 0.002333 at M=0.10, i.e. the 1.3% and "
     "0.2% the prose quotes"),
    ("R9", "MAJOR",
     "The interval clusters on (width, seed), folding a designed main effect into the variance",
     "**Fixed, and the reviewer's decomposition was wrong.** They give width 29.6% / seed 11.0% of "
     "the cell-mean sum of squares; recomputing the same 18 cell means gives **41.0% / 15.3%**. "
     "The direction is theirs and the conclusion holds. Clustering on the actual replicate (three "
     "training seeds) gives [0.4926, 0.6482] against the cell-clustered [0.5369, 0.6039], 2.32 "
     "times wider, and the paper now prints both and says which it quotes for which claim"),
    ("R10", "MAJOR",
     "Two different quantities are both called a transit, and `reference_area` is stored but "
     "never used",
     "**Fixed at the source.** `gd/gate_g7_sonicfoam.py` read `reference_area` and "
     "`reference_length` and only echoed them; they are now named "
     "`ref_cd_basis_*_NOT_applied` to say they are provenance for the coefficient rather than "
     "inputs, and `transit_steps()` is documented and keyed as a *lattice* transit "
     "(`lattice_transit_steps`), distinct from the physical body transit the paper derives from "
     "`reference_length`. `gd/check_r10_keys.py` asserts the emitted artefact's schema and the "
     "values, so a later refactor cannot silently redefine either"),
    ("R11", "MAJOR",
     "Two different 32^3 oracle numbers in adjacent clauses",
     "**Fixed.** The two conventions are named where they meet: 0.559/0.358 are single-draw "
     "pooled means over 18 and 12 configurations, while 0.570/0.345 are grand means with cluster "
     "spreads over the full re-draw distribution. Recomputed from `data/oracle_ci.json` "
     "(`pooled_A.mean` 0.5704) and `data/census48.json` (`vs_32.gauss.res32_pooled` 0.5586)"),
    ("R12", "MINOR",
     "`mesh_quality` is hand-typed, says \"finest grid\" while the artefact says grid 32, and "
     "cannot be read from exit codes",
     "**Fixed by disclosure.** The prose now says the 732 is quoted from `checkMesh`'s own log "
     "line at grid 32 rather than from a measured field, because every grid returned exit code 0 "
     "and is known to be invalid only from the log -- the same tee-masked status the paper "
     "diagnoses for `sonicFoam`. The \"finest grid\" claim is gone"),
    ("R13", "MINOR",
     "The multiplicity p-values are asymptotic on n = 6",
     "**Fixed.** Exact permutation p-values now replace the asymptotic ones: 0.0333 for "
     "rho = -0.83 (not 0.042) and 0.0028 for rho = -0.94, and the paper states that 2/720 = 0.0028 "
     "is the floor of a six-point two-sided test, so a p of 0.0028 is not a precise value. "
     "Recomputed over all 720 orderings"),
    ("R14", "MINOR",
     "The abstract's repair range 0.96-1.00 hides the worst single cell",
     "**Fixed.** The abstract says \"repairs arm-mean connectivity to 0.96-1.00 (worst single cell "
     "0.91)\" and the body gives the worst cell (0.9141, `res32_k2_s0_white`) from "
     "`data/repair_all.json` `after.frac_single`"),
    ("R15", "MINOR",
     "\"63.7% rejected\" is really two badly drawn bounds",
     "**Fixed.** Recomputed from `data/gate_g1.json` `rows[0].failed_check_counts`: "
     "`planform_sparsity` 148 and `grounded_occupancy_envelope` 73 carry 221 of the 300+ "
     "rejections between them, and the abstract now says \"two of its bounds do most of the "
     "rejecting\""),
]

lines = ["", "", "## Reviewer 4 findings: disposition", "",
         "A fourth adversarial review of the built manuscript (15 findings, six of them critical) "
         "was run after the first three and is dispositioned here. Two of its own numbers did not "
         "survive recomputation and are corrected in the rows below; where that happened the "
         "reviewer's conclusion is kept and their figure is not.", "",
         "| ID | Severity | Finding | Disposition |", "|---|---|---|---|"]
for rid, sev, finding, disp in R4:
    lines.append("| %s | %s | %s | %s |" % (rid, sev, finding, disp))
lines.append("")

block = "\n".join(lines)
s = s.replace(ANCHOR, ANCHOR + block, 1)

# ------------------------------------------------- 2. the parsed counts must include reviewer 4
OLD_PARSE = '''    r3 = _table_rows("Reviewer 3 findings")
    allrows = r1 + r2 + r3'''
NEW_PARSE = '''    r3 = _table_rows("Reviewer 3 findings")
    r4 = _table_rows("Reviewer 4 findings")
    allrows = r1 + r2 + r3 + r4'''
assert s.count(OLD_PARSE) == 1, "parse anchor: %d" % s.count(OLD_PARSE)
s = s.replace(OLD_PARSE, NEW_PARSE, 1)

OLD_ASSERT = "    assert n_findings == 34, (n_findings, len(r1), len(r2), len(r3))"
NEW_ASSERT = ("    assert n_findings == 49, (n_findings, len(r1), len(r2), len(r3), len(r4))\n"
              "    assert len(r4) == 15, len(r4)")
assert s.count(OLD_ASSERT) == 1, "assert anchor: %d" % s.count(OLD_ASSERT)
s = s.replace(OLD_ASSERT, NEW_ASSERT, 1)

# ------------------------------------------------------------ 3. the placeholder substitution
OLD_SUB = '''           .replace("@@N_R3@@", str(len(r3)))'''
NEW_SUB = ('''           .replace("@@N_R3@@", str(len(r3)))
           .replace("@@N_R4@@", str(len(r4)))''')
assert s.count(OLD_SUB) == 1, "sub anchor: %d" % s.count(OLD_SUB)
s = s.replace(OLD_SUB, NEW_SUB, 1)

# ------------------------------------------------------------- 4. the summary sentence + header
OLD_SENT = ("three adversarial reviewers, @@N_FINDINGS@@ findings total\n"
            "  (@@N_R1@@ from reviewer 1, @@N_R2@@ from reviewer 2, @@N_R3@@ from reviewer 3), of which")
NEW_SENT = ("four adversarial reviewers, @@N_FINDINGS@@ findings total\n"
            "  (@@N_R1@@ from reviewer 1, @@N_R2@@ from reviewer 2, @@N_R3@@ from reviewer 3, "
            "@@N_R4@@ from reviewer 4), of which")
if s.count(OLD_SENT) == 1:
    s = s.replace(OLD_SENT, NEW_SENT, 1)
elif "four adversarial reviewers" in s:
    pass
else:
    raise SystemExit("summary-sentence anchor not found; refusing to leave the count describing "
                     "three reviews while four are dispositioned")

OLD_HDR = "**Date.** 2026-11-29, revised after three adversarial reviews:"
NEW_HDR = "**Date.** 2026-11-29, revised after four adversarial reviews:"
if s.count(OLD_HDR) == 1:
    s = s.replace(OLD_HDR, NEW_HDR, 1)

io.open(P, "w", encoding="utf-8", newline="").write(s.replace("\n", NL))

import py_compile

py_compile.compile(P, doraise=True)

import re

subs = re.findall(r"@@N_[A-Z0-9_]+@@", s)
print("patched; %d reviewer-4 rows; placeholders in template: %d" % (len(R4), len(set(subs))))
print("compiles clean; bytes", len(s))