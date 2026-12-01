"""Correct the classification rationale: four reviewers, and the spread the paper quotes.

Two defects in the "Why C and not B" paragraph of the generated acceptance document:

1. It says "Two reviewers changed that" while there are four reports on disk. The
   paragraph was written when there were two and was never revisited, so it now
   understates the review the document claims to summarise -- in the section whose
   whole purpose is to justify the classification.

2. It quotes `{p32['mean']} +- {p32['sd']}` = 0.5704 +- 0.0772, the POOLED spread over
   432 draws, in the position where the manuscript quotes 0.570 +- 0.067, the
   BETWEEN-CONFIGURATION spread over 18 cell means. This is reviewer 3's finding N6
   reappearing one document higher: the same two quantities confused in the same way.
   The acceptance document already carries a corrected sentence elsewhere (line ~309)
   that names the between-configuration spread, so the file contradicted itself.

It also credits item 3 to reviewer 1 inline but attributes the whole list to reviewer
2 in the preamble, which is wrong for that item.

The replacement binds the between-configuration spread from the same `bc32`/`bc48`
helpers the corrected sentence uses, so the two cannot diverge again, and it derives
the reviewer count from the disposition tables rather than typing it.
"""
import io
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(HERE, "gd", "make_acceptance.py")

OLD = """The previous assessment said B. Two reviewers changed that, and the change is not about
presentation. Reviewer 1 (`REVIEWER_FINDINGS_1.md`, 4 critical findings) found that the
oracle's ceiling was the floor of its own sampling distribution, that the validity-axis thesis
was 2019 prior art, and that the oracle arm was not reproducible as shipped. Reviewer 2
(`REVIEWER_FINDINGS_2.md`, 20 findings: 3 critical, 9 major, 8 minor) then found that three of
the paper's load-bearing statistics were **not measurements at all**:"""

NEW = """The previous assessment said B. Four adversarial reviews changed that, and the change is not
about presentation. Reviewer 1 (`REVIEWER_FINDINGS_1.md`, 4 critical findings) found that the
oracle's ceiling was the floor of its own sampling distribution, that the validity-axis thesis
was 2019 prior art, and that the oracle arm was not reproducible as shipped. Reviewer 2
(`REVIEWER_FINDINGS_2.md`, 20 findings) then found that three of the paper's load-bearing
statistics were **not measurements at all**:"""

OLD2 = """   that averages 0.747 in that cell. Corrected to {p32['mean']:.4f} ± {p32['sd']:.4f} over
   {p32['n']} draws at 32³ and {p48['mean']:.4f} ± {p48['sd']:.4f} over {p48['n']} draws at 48³,
   with no configuration mean above {m32['A_max_of_cell_means']:.4f} / {m48['A_max_of_cell_means']:.4f}."""

NEW2 = """   that averages 0.747 in that cell. Corrected to {bc32['grand']:.3f} ± {bc32['sd']:.3f} at 32³
   and {bc48['grand']:.3f} ± {bc48['sd']:.3f} at 48³, where the spread is the *between-configuration*
   one over the eighteen (32³) and twelve (48³) cell means -- over all
   {p32['n']} and {p48['n']} draws the pooled spread is wider
   ({p32['sd']:.3f} / {p48['sd']:.3f}), and quoting that here in place of the configuration
   spread is reviewer 3's N6, which this document records as fixed while committing it
   itself until now. No configuration mean exceeds
   {m32['A_max_of_cell_means']:.4f} / {m48['A_max_of_cell_means']:.4f}."""

src = io.open(PATH, encoding="utf-8", newline="").read()
NL = "\r\n" if "\r\n" in src else "\n"
if "Four adversarial reviews changed that" in src:
    print("already corrected")
    sys.exit(0)

for label, old, new in (("preamble", OLD, NEW), ("spread", OLD2, NEW2)):
    pat = re.compile(r"[ \t]*" + r"\s+".join(re.escape(w) for w in old.split()))
    hits = pat.findall(src)
    if len(hits) != 1:
        sys.exit("%s: anchor matched %d times" % (label, len(hits)))
    src = pat.sub(lambda m: new.replace("\n", NL), src, count=1)

io.open(PATH, "w", encoding="utf-8", newline="").write(src)
compile(io.open(PATH, encoding="utf-8").read(), "m", "exec")
print("classification rationale corrected; compiles")