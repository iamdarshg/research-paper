"""Correct the C7 coverage sentence: the ablation is one resolution, not two.

The row the concurrent writer added says the ablation covers "24 arms / 3,005
samples, which is 12 arms x two resolutions". data/descriptor_ablation.json
contradicts it: all 24 per_arm keys begin `res32_`, and they are four samplers
(gauss, mean, raw, white) x six widths. The claim was checked rather than
assumed -- this script asserts the artefact first and refuses to edit otherwise.
"""
import io
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.path.join(HERE, "data", "descriptor_ablation.json")
DOC = os.path.join(HERE, "CLAIMS_EVIDENCE_MATRIX.md")

ab = json.load(open(ART, encoding="utf-8"))["arms"]
keys = sorted(ab["per_arm"])
res = {k.split("_")[0] for k in keys}
samp = sorted({k.split("_")[-1] for k in keys})
wid = sorted({k.split("_")[1] for k in keys})
print("n_arms %d n_samples %d res %s samplers %s widths %s"
      % (len(keys), ab["n_samples"], res, samp, wid))
if res != {"res32"}:
    sys.exit("the artefact does have multiple resolutions; do not edit")
if len(keys) != 24 or len(samp) != 4 or len(wid) != 6:
    sys.exit("arm composition is not 4x6; refusing to write")

src = io.open(DOC, encoding="utf-8", newline="").read()
NEW = ("The ablation covers a different and larger set: **24 arms / 3,005 samples**.\n"
       "Those 24 are four samplers \u00d7 six widths (gauss, mean, raw, white \u00d7\n"
       "k = 2, 4, 8, 16, 32, 64), **all at 32^3 \u2014 one resolution, not two**; an earlier version\n"
       "of this sentence said \u201c12 arms \u00d7 two resolutions\u201d, which\n"
       "`data/descriptor_ablation.json` contradicts, since every one of its 24 `per_arm` keys\n"
       "begins `res32_`. The two instruments are therefore reported separately rather than\n"
       "summed: 558 samples for the invariance census and 3,005 for the ablation, the census\n"
       "arms being a wide subsample of two of the ablation's four samplers.\n"
       "**Neither covers \"every sample of all six white arms\"**, and an earlier draft of this\n"
       "row said so. Corrected.")

pat = re.compile(r"The ablation covers a different and larger set:.*?said so\. Corrected\.",
                 re.S)
hits = pat.findall(src)
print("anchors matched:", len(hits))
if len(hits) != 1:
    sys.exit("expected exactly one occurrence, found %d" % len(hits))
src = pat.sub(lambda m: NEW, src, count=1)
io.open(DOC, "w", encoding="utf-8", newline="").write(src)

chk = io.open(DOC, encoding="utf-8", newline="").read()
i = chk.find("The ablation covers a different")
print(repr(chk[i:i + 220]))
print("corrected")