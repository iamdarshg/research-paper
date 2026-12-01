"""Write the final abstract into its owner generator, then assert it fits the limit.

The abstract is the only part of the manuscript with a hard length limit, and it is the
one part no generator in the build pipeline rewrites, so it drifted twice: once losing a
sentence subject, once keeping retracted numbers. This writes the literal in
`gd/shorten_abstract.py` and reports the length a submission form would count.
"""

import importlib.util
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN = os.path.join(HERE, "gd", "shorten_abstract.py")

FINAL = (
    r'''NEW = r"""\noindent Generative models of three-dimensional engineering geometry are judged by per-voxel accuracy, IoU and distributional realism. We show that the members of this battery which factor through the confusion-matrix counts cannot detect the failure mode voxel generators exhibit---the destruction of \emph{topological integrity}---proved (Proposition~\ref{prop:arrangement}). On 2{,}313 voxelised multirotor airframes with every held-out shape singly connected, a variational autoencoder reconstructing its own held-out inputs emits single-component geometry in only $0.52$--$0.85$ of cases across six latent widths; $57\%$ of that variance is between seeds, not widths. A Gaussian oracle fitted to the aggregate posterior reaches $0.570 \pm 0.067$ over 432 re-draws across 18 configurations against a corpus reference of $1.000$; tripling the training budget moves reconstruction by at most $+0.21$ but the oracle by $+0.004$, and refining to $48^3$ lowers the oracle to $0.345$. The failure lies in the latent/decoder representation, not the score model. A \emph{one-voxel} slit reduces the single-component fraction from $1.000$ to $0.000$ while per-voxel accuracy stays $0.99960$. The historical collapse claim does not reproduce at this scale, and largest-component projection repairs arm-mean connectivity to $0.96$--$1.00$ (worst single cell $0.91$) yet retains only $71\%$ of voxels for the raw sampler at the largest width. Connectivity also accepts a constant emitter, so our joint gate is necessary, not sufficient. We audit two validity gates: the shipped geometric screen accepts $36.3\%$ of held-out real aircraft (two of its bounds do most of the rejecting) and admits one check at a discrimination threshold of $0.25$, stable from $0.15$ to $0.40$; and the external-CFD comparison cannot be scored because its reference is not grid-converged, from a ladder on a substituted geometry whose mesh failed \texttt{checkMesh} on every grid. Both fail as \emph{instruments}, not as verdicts."""'''
)

src = open(GEN, encoding="utf-8").read()
m = re.search(r'^NEW = r""".*?"""$', src, re.M | re.S)
assert m, "could not find the NEW literal in shorten_abstract.py"
src = src[: m.start()] + FINAL + src[m.end():]
open(GEN, "w", encoding="utf-8", newline="").write(src)

# Reload and measure what the generator now holds.
spec = importlib.util.spec_from_file_location("sa", GEN)
SA = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SA)

plain = SA.plain(SA.NEW)
print("abstract plain length: %d (limit 1920, margin %+d)" % (len(plain), 1920 - len(plain)))

need = [
    "two of its bounds",
    "discrimination threshold of $0.25$",
    "stable from $0.15$ to $0.40$",
    "substituted geometry",
    "failed \\texttt{checkMesh} on every grid",
    "worst single cell $0.91$",
    "of that variance is between seeds, not widths",
    "at most $+0.21$",
    "Proposition~\\ref{prop:arrangement}",
]
missing = [n for n in need if n not in SA.NEW]
for n in need:
    print("  %-46s %s" % (n, "present" if n in SA.NEW else "MISSING"))

# Retracted phrasings must not come back.
for bad in ["34--90", "better training lifts", "reduces to one check once calibrated"]:
    if bad in SA.NEW:
        missing.append("retracted: " + bad)
        print("  %-46s STILL PRESENT" % bad)

if missing:
    print("\nPROBLEMS: %s" % missing)
    sys.exit(1)
if len(plain) > 1920:
    print("\nTOO LONG by %d characters" % (len(plain) - 1920))
    sys.exit(1)
print("\nOK abstract fits, all corrections present")