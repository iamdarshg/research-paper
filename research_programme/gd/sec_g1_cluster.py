"""Emit the R3 family-clustered disclosure into the gates section.

Owner of this paragraph. gd/sec_gates.py deliberately does not emit it, and says so in a comment
at its main(): "R3's disclosure is owned by gd/sec_g1_cluster.py, which runs after this
generator and reads data/gate_g1_clustered.json; emitting it here as well would duplicate it."

Every figure below is read from data/gate_g1_clustered.json, whose producer is
gd/gate_g1_clustered.py and whose schema is n_shapes / pass_frac / n_families /
largest_family_shapes / largest_family_share / top_three_share / naive_ci95 / cluster_ci95 /
width_ratio / effective_n. An earlier version of this file read keys from a superseded
artefact (accept_rate, icc1, kish_upper_bound_effective_n) and emitted "design effect 1.70 ...
Kish bound 3" after the owner changed; it must not assume a schema it does not read.
"""
import io
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
TEX = os.path.join(PROG, "manuscript", "main.tex")
ART = os.path.join(PROG, "data", "gate_g1_clustered.json")

MARK_A = "%BEGIN-G1-CLUSTER"
MARK_B = "%END-G1-CLUSTER"

with io.open(ART, encoding="utf-8") as f:
    d = json.load(f)

REQUIRED = ["n_shapes", "pass_frac", "n_families", "largest_family_shapes",
            "largest_family_share", "top_three_share", "naive_ci95", "cluster_ci95",
            "width_ratio", "effective_n"]
missing = [k for k in REQUIRED if k not in d]
if missing:
    raise SystemExit("gate_g1_clustered.json is missing %r; refusing to emit prose against a "
                     "schema this generator does not know" % (missing,))

n = d["n_shapes"]
k = d["n_families"]
big = d["largest_family_shapes"]
bigpct = 100.0 * d["largest_family_share"]
top3 = 100.0 * d["top_three_share"]
nlo, nhi = d["naive_ci95"]
clo, chi = d["cluster_ci95"]
ratio = d["width_ratio"]
effn = d["effective_n"]

_src0 = io.open(TEX, encoding="utf-8", newline="").read()
NL = "\r\n" if "\r\n" in _src0 else "\n"

lines = [
    MARK_A,
    r"That rate spans \textbf{%d families} of the corpus, one of which supplies" % k,
    r"\textbf{%d shapes (%.1f\%%)} and the top three %.1f\%%: the evaluated cohort is the" % (big, bigpct, top3),
    r"$%d$ shapes of a \emph{sorted} validation index array, not a random draw. A binomial" % n,
    r"interval treats those as $%d$ independent trials and reads $[%.3f, %.3f]$; resampling" % (n, nlo, nhi),
    r"families instead gives an interval of $[%.3f, %.3f]$, which is %.2f times wider, so the" % (clo, chi, ratio),
    r"cohort is worth roughly %d independent shapes rather than $%d$. The point estimate is" % (round(effn), n),
    r"unchanged---clustering inflates the uncertainty, it does not move the mean---and the",
    r"conclusion below does not depend on the exact rate, because it rests on which checks",
    r"survive a paired comparison of the same shapes. We report the naive binomial interval",
    r"once, immediately above, so that a reader who would otherwise assume it can see the",
    r"difference rather than infer the wrong one.",
    MARK_B,
]
block = NL.join(lines)

src = _src0
if MARK_A in src:
    a = src.index(MARK_A)
    b = src.index(MARK_B) + len(MARK_B)
    src = src[:a] + src[b:]
    src = src.replace(NL + NL + NL, NL + NL)

anchor = r"\texttt{res32\_k4\_s0\_white})." + NL
if src.count(anchor) != 1:
    raise SystemExit("anchor appears %d times, need exactly 1" % src.count(anchor))
src = src.replace(anchor, anchor + NL + block + NL, 1)

io.open(TEX, "w", encoding="utf-8", newline="").write(src)
print("emitted R3 disclosure from %d families, effective n %.1f; markers %d"
      % (k, effn, src.count(MARK_A)))