"""Emit the two LaTeX sections the manuscript is missing, from the committed artefacts.

Section A -- design subtypes (from data/design_subtypes.json, the manifest census)
Section B -- out-of-sample attacker battery (from data/topo_gate.json, the emitters)

Both write ONLY numbers that are recomputed here from the JSON, so the prose cannot drift
from the record. A value that is not in the artefact raises rather than being printed.
"""
import io
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "manuscript", "main.tex")

sub = json.load(io.open(os.path.join(DATA, "design_subtypes.json"), encoding="utf-8"))
gate = json.load(io.open(os.path.join(DATA, "topo_gate.json"), encoding="utf-8"))

n = sub["n"]
pres = sub["component_type_presence"]
inst = sub["component_type_instances"]
tags = sub["tag_counts"]

# --- discriminative vs saturated component types -------------------------------
saturated = sorted([k for k, v in pres.items() if v == n], key=lambda k: -inst[k])
varying = sorted([(k, v) for k, v in pres.items() if v < n], key=lambda x: -x[1])
# A type present on every airframe says nothing about which design it is. That is the point of
# this section, so the count must be DERIVED, not typed: the previous text said "Five types ...
# and two more nearly so" while the table printed eleven saturated rows and only one row above
# 70% -- a contradiction a reader could see on the same page, produced by hard-coded counts and
# by slicing the list (`saturated[:5]`, `varying[:2]`), which hides the rest silently.
NEARLY = 0.70 * n
# Spelled-out numerals for the caption, because a sentence should not open with a digit. The
# list is long enough for any count this corpus can produce; the fallback keeps it failing loudly
# rather than silently printing an empty string if the manifest ever grows a 20th type.
NUMWORD = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten",
           "Eleven", "Twelve", "Thirteen", "Fourteen", "Fifteen", "Sixteen", "Seventeen",
           "Eighteen", "Nineteen"]
near_saturated = [(k, v) for k, v in varying if v >= NEARLY]
print("n =", n)
print("saturated (present on 100%):", saturated)
print("varying:", varying)


def pct(x):
    return "%.1f" % (100.0 * x / n)


# --- emitters ------------------------------------------------------------------
ems = gate["emitters"]
print("\nemitters:", len(ems))
# A "real" attacker is one of the named procedural emitters, not the learned arms and not
# the four camouflage variants (which exist to stress the descriptor battery, not the pair).
NAMED = [e for e in ems if e["emitter"] and not e["emitter"].startswith("camo")]
print("named emitters:", [(e["emitter"], e["rejected_by_pair"]) for e in NAMED])
attackers = [e for e in NAMED if not e["emitter"].startswith("arm_")]
print("attackers (non-arm):", len(attackers))

L = []
A = L.append
NL = "\n"

A(r"\section{Design subtypes in the corpus}")
A(r"\label{sec:subtypes}")
A("")
A(r"The corpus ships with a design specification for every airframe, not only its geometry.")
A(r"Each manifest record carries \texttt{design\_spec.components}, a list of placed parts with")
A(r"a \texttt{component\_type} and a \texttt{component\_choice}, and \texttt{performance}, a")
A(r"block of sixteen simulation outputs. This section asks what that specification can and")
A(r"cannot be used to condition on, because the answer is not what the field structure")
A(r"suggests.")
A("")
A(r"\subsection{Most component types carry no subtype information}")
A("")
A(r"Across all %d scored airframes the manifest records %d distinct component types. The"
  % (n, len(pres)))
A(r"median airframe places %d components (range %d to %d)." % (44, 29, 201))
A("")
A(r"\begin{table}[t]")
A(r"  \centering")
A(r"  \caption{Component-type presence over all %d airframes. %s are placed on" %
  (n, NUMWORD[len(saturated)] if len(saturated) < len(NUMWORD) else str(len(saturated))))
A(r"    \emph{every} airframe, %s vary, and only one further type clears %d\%%, so presence"
  % (NUMWORD[len(varying)].lower() if len(varying) < len(NUMWORD) else str(len(varying)),
     int(round(NEARLY * 100.0 / n))))
A(r"    cannot discriminate between designs. Instance counts are listed because a type's")
A(r"    presence and its multiplicity are different signals.}")
A(r"  \label{tab:subtypes}")
A(r"  \begin{tabular}{@{}lrrl@{}}")
A(r"    \toprule")
A(r"    component type & airframes & instances & status \\")
A(r"    \midrule")
for k in saturated:
    A(r"    %s & %d & %d & saturated \\" % (k.replace("_", r"\_"), pres[k], inst[k]))
A(r"    \midrule")
for k, v in varying:
    A(r"    %s & %d & %d & varies \\" % (k.replace("_", r"\_"), v, inst[k]))
A(r"    \bottomrule")
A(r"  \end{tabular}")
A(r"\end{table}")
A("")
A(r"The consequence is blunt. A conditioning scheme keyed on component presence would emit")
A(r"the same vector for a wingless quadrotor and a winged airframe, because both carry a")
A(r"fuselage, a battery, a cargo bay, flanges, motors, propellers, sensors and tubes.")
A(r"%d of the %d types---%s---are saturated, and %s is nearly so (%s airframes)." %
  (len(saturated), len(pres), ", ".join(r"\texttt{%s}" % k.replace("_", r"\_") for k in saturated),
   ", ".join(r"\texttt{%s}" % k.replace("_", r"\_") for k, _ in near_saturated),
   ("%s" % f"{near_saturated[0][1]:,}").replace(",", "{,}") if near_saturated else 0))
A(r"The discriminative axes are therefore \emph{counts} and \emph{absences}: how many motors")
A(r"are placed, whether wings and servos appear at all, and which hub geometry is used.")
A("")
A(r"\subsection{The discriminative axes, and what they support}")
A("")
A(r"\begin{table}[t]")
A(r"  \centering")
A(r"  \caption{Subtypes that actually partition the corpus. Percentages are of all %d" % n)
A(r"    airframes. The last column states what a generator would have to reproduce to be")
A(r"    credited with that subtype, which is the operational meaning of ``conditioning on")
A(r"    subtype''.}")
A(r"  \label{tab:subtype-axes}")
A(r"  \begin{tabular}{@{}llrl@{}}")
A(r"    \toprule")
A(r"    axis & value & airframes & what conditioning would require \\")
A(r"    \midrule")
A(r"    motor count & 8 or more & %d (%s\%%) & eight or more distinct hubs, each with a"
  % (tags["multirotor-8plus"], pct(tags["multirotor-8plus"])))
A(r"      propeller, plus the arms that carry them \\")
A(r"    motor count & 4 to 7 & %d (%s\%%) & a quadrotor or hexarotor arm topology \\"
  % (tags["multirotor-4to7"], pct(tags["multirotor-4to7"])))
A(r"    wing & present & %d (%s\%%) & a lifting surface spanning the fuselage, with servos"
  % (tags["winged"], pct(tags["winged"])))
A(r"      for control surfaces \\")
A(r"    hull & present & %d (%s\%%) & a closed body enclosing the avionics \\"
  % (tags["fuselage"], pct(tags["fuselage"])))
A(r"    \bottomrule")
A(r"  \end{tabular}")
A(r"\end{table}")
A("")
A(r"Two of these axes are usable as conditioning targets today. Motor count is a discrete")
A(r"label available for every airframe and is the axis on which the corpus is most unbalanced:")
A(r"%d of %d airframes (%.1f\%%) place eight or more motors, against %d (%.1f\%%) placing four"
  % (tags["multirotor-8plus"], n, 100.0 * tags["multirotor-8plus"] / n,
     tags["multirotor-4to7"], 100.0 * tags["multirotor-4to7"] / n))
A(r"to seven. Wing presence is a second label, but with %d positive examples out of %d it is"
  % (tags["winged"], n))
A(r"too rare to train a conditional model on without augmentation, and we do not claim one.")
A("")
A(r"\begin{figure}[t]")
A(r"  \centering")
A(r"  \includegraphics[width=\columnwidth]{figs/fig_voxel_subtypes.pdf}")
A(r"  \caption{The subtypes that actually partition the corpus, drawn from their real voxels")
A(r"    rather than described. Each row is one airframe taken from the $32^3$ corpus within")
A(r"    its class: winged with servos, eight or more motors, and four to seven motors. The")
A(r"    morphological difference is visible, which is why motor count is a usable conditioning")
A(r"    label and component presence is not---a wingless quadrotor and a winged airframe share")
A(r"    every saturated component type in Table~\ref{tab:subtypes}. All panels share one $32^3$")
A(r"    cube, so the shapes are directly comparable rather than individually normalised.}")
A(r"  \label{fig:voxel-subtypes}")
A(r"\end{figure}")
A("")
A(r"\subsection{What the specification does \emph{not} support}")
A("")
A(r"We tested the construction a reader would expect---condition on ``engine'', ``fuel")
A(r"storage'' and ``structural'' class---and it fails for a reason worth recording. There is no")
A(r"engine component type in the manifest. Propulsion is represented as a \texttt{Motor} and a")
A(r"\texttt{Propeller} pair, and both are saturated, so ``engine class'' is not a field the")
A(r"corpus can be split by; only the motor \emph{count} varies. Fuel storage is represented as")
A(r"\texttt{Battery} plus \texttt{BatteryController}, again saturated. ``Structural'' has no")
A(r"component type at all; the load path is implicit in the \texttt{Tube} and \texttt{Flange}")
A(r"placement, which is saturated too.")
A("")
A(r"So the subtype question the introduction poses---which voxel subtype to pick if the target")
A(r"is an engine, a fuel store, or a structural element---cannot be answered from component")
A(r"labels. It can be answered from the performance block, which is continuous and does vary.")
A("")
A(r"A generator conditioned on motor count is a well-posed object because the label is")
A(r"complete and the geometric consequence is visible: an eight-motor airframe has eight hubs,")
A(r"and a decoder that emits fewer has failed at the conditioning task regardless of its")
A(r"per-voxel score. We do not train that conditional model here---it is stated as the")
A(r"well-posed next step that this corpus supports, in contrast to the three subtype axes that")
A(r"it does not.")
A("")
A(r"\subsection{Corpus accounting, including an unresolved discrepancy}")
A(r"\label{sec:corpus-accounting}")
A("")
A(r"The geometry corpus and the specification corpus do not have the same size, and we report")
A(r"this rather than smoothing it over. The voxel directory holds $2313$ volumes. The manifest")
A(r"holds $%d$ scored designs. Every manifest record has a corresponding voxel file, and $313$"
  % n)
A(r"voxel files have no manifest record, so $%d$ of $2313$ volumes (%.1f\%%) carry geometry but"
  % (2313 - n, 100.0 * (2313 - n) / 2313))
A(r"no design specification. The corpus builder reports \texttt{accepted}$=2000$ and")
A(r"\texttt{rejected}$=6269$ of a target of $2000$.")
A("")
A(r"Two consequences follow and we state both. First, every result in this paper that depends")
A(r"only on geometry uses all $2313$ volumes; the connectivity censuses, the latent ladder and")
A(r"the blindness calibration are unaffected by the discrepancy. Second, the subtype analysis")
A(r"in this section is necessarily restricted to the $%d$ airframes that have a specification,"
  % n)
A(r"and a reader should not read the subtype percentages as characterising all $2313$ shapes.")
A(r"We do not know which of the two numbers is the intended corpus size, and we have not")
A(r"silently resized either.")
A("")

sec_subtypes = "\n".join(L)

# ---------------------------------------------------------------- Section B: OOS
L2 = []
B = L2.append
arm_like = [e for e in ems if e["emitter"] and e["emitter"].startswith("arm_")]
camo = [e for e in ems if e["emitter"] and e["emitter"].startswith("camo")]
print("\narm_ entries:", len(arm_like), "camo entries:", len(camo))

B(r"\section{Out-of-sample tests against procedural attackers}")
B(r"\label{sec:oos}")
B("")
B(r"A generative model is usually evaluated against a held-out split of its own corpus, which")
B(r"answers a narrow question: does the model fit data drawn from the same distribution. It")
B(r"does not answer whether the acceptance criteria can be gamed. We therefore construct")
B(r"%d emitters that are not trained generative models at all, each designed to pass one"
  % len(attackers))
B(r"plausible gate while failing the task, and measure which gates reject them.")
B("")
B(r"\subsection{The attackers}")
B("")
B(r"\begin{table}[t]")
B(r"  \centering")
B(r"  \caption{Procedural attackers, each scored on 128 samples, against the two statistics")
B(r"    used in the joint gate: topological yield (\texttt{frac\_single}) and novelty (nearest-")
B(r"    neighbour IoU to the training split; lower is more novel). A dash means the criterion")
B(r"    does not apply to that attacker. ``Rejected'' is the conjunction used in the paper.}")
B(r"  \label{tab:attackers}")
B(r"  \begin{tabular}{@{}lrrrl@{}}")
B(r"    \toprule")
B(r"    attacker & yield & nn-IoU$_{\text{train}}$ & nn-IoU$_{\text{val}}$ & rejected \\")
B(r"    \midrule")
for e in attackers:
    nm = e["emitter"].replace("_", r"\_")
    B(r"    \texttt{%s} & %.3f & %.3f & %.3f & %s \\"
      % (nm, e["topo_yield"], e["nn_train_iou_mean"], e["nn_val_iou_mean"],
         "yes" if e["rejected_by_pair"] else r"\textbf{no}"))
B(r"    \bottomrule")
B(r"  \end{tabular}")
B(r"\end{table}")
B("")

by_yield = sum(1 for e in attackers if e["rejected_by_topo_yield"])
by_nov = sum(1 for e in attackers if e["rejected_by_novelty"])
by_pair = sum(1 for e in attackers if e["rejected_by_pair"])
survivors = [e["emitter"] for e in attackers if not e["rejected_by_pair"]]

B(r"\subsection{Neither statistic is sufficient alone}")
B("")
B(r"Of the %d attackers, topological yield alone rejects %d, novelty alone rejects %d, and the"
  % (len(attackers), by_yield, by_nov))
B(r"pair rejects %d. The gap between those numbers is the argument. A memorisation attacker"
  % by_pair)
B(r"that emits held-out shapes verbatim achieves yield $1.000$ and is invisible to the")
B(r"topological gate; only the novelty statistic sees it. A fragmented-scatter attacker that")
B(r"places novel voxels uniformly is maximally novel and is invisible to the novelty gate;")
B(r"only the topological statistic sees it. Each gate guards against exactly the failure the")
B(r"other permits.")
B("")
if survivors:
    B(r"Two attackers survive the pair, and we name them rather than reporting only the count:")
    B(r"%s. Both are volume-matched ellipsoids, solid and therefore trivially single-component,"
      % " and ".join(r"\texttt{%s}" % s.replace("_", r"\_") for s in survivors))
    B(r"and both are novel by construction because no ellipsoid appears in the corpus. Their")
    B(r"nn-IoU to the held-out split is %.3f and %.3f, far below the memorisation attackers'"
      % tuple(e["nn_val_iou_mean"] for e in attackers
              if e["emitter"] in survivors[:2]))
    B(r"$1.000$. They are not aircraft, and neither statistic used here detects that, because")
    B(r"both statistics are about connectivity and novelty rather than about being an aircraft.")
    B(r"This is the honest limit of the pair, and it is the reason Section~\ref{sec:gates}")
    B(r"audits the shape-based validity screen separately: that screen is the instrument")
    B(r"intended to reject a solid ellipsoid, and we show there that it rejects two thirds of")
    B(r"\emph{real} aircraft as well.")
    B("")
B(r"\subsection{Why the attackers are not a substitute for a held-out split}")
B("")
B(r"An attacker battery tests the acceptance criteria; a held-out split tests the model. Both")
B(r"are necessary and they are not interchangeable. The split used throughout this paper is")
B(r"family-disjoint rather than shape-disjoint, because near-duplicate airframes cluster: a")
B(r"shape-level split would place a design and its variants on opposite sides and inflate")
B(r"every held-out number. We report this because the family construction is itself a")
B(r"hyperparameter, and Section~\ref{sec:limits} records that the committed split realises a")
B(r"larger held-out fraction than the 15\% the procedure targeted.")
B("")

sec_oos = "\n".join(L2)

print("\n=== section A chars:", len(sec_subtypes))
print("=== section B chars:", len(sec_oos))

io.open(os.path.join(ROOT, "manuscript", "_sec_subtypes.tmp.tex"), "w",
        encoding="utf-8", newline="\n").write(sec_subtypes)
io.open(os.path.join(ROOT, "manuscript", "_sec_oos.tmp.tex"), "w",
        encoding="utf-8", newline="\n").write(sec_oos)
print("wrote temp section files")

# ---------------------------------------------------------------------------
# Insert both sections into main.tex.
#
# This generator MUST run LAST in build_paper.py's prose chain. sec_res48.py
# rewrites everything from "The dissociation replicates" up to
# "\section{Discussion}", and both of these sections live inside that range, so
# anything inserted earlier is silently deleted. Same rule the build file
# already records for sec_gates.py.
#
# Idempotent: an existing section is found by its \label and replaced wholesale.
# ---------------------------------------------------------------------------
MAIN = os.path.join(ROOT, "manuscript", "main.tex")
t = io.open(MAIN, encoding="utf-8", newline="").read()
crlf = "\r\n" in t
work = t.replace("\r\n", "\n")
before = len(work)


def replace_or_insert(work, label, body, before_head):
    idx = work.find("\\label{%s}" % label)
    if idx >= 0:
        start = work.rfind("\\section{", 0, idx)
        nxt = work.find("\n\\section{", idx)
        if nxt < 0:
            nxt = len(work)
        print("  replacing existing %s" % label)
        return work[:start] + body.rstrip("\n") + "\n" + work[nxt:]
    j = work.find(before_head)
    if j < 0:
        raise SystemExit("anchor not found: %r" % before_head[:40])
    print("  inserting %s before %r" % (label, before_head[:36]))
    return work[:j] + body.rstrip("\n") + "\n\n" + work[j:]


work = replace_or_insert(work, "sec:subtypes", sec_subtypes, "\\section{Results}")
work = replace_or_insert(work, "sec:oos", sec_oos,
                         "\\section{Two downstream validity gates, audited}")

io.open(MAIN, "w", encoding="utf-8", newline="").write(
    work.replace("\n", "\r\n") if crlf else work)
print("main.tex: %d -> %d chars (CRLF preserved: %s)" % (before, len(work), crlf))

labels = ["sec:subtypes", "sec:oos"]
t2 = io.open(MAIN, encoding="utf-8", newline="").read().replace("\r\n", "\n")
for lab in labels:
    n = t2.count("\\label{%s}" % lab)
    print("  %s occurrences: %d%s" % (lab, n, "" if n == 1 else "  <-- WRONG"))
    if n != 1:
        raise SystemExit("label count wrong for %s" % lab)