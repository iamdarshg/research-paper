p="manuscript/main.tex"
s=open(p,encoding="utf-8").read()
anchor=r"""\subsection{Leakage-free splitting}"""
prop=r"""\begin{proposition}[No confusion-matrix metric can detect topology]
\label{prop:arrangement}
Let $\Phi$ be any scalar metric of a binary prediction $\hat b$ against a binary target $b$
that factors through the confusion-matrix counts
$(\mathrm{TP},\mathrm{FP},\mathrm{FN},\mathrm{TN})$, i.e.\
$\Phi(\hat b,b) = f(\mathrm{TP},\mathrm{FP},\mathrm{FN},\mathrm{TN})$ for some $f$. Then
$\Phi$ is invariant to the spatial \emph{arrangement} of the errors.
\end{proposition}
\begin{proof}
The four counts are $\mathrm{TP}=\langle \hat b, b\rangle$,
$\mathrm{FP}=\langle \hat b, 1-b\rangle$, $\mathrm{FN}=\langle 1-\hat b, b\rangle$,
$\mathrm{TN}=\langle 1-\hat b, 1-b\rangle$, each of which is a sum of per-voxel terms and so
depends on $\hat b$ only through its multiset of values relative to $b$. Two predictions with
equal counts therefore give the same $f$. Component count $c(\cdot)$ is not of this form: for
any fixed volume there exist equal-volume configurations with $c=1$ and with $c=|\mathrm{supp}|$,
so a pair with equal counts (indeed identical predictions up to a permutation of voxel
positions) can differ arbitrarily in $c$. Hence no such $\Phi$ separates them.
\end{proof}
Every member of the standard battery---accuracy, IoU, Dice, precision, recall,
balanced accuracy and voxel-wise BCE---is of this form; the proposition is therefore a
statement about \emph{the family}, not about a badly chosen threshold, and no reweighting of
voxels within the family escapes it. Section~\ref{sec:results:blind} quantifies the
consequence, and the same argument transfers verbatim to any descriptor battery that reduces
each sample to per-sample statistics before comparing samples: such a battery can represent
\emph{that} a shape is fragmented only if fragmentation is explicitly one of its descriptors,
and we show in Section~\ref{sec:results:repair} that the battery in use here is not, because
it reduces to the largest component before measuring anything at all.

\subsection{Leakage-free splitting}"""
assert anchor in s
s=s.replace(anchor,prop,1)
# add labels to the two results subsections the proposition points at
s=s.replace(r"\subsection{A one-voxel slit is invisible to every standard metric}",
            "\\subsection{A one-voxel slit is invisible to every standard metric}\n\\label{sec:results:blind}",1)
s=s.replace(r"\subsection{The corruption is real but cheaply repairable}",
            "\\subsection{The corruption is real but cheaply repairable}\n\\label{sec:results:repair}",1)
open(p,"w",encoding="utf-8").write(s)
print("proposition inserted; labels added")
