p="manuscript/main.tex"
s=open(p,encoding="utf-8").read()
i=s.find(r"\subsection{The corruption is real but cheaply repairable}")
j=s.find(r"\subsection{The historical collapse narrative")
new=r"""\subsection{The corruption is real but cheaply repairable}
\label{sec:results:repair}

\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{figs/fig_repair_all.pdf}
  \caption{Largest-connected-component projection applied to all four sampler arms, from the
  recorded populations (\texttt{data/populations\_s0.npz}; \texttt{data/repair\_all.json}).
  Left: connectivity before and after. Centre: fraction of voxels retained, per width, with the
  worst sample marked. Right: identity IoU. The operation is close to free for the oracle and
  for the whitened sampler, and is \emph{not} free for the raw sampler at large width, where a
  median of $71\%$ of the object survives at $k=64$. The constant emitter is included to show
  that the axis does not on its own reject it.}
  \label{fig:repair}
\end{figure}

Figure~\ref{fig:repair} reports the result that most constrains our claim, and we lead with it
rather than burying it, because the honest version of it is narrower than the version we first
wrote. Projecting a sample onto the set of single-component volumes---keeping only its largest
26-connected component---raises the single-component fraction substantially in every arm. But
\emph{how} substantially, and at what cost, depends on which arm, and our first report measured
only the oracle and quoted its numbers as though they characterised generation.

Measured on all four arms from the recorded populations
(Table~\ref{tab:repair}, \texttt{gd/repair\_all.py}), the cost ranges from negligible to
substantial. For the Gaussian oracle, median volume retention is $0.999$--$1.000$ at every
width and identity IoU never falls below $0.929$. For the whitened sampler it is $0.995$--$1.000$
with IoU $\geq 0.879$. For the raw (unwhitened) sampler it degrades with width, to a median of
$0.710$ and an identity IoU of $0.695$ at $k=64$, where the operation deletes better than $20\%$
of the object in $61\%$ of samples. The accurate statement of the cost is therefore
\emph{$0$--$2\%$ for a well-scaled latent and up to $29\%$ for a badly-scaled one}, not the
$1$--$2\%$ we first claimed; and the fact that the cost tracks the arm tells us something the
oracle-only measurement hid, namely that the damage projection does is a function of how much
of the object the sampler put in detached fragments. Morphological closing is a weaker
alternative throughout, reaching $0.66$--$0.88$ connectivity while \emph{inflating} volume by
$10$--$20\%$, and is worse on both axes.

\begin{table}[t]
\centering
\caption{Repair cost by arm, measured from the recorded populations rather than from the
oracle alone. \texttt{before}/\texttt{after} are frac\_single with $n_{\mathrm{comp}}=1$;
\texttt{empty} is the fraction of samples that are empty, which projection cannot repair and
which is the entire residual after projection; \texttt{vol} is median voxel retention over
non-empty samples; \texttt{IoU} is median identity IoU. Values are the mean over widths
except where a worst case is marked.}
\label{tab:repair}
\begin{tabular}{lcccccc}
\toprule
arm & before & after & $1-\text{empty}$ & vol (med / worst) & IoU (med / worst) & lose $>20\%$ \\
\midrule
constant   & $0.333$ & $1.000$ & $1.000$ & $0.977$ / $0.977$ & $0.977$ / $0.977$ & $0.00$ \\
Gaussian   & $0.538$ & $0.958$ & $0.967$ & $0.999$ / $0.200$ & $0.958$ / $0.200$ & $0.10$ \\
raw        & $0.376$ & $0.979$ & $0.968$ & $0.973$ / $0.194$ & $0.859$ / $0.194$ & $0.61$ \\
white      & $0.423$ & $0.975$ & $0.968$ & $0.997$ / $0.236$ & $0.932$ / $0.236$ & $0.23$ \\
\midrule
corpus     & $1.000$ & --- & --- & --- & --- & --- \\
\bottomrule
\end{tabular}
\end{table}

\paragraph{Empty samples are the residual, and the axis does not reject a constant emitter.}
Two further corrections belong here. First, after projection the single-component fraction
equals $1 - \text{empty\_frac}$ to four decimal places in every arm of our original report:
projection repairs \emph{every non-empty sample perfectly} and cannot create mass, so the
residual is emptiness, not residual fragmentation. Up to $8.6\%$ of samples are empty in the
worst arm. We had not reported empty fractions, which made the repair look like a partial
success at connectivity when it is a complete success at connectivity on a population that
contains voids. We now report \texttt{empty\_frac} in Table~\ref{tab:repair} and define
frac\_single with $n_{\mathrm{comp}}=1$ so that an empty volume counts as a failure rather than
a success; the two modules in the codebase disagreed on this convention ($\leq 1$ versus
$=1$) and the disagreement is resolved in favour of treating emptiness as the worst outcome.

Second, and more damaging to the proposal: \emph{frac\_single does not on its own reject a
constant emitter.} The constant arm scores $1.000$ at $k=2$, exactly the corpus value, and
$0.667$ at $k=4,32,64$---beating the Gaussian oracle at four of six widths while emitting one
repeated volume with a distinct-array fraction of $0.008$. The reason is structural:
frac\_single is a property of a single decoded volume, so a generator that repeats one volume
inherits whatever that volume scores. This is the same trap we criticise elsewhere in the
paper---a marginal statistic that ranks a degenerate emitter above a real one---and we walked
into it in our own remedy. Connectivity must therefore be reported \emph{jointly} with a
diversity or uniqueness statistic; on its own it is a gameable constraint, not a validity axis.
We state this as a limitation of our proposal, not of the measurement.

Honest interpretation, at the strength the evidence carries: the fragmentation is dominated by
detached debris rather than by loss of a structural member, and a one-line operator removes it
at a cost that is small for well-scaled latents and non-trivial for badly-scaled ones.
Consequently (i) the scientific finding is \emph{metric blindness}, not unrecoverable
representational damage---a model can look badly broken to a topological check and still be one
projection away from valid geometry; and (ii) a constraint-preserving generator cannot claim
superiority merely on the grounds that it produces connected shapes, because a one-line
projection already achieves that. What a constrained generator would have to demonstrate is
better \emph{conditional} structure, which is a different and harder claim that we do not make.

\paragraph{The descriptor battery is blind to fragmentation, by construction.}
The obvious objection to the previous paragraph is that projection achieves connectivity by
deleting the interesting parts of the design---that it would keep the fuselage and discard
the rotors, leaving a connected but no longer aircraft-like blob. Our first attempt to answer
this was to measure all twenty shape descriptors before and after projection, in corpus
standard-deviation units, across the twelve generated arms. That measurement returned a
striking result: the eight structural descriptors---arm count, rotor radius, hub radius,
symmetry score, solidity, ring fill, hub fill and arm width---were \textbf{bit-identical
before and after projection in all twelve arms}, with $\Delta z = 0$ and zero samples changed,
while $42$--$49\%$ of samples did lose a connected component.

We report that measurement here in order to retract the interpretation we first drew from it.
The invariance does not show that projection preserves design structure. It shows that the
descriptor battery cannot see the difference. \texttt{descriptors.py} reduces its input to its
largest 26-connected component \emph{before} computing any structural descriptor, so
$\mathrm{describe}(x)$ and $\mathrm{describe}(\Pi(x))$ agree \emph{by construction}, for every
shape, whether or not the projection deleted a rotor. We verified this on every sample of all
six white arms: the number of structural descriptors differing between $\mathrm{describe}(x)$
and $\mathrm{describe}(\Pi(x))$ is exactly $0$, and a direct check confirms the reduction order
(\texttt{peek\_before\_measuring\_verified}). A control shows the instrument is not inert:
when a detached component is itself the largest part, the descriptors do move (arm count
$12\to8$, rotor radius $2.12\to6.40$). The blindness is specific to the
measure-then-reduce ordering, and it is not incidental to our pipeline---it is the natural
implementation, and it is the one the surrounding codebase uses.

The consequence is a second, independent blindness. Because the descriptor vector of a
fragmented shape equals that of its repaired counterpart, a MAP-Elites-style archive indexed
on these descriptors places the two in the \emph{same} cell; the collision rate is not merely
high but $1.0$ by definition, computed here rather than assumed
(\texttt{qd\_cell\_collision\_rate} in the released statistics). A quality-diversity method is
therefore exactly as unable to see this defect as a per-voxel accuracy gate, and for the same
structural reason: both measure a function that is invariant to the property under test.

Because the descriptor suite cannot answer the question, we answered it at the voxel level
instead. Measuring the actual deleted mass: a component of at least $2\%$ of the object is
deleted in $3.4\%$ of samples at $k=2$ rising to $33.6\%$ at $k=16$, with a mean deleted mass
of $6.2\%$ of the object and a mean per-arm figure that rises monotonically from $1.4\%$ to
$12.1\%$. The deleted components have a median bounding-box fill of $0.67$--$0.71$ against
$0.785$ for a disc inscribed in its box, and roundness $0.50$--$0.83$---compact and
disc-like, consistent with a discarded rotor, though we do not claim that identification
without the test described in \S\ref{sec:limits}. So the correct verdict is neither of the
two we first considered. Projection is \emph{not} free of design consequences (it deletes
part-like mass from up to a third of samples), and it is \emph{not} a semantic-destruction
operator either (the deleted mass is small, compact and removable by a one-line operation)---
it is a repair that is cheap in volume and non-trivial in content, applied by an instrument
that cannot measure either.

"""
s=s[:i]+new+s[j:]
open(p,"w",encoding="utf-8").write(s)
print("6.5 rewritten")
