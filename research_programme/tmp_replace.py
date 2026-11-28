new = r"""\paragraph{The descriptor battery is blind to fragmentation, by construction.}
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
p="manuscript/main.tex"
s=open(p,encoding="utf-8").read()
i=s.find("\\paragraph{Projection is structure-preserving")
j=s.find("\\subsection{The historical collapse narrative")
assert i>0 and j>i
s=s[:i]+new+s[j:]
open(p,"w",encoding="utf-8").write(s)
print("replaced",j-i,"chars with",len(new))
