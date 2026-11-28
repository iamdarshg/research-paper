p="manuscript/main.tex"
s=open(p,encoding="utf-8").read()
old=r"""\paragraph{Topological validity of generated 3D shapes.}
Connectivity, watertightness and genus are first-class metrics in mesh processing and in
scientific shape modelling, and structural validity is checked explicitly in engineering
pipelines. Voxel-level connectivity of \emph{generated} engineering geometry, localised by a
matched-sampler oracle, is what we have not found reported. We flag this as the claim most
exposed to prior art and treat it accordingly in Section~\ref{sec:limits}."""
new=r"""\paragraph{Topological validity of generated 3D shapes.}
Connectivity, watertightness and genus are first-class metrics in mesh processing and in
scientific shape modelling, and structural validity is checked explicitly in engineering
pipelines. We must be precise about what is and is not new here, because most of the
\emph{observation} is not. The claim that local topology matters where geometric error is
tolerable is old and explicit in engineering: \citet{behandish2019topological} classify
topological discrepancies in additive manufacturing and state that ``preserving local
topology (e.g., connectivity of beams in a lattice) is important even when slight geometric
deviations can be tolerated''---that is this paper's thesis, in CAD, in 2019. Enforcing
connectivity as an explicit \emph{objective} is likewise established: \citet{jignasu2024stitch}
add a differentiable persistent-homology term to enforce a single connected component,
\citet{kadry2025anatomica} enforce connected components, loops and voids through persistent
homology inside a latent diffusion model, \citet{hu2024topologyaware} treat Betti numbers and
persistence diagrams as first-class properties of 3D shape generation,
\citet{guo2025autoconnect} build a topology-aware reward that quantifies topological
correctness, and \citet{li2025sparc3d} target disconnected components as a reconstruction
goal; \citet{liu2026hidigen} impose explicit topological constraints on B-rep generation. We
cite all of these because a reviewer who finds
\citet{behandish2019topological} uncited here would be right to stop reading.

What we have not found reported, and what this paper contributes, is narrower and
\emph{negative}: not that topology should be measured, but that the metric family the field
actually reports is \emph{structurally incapable} of measuring it
(Proposition~\ref{prop:arrangement}), that the descriptor battery quality-diversity methods
use is blind to it \emph{by construction}, and that on a matched-sampler ladder the failure
survives the strongest prior expressible from the first two latent moments. The three
findings are about instruments, not about the desirability of the quantity they miss. We
accordingly frame the contribution as a measurement result and, in
Section~\ref{sec:limits}, treat the enforceability literature above as the reason the
generative problem is not the open one."""
assert old in s
s=s.replace(old,new)
open(p,"w",encoding="utf-8").write(s)
print("related work rewritten")
