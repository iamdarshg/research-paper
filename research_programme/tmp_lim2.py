p="manuscript/main.tex"
s=open(p,encoding="utf-8").read()

# M5 residual: state the weak-correlation measurement so the worst-case caveat is quantified.
old=r"""\item \textbf{The corruption is worst-case, not typical.} The slit is placed at the object's
  narrowest cross-section by a heuristic. This is a legitimate demonstration that the metric
  \emph{can} be blind, and a legitimate model of the observed failure mode, but it is not a
  random sample of corruptions. A typical corruption would move accuracy more."""
new=r"""\item \textbf{The corruption is worst-case, not typical.} The slit is placed at the object's
  narrowest cross-section by a heuristic. This is a legitimate demonstration that the metric
  \emph{can} be blind, and a legitimate model of the observed failure mode, but it is not a
  random sample of corruptions. A typical corruption would move accuracy more. We attempted
  the matched random-slab control that would settle this and it did not run correctly, so we
  report the gap rather than a number we do not trust. What we can say from the recorded
  populations is weaker but honest: across the real arms the correlation between
  single-component fraction and nearest-neighbour IoU is only weakly positive, which is
  consistent with the structural argument of Proposition~\ref{prop:arrangement} but does not
  by itself establish it. The proposition says no confusion-matrix metric \emph{can}
  separate arrangement; it does not say the correlation across a small set of arms must be
  zero, and it is not.

\item \textbf{Our own proposed remedy is gameable, and we only partly fix it.} A constant
  emitter scores $1.000$ single-component at one width and $0.667$ at three others while
  emitting a single repeated volume, so it beats the oracle on the axis we propose. Pairing
  connectivity with a diversity statistic---which we recommend and which the evaluation
  battery does for distributional distance---is necessary and we show the failure, but we do
  not offer a single scalar that is jointly ungameable, and we have not validated such a
  pairing over an archive search."""
assert old in s; s=s.replace(old,new,1)

# M8 residual: manifest gap as an explicit limitation, not only a dataset note.
old2=r"""\item \textbf{Corpus licence and representation.} The upstream corpus's licence is
  inconsistent between its own artifacts \citep{cobb2023aircraftverse}, and it ships
  STEP/STL/point clouds rather than voxels; our corpus is matched in provenance, not in
  representation."""
new2=r"""\item \textbf{Corpus licence, representation, and provenance gaps.} The upstream corpus's
  licence is inconsistent between its own artifacts \citep{cobb2023aircraftverse}, and it
  ships STEP/STL/point clouds rather than voxels; our corpus is matched in provenance, not in
  representation. In addition $13.5\%$ of the voxel arrays have no manifest entry, so their
  design specifications and performance labels are unavailable. This does not affect any
  measurement here, all of which are computed from the arrays, but it forecloses
  condition-based analysis on those shapes. The corpus is also rejection-filtered on a
  $70\%$ largest-component criterion, so its connectivity is partly an acceptance-gate
  property; that is why the matched-sampler comparison, not the raw corpus fraction, carries
  the argument."""
assert old2 in s; s=s.replace(old2,new2,1)

# C3 residual: the novelty-exposure item should name the strongest single citation.
old3=r"""\item \textbf{Novelty exposure.} Connectivity as a validity criterion for generated meshes is
  standard in other subfields. Our claim rests on the specific combination---matched-sampler
  localisation with an oracle, on engineering voxel geometry, plus a quantified blindness
  calibration---and not on the bare observation that generators fragment shapes."""
new3=r"""\item \textbf{Novelty exposure.} The observation that local topology matters where geometric
  error is tolerable is not ours: \citet{behandish2019topological} state it for additive
  manufacturing in 2019, and enforcing a single connected component as a training objective
  is established in \citet{jignasu2024stitch,kadry2025anatomica,hu2024topologyaware,
  guo2025autoconnect}. Our claim rests on the specific combination---matched-sampler
  localisation with an oracle, on engineering voxel geometry, plus a quantified and partly
  proved blindness calibration---and not on the bare observation that generators fragment
  shapes. If a reader takes the thesis to be the observation, this paper is seven years late;
  if the thesis is that the reported metrics cannot see the defect, we know of no prior
  statement."""
assert old3 in s; s=s.replace(old3,new3,1)
open(p,"w",encoding="utf-8").write(s)
print("limitations: M5, M7, M8, C3 residuals added")
