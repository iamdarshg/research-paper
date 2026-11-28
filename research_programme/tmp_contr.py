p="manuscript/main.tex"
s=open(p,encoding="utf-8").read()

old1=r"""  the latent's second-order statistics. It never exceeds $0.67$ single-component in any of
  the twelve capacity configurations we measured, its sample radii match the real latents'
  radii to within sampling error, and \emph{zero} eigenvalues are clamped by the covariance
  floor. Meanwhile better training lifts reconstruction connectivity from $0.49$ to $0.87$
  without lifting the oracle. The constraint is representational."""
new1=r"""  the latent's second-order statistics. Measured as a distribution over $432$ re-draws
  rather than as a single realisation, it reaches $0.57 \pm 0.08$ single-component with no
  configuration averaging above $0.75$, against a corpus reference of $1.000$; its sample
  radii match the real latents' radii to within sampling error, and \emph{zero} eigenvalues
  are clamped by the covariance floor. Meanwhile better training lifts reconstruction
  connectivity from $0.49$ to $0.87$ without lifting the oracle. The constraint is
  representational."""
assert old1 in s; s=s.replace(old1,new1,1)

old2=r"""\item \textbf{The corruption is real but cheap.} Largest-connected-component projection
  restores connectivity to $0.95$--$1.00$ at $97.6$--$99.3\%$ retained volume, identity IoU
  $0.914$--$0.975$, and no material diversity change. This is the finding that limits our
  claim, and we state it prominently because a reviewer would otherwise find it."""
new2=r"""\item \textbf{The corruption is real, and cheaper than we first claimed.} Largest-component
  projection restores connectivity to $0.96$--$1.00$, but its cost is arm-dependent: median
  voxel retention is $99.9$--$100\%$ for the oracle and $71\%$ for the raw sampler at the
  largest width, where $61\%$ of samples lose more than a fifth of the object. The axis also
  fails to reject a constant emitter. This is the finding that limits our claim, and we
  state it prominently because a reviewer would otherwise find it."""
assert old2 in s; s=s.replace(old2,new2,1)

old3=r"""\item \textbf{The standard metrics are structurally blind.} We inject controlled corruption
  into clean held-out shapes and measure what each standard metric does. A one-voxel slit
  takes the single-component fraction to zero at an accuracy cost of $4\times10^{-4}$. We
  give the reason: accuracy is volume-weighted, and a topology change costs asymptotically
  zero volume. The blindness is not confined to accuracy-type metrics: the seven
  design-bearing shape descriptors are unchanged under fragmentation, so a
  quality-diversity archive would be blind in the same way."""
new3=r"""\item \textbf{The standard metrics are structurally blind.} We inject controlled corruption
  into clean held-out shapes and measure what each standard metric does. A one-voxel slit
  takes the single-component fraction to zero at an accuracy cost of $4\times10^{-4}$. We
  give the reason and make it a proposition: every metric that factors through the
  confusion-matrix counts is invariant to the spatial arrangement of its errors, and
  topology is a function of arrangement, so no member of that family can separate two
  predictions with equal counts and different component counts. The blindness is not
  confined to accuracy-type metrics: the descriptor battery used by quality-diversity
  methods reduces to the largest component before measuring anything, so its vectors are
  identical for a fragmented shape and its repair by construction."""
assert old3 in s; s=s.replace(old3,new3,1)
open(p,"w",encoding="utf-8").write(s)
print("three contribution bullets corrected")
