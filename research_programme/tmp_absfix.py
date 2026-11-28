p="manuscript/main.tex"
s=open(p,encoding="utf-8").read()

# 1. Narrow the title: the validity-axis observation is prior art (C3).
old_t=r"""\title{\bfseries Topological Integrity Is the Validity Axis That\\
Voxel Generative Models Fail and Metrics Cannot See}"""
new_t=r"""\title{\bfseries Voxel Generators Fail Topological Integrity,\\
and the Standard Metrics Cannot See It}"""
assert old_t in s; s=s.replace(old_t,new_t,1)

# 2. Remove the "strict upper bound" claim and the "never exceeds" ceiling (C1/C4).
old_a=r"""A Gaussian oracle fitted directly to the aggregate posterior---the strongest
prior expressible from the first two latent moments, and therefore a strict upper bound on
what any learned prior could achieve given the same decoder---never exceeds
$0.68$ single-component in any of the eighteen (width, training-seed) configurations we
measured, and averages $0.56$; better training lifts \emph{reconstruction} connectivity to
$0.87$ without moving the oracle."""
new_a=r"""A Gaussian oracle fitted directly to the aggregate posterior---the strongest
prior expressible from the first two latent moments given the same decoder---reaches
$0.57 \pm 0.08$ single-component over 432 re-draws across eighteen (width, training-seed)
configurations, with no configuration averaging above $0.75$ and the corpus reference at
$1.000$; better training lifts \emph{reconstruction} connectivity to $0.87$ without moving
the oracle toward the corpus."""
assert old_a in s; s=s.replace(old_a,new_a,1)
open(p,"w",encoding="utf-8").write(s)
print("title narrowed; bound language removed")
