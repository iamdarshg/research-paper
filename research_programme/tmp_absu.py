p="manuscript/main.tex"
s=open(p,encoding="utf-8").read()
old=r"""33--90\% of the time depending on latent width, and at matched occupancy the deficit
survives. A Gaussian oracle fitted directly to the aggregate posterior---the strongest
prior expressible from the first two latent moments, and therefore a strict upper bound on
what any learned prior could achieve given the same decoder---never exceeds
$0.67$ single-component in any of eleven configurations we measured, while better training
lifts \emph{reconstruction} connectivity to $0.87$. That dissociation localises the failure
in the latent/decoder representation rather than in the learned score model."""
new=r"""34--90\% of the time depending on latent width, and at matched occupancy the deficit
survives. A Gaussian oracle fitted directly to the aggregate posterior---the strongest
prior expressible from the first two latent moments, and therefore a strict upper bound on
what any learned prior could achieve given the same decoder---never exceeds
$0.68$ single-component in any of the eighteen (width, training-seed) configurations we
measured, and averages $0.56$; better training lifts \emph{reconstruction} connectivity to
$0.87$ without moving the oracle. That dissociation localises the failure in the
latent/decoder representation rather than in the learned score model."""
assert old in s; s=s.replace(old,new)

old2=r"""population diversity essentially unchanged, so the corruption is cheaply repairable debris
rather than unrecoverable structural damage. The defensible conclusion is therefore narrower"""
new2=r"""population diversity essentially unchanged, so the corruption is cheaply repairable debris
rather than unrecoverable structural damage. We also show that the descriptor battery used by
quality-diversity methods is blind to the same defect \emph{by construction}: it reduces each
shape to its largest component before measuring, so a fragmented shape and its repair receive
identical descriptor vectors and collide in the same archive cell with probability one. The
defensible conclusion is therefore narrower"""
assert old2 in s; s=s.replace(old2,new2)
open(p,"w",encoding="utf-8").write(s)
print("abstract updated")
