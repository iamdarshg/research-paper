p="manuscript/main.tex"
s=open(p,encoding="utf-8").read()
old=r"""Second, largest-connected-component projection repairs
connectivity to $0.95$--$1.00$ while retaining $97.6$--$99.3\%$ of voxels and leaving
population diversity essentially unchanged, so the corruption is cheaply repairable debris
rather than unrecoverable structural damage."""
new=r"""Second, largest-connected-component projection repairs
connectivity to $0.96$--$1.00$ at a cost that depends sharply on the sampler: it retains a
median of $99.9$--$100\%$ of voxels for the oracle but only $71\%$ for the raw (unwhitened)
sampler at the largest width, where it deletes more than $20\%$ of the object in $61\%$ of
samples. We also show that this axis alone does \emph{not} reject a constant emitter, which
scores $1.000$ at one width, so connectivity must be reported jointly with a diversity
statistic."""
assert old in s; s=s.replace(old,new,1)
open(p,"w",encoding="utf-8").write(s)
print("abstract repair sentence corrected")
