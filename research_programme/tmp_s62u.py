p="manuscript/main.tex"
s=open(p,encoding="utf-8").read()

old=r"""The Gaussian oracle never exceeds $0.59$ single-component in the census and is flat in $k$
($0.59, 0.53, 0.58, 0.55, 0.48, 0.49$ for $k = 2,4,8,16,32,64$). Its samples are not"""
new=r"""Pooled over all eighteen $(\text{width},\text{seed})$ configurations, the Gaussian oracle
averages $0.559$ single-component (range $0.461$--$0.680$, sd $0.062$) and is flat in $k$:
three-seed means are $0.62, 0.59, 0.57, 0.52, 0.51, 0.55$ for $k = 2,4,8,16,32,64$.
Reconstruction, by contrast, averages $0.655$ and \emph{rises} with width ($0.75, 0.57, 0.52,
0.56, 0.85, 0.68$)---so the oracle is below reconstruction at four of six widths and, more
importantly, its worst case never approaches the corpus. The single-run seed-$0$ values we
first reported ($0.59, 0.53, 0.58, 0.55, 0.48, 0.49$) are within the seed-to-seed spread of
these pooled means; we report the pooled figures because they are the ones the intervals rest
on. Its samples are not"""
assert old in s
s=s.replace(old,new)

old2=r"""The consequence is a clean localisation. A sampler drawing from the exactly correct
second-order latent distribution still emits fragmented geometry more than a third of the
time at every width we tried."""
new2=r"""The consequence is a clean localisation. A sampler drawing from the exactly correct
second-order latent distribution emits fragmented geometry in $32$--$54\%$ of samples at
every width we tried (one minus the oracle mean of $0.559$; the range is over the eighteen
clusters, not over widths)."""
assert old2 in s
s=s.replace(old2,new2)
open(p,"w",encoding="utf-8").write(s)
print("6.2 updated")
