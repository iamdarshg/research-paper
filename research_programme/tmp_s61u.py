p="manuscript/main.tex"
s=open(p,encoding="utf-8").read()
old=r"""asked to reproduce an input it was trained to represent---produces a single component in
$33$--$90\%$ of cases, varying non-monotonically with width, while per-voxel reconstruction
accuracy sits at $0.977$--$0.990$ throughout. Voxel accuracy is therefore uninformative
here, exactly as the sensitivity argument in Section~\ref{sec:blind} predicts."""
new=r"""asked to reproduce an input it was trained to represent---produces a single component in
$34$--$90\%$ of cases across the eighteen clusters (three-seed means $0.75, 0.57, 0.52, 0.56,
0.85, 0.68$ for $k=2\dots64$), varying non-monotonically with width, while per-voxel
reconstruction accuracy sits at $0.977$--$0.990$ throughout. Voxel accuracy is therefore
uninformative here, exactly as the sensitivity argument in Section~\ref{sec:blind} predicts.
The worst single configuration reaches $0.904$; the best reaches $0.337$. That spread is
itself a finding, and we report it rather than smoothing it: which width a practitioner
happens to pick moves reconstruction connectivity by more than half the range between
complete failure and success, with no monotone trend to guide the choice."""
assert old in s
s=s.replace(old,new)
open(p,"w",encoding="utf-8").write(s)
print("6.1 body updated")
