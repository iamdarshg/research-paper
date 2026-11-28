p="manuscript/main.tex"
s=open(p,encoding="utf-8").read()
old=r"""  \caption{Topological integrity versus latent width $k$ at $32^3$, seed $0$,
  $n=128$ samples per arm, 26-connectivity on volumes thresholded at logit $>0$.
  Dashed line: held-out corpus. \textbf{recon} is the encode--decode path on held-out
  inputs---it already fails. \textbf{gauss} is the Gaussian oracle; it is flat across $k$
  and never approaches the corpus. \textbf{raw} collapses to $0.11$ at $k=64$.}"""
new=r"""  \caption{Topological integrity versus latent width $k$ at $32^3$, mean over three
  independent training seeds with error bars at $\pm1$ sd across seeds, $n=128$ samples per
  arm per seed, 26-connectivity on volumes thresholded at logit $>0$. Eighteen
  $(\text{width},\text{seed})$ clusters in total. Dashed line: held-out corpus. \textbf{recon}
  is the encode--decode path on held-out inputs---it already fails, and it is non-monotone in
  $k$. \textbf{gauss} is the Gaussian oracle; it is flat across $k$ and never approaches the
  corpus. \textbf{raw} falls to $0.18$ at $k=64$.}"""
assert old in s
s=s.replace(old,new)

old2=r"""  \caption{Fraction of samples that are a single 26-connected component, $32^3$, seed $0$,
  $n=128$ per generated arm ($n=831$ for reconstruction). Corpus reference $1.000$.}"""
new2=r"""  \caption{Fraction of samples that are a single 26-connected component, $32^3$, mean over
  three independent training seeds, $n=128$ per generated arm per seed ($n=831$ for
  reconstruction, evaluated once per seed). Corpus reference $1.000$. Per-seed values and the
  seed-to-seed spread are in the released statistics.}"""
assert old2 in s
s=s.replace(old2,new2)
open(p,"w",encoding="utf-8").write(s)
print("captions updated")
