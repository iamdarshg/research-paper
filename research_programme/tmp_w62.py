p="manuscript/main.tex"
s=open(p,encoding="utf-8").read()
i=s.find(r"\subsection{The failure is representational")
j=s.find(r"\subsection{The defect survives a matched-occupancy control}")
new=r"""\subsection{The failure is representational, not prior-induced}
\label{sec:results:oracle}

Our first version of this section reported the oracle's connectivity as a maximum over one
draw per configuration, and called that maximum a bound. A reviewer showed that this is
wrong, and we report the correction here rather than quietly replacing the number, because
the error is instructive. The aggregate posterior $q_\phi(z)$ is estimated from a
reparameterised sample, so $m$, $U$, $\sigma$ and everything built from them---including the
oracle---are \emph{random variables}. `gd/connectivity.py` did not seed that draw, so each
configuration's oracle value was one realisation of a binomial count at $n=128$, and the
maximum over eighteen such realisations is a floor, not a ceiling. We now seed the posterior
(\texttt{POSTERIOR\_SEED}) and measure the distribution directly, $24$ draws per
configuration with a rebuilt posterior each time (432 draws per variance component;
\texttt{data/oracle\_ci.json}).

The result is that the oracle is a $\text{mean} \pm \text{sd}$ of $0.570 \pm 0.077$ pooled
over all configuration-level draws, with per-configuration means spanning $0.481$ to $0.747$
and per-configuration sd of $0.028$--$0.055$. The largest single draw anywhere in the grid is
$0.805$. Its within-configuration sd of about $0.041$ is the binomial sampling noise for
$128$ Bernoulli trials near $p=0.57$ ($\sqrt{p(1-p)/n} = 0.044$), i.e.\ the oracle's apparent
instability is almost entirely the measurement, not the model. What is \emph{not} explained
by that noise is the gap to the corpus: no configuration's mean is within $0.25$ of $1.000$,
and the corpus value is $1.000$ exactly.

Trend: the oracle is the \emph{most} monotone arm in $k$, not a flat one. Its per-width means
decline from $0.626$ at $k=2$ to $0.515$ at $k=64$ ($\rho = -0.83$, $p=0.042$). Reconstruction
connectivity, by contrast, is not monotone in width at all ($\rho = +0.14$, $p=0.79$;
values $0.75, 0.57, 0.52, 0.56, 0.85, 0.68$), and the reason is variance: $57\%$ of
reconstruction-connectivity variance is \emph{within} width, i.e.\ between training seeds
(seed spreads of $0.454$ and $0.562$ at $k=2$ and $k=4$ against an across-width range of
$0.34$). So the honest statement of the dissociation is not "reconstruction rises while the
oracle is flat" but the stronger and simpler one: \emph{reconstruction connectivity is
seed-dominated and unpredictable, the oracle's is stable and reproducibly far below the
corpus, and neither moves toward $1.000$ with width.} The learned samplers are worse than
the oracle at every width and degrade further with width ($\rho = -0.96$ for raw, $-0.97$ for
white), which is the ordering the matched-sampler design was built to expose.

The oracle's samples are not outside the decoder's training envelope: for every width the
Gaussian radius distribution matches the real latent radius distribution ($k=4$: median
$1.87$ versus $1.82$, $p_{99}$ $3.65$ versus $3.71$, fraction beyond the real maximum
$0.0000$; $k=16$ and $k=64$ also $0.0000$; $k=32$ $0.0020$), and \emph{zero} eigenvalues are
clamped by the covariance floor at every width. The latent is also far less anisotropic than
the anisotropy story would suggest ($\sigma_{\max}/\sigma_{\min} = 1.17, 1.71, 2.20, 4.49$ for
$k=4,16,32,64$).

The consequence is a localisation, stated at the strength the evidence supports. A sampler
drawing from the exactly correct second-order latent distribution emits fragmented geometry
in roughly $4$ of every $10$ samples, at every width, with no configuration averaging better
than $0.75$. Improving the score model cannot close that gap, because the score model is not
what is being measured---the gap survives the best prior expressible from the first two
latent moments. The decoder, or the latent parameterisation it is paired with, is where the
loss sits. Section~\ref{sec:capacity} adds a training-budget dissociation, and
Section~\ref{sec:limits} states what this does and does not say about other architecture
families.

"""
s=s[:i]+new+s[j:]
open(p,"w",encoding="utf-8").write(s)
print("6.2 rewritten")
