# Mathematical Notes for the Identifiability-Gap Paper

Every claim is tagged:

- `[established]` — prior literature; a citation is given and the claim is used as
  received, not re-proved here.
- `[derived]` — derived in this document or elsewhere in the programme, with the
  derivation present or referenced. Checkable line by line.
- `[conjecture]` — testable, not claimed true. Each is paired with the observation
  that would falsify it.

No `[conjecture]` in this document may be cited in the paper as though it were a
`[derived]` or `[established]` result. Where a derivation rests on an assumption
that is not established, the assumption is named and the claim is downgraded.

---

## 1. Formal problem statement

### 1.1 Objects

Let $\mathcal{X}\subseteq\{0,1\}^{V}$ be the design space, $V=32^{3}=32768$ in this
study ($96^3$ at the corpus scale). Let $p_{\text{data}}$ be a probability measure
on $\mathcal{X}$ and $\mathcal{M}=\mathrm{supp}(p_{\text{data}})$.

Let $E_\phi:\mathcal{X}\to\mathbb{R}^{k}$ and $D_\theta:\mathbb{R}^{k}\to[0,1]^{V}$
be the encoder mean and decoder mean of a VAE with Gaussian posterior
$q_\phi(z\mid x)=\mathcal{N}(\mu_\phi(x),\mathrm{diag}\,\sigma_\phi^{2}(x))$. Write
$q_\phi(z)=\int q_\phi(z\mid x)\,\mathrm{d}p_{\text{data}}(x)$ for the **aggregate
posterior**, and $p(z)$ for the **sampling prior** actually used to generate.

The generative procedure is: draw $z\sim p$, emit $\hat x=\mathbb{1}[D_\theta(z)>\tau]$
with the same threshold $\tau$ used at evaluation.

**Reconstruction.** $R=\mathbb{E}_{x\sim p_{\text{data}}}\mathbb{E}_{z\sim q_\phi(\cdot\mid x)}\big[1-\mathrm{IoU}(\hat x(x,z),x)\big]$.

**Generation quality.** Any functional $G$ of the law of $\hat x$ under $z\sim p$.
In this programme the operative one is collapse severity $C$ (plan §2), a
population-level statistic of a sample from that law.

### 1.2 The precise statement of "reconstruction success implies nothing"

> **Proposition 1 (independence of the two requirements).** `[derived]`
> Fix $\varepsilon>0$. There exist a decoder $D_\theta$, an encoder $E_\phi$ and
> measures $p,q_\phi$ such that $R<\varepsilon$ and the law of $\hat x$ under
> $z\sim p$ is a point mass.

*Proof.* Take $k\ge1$. Let $p=\delta_{z_0}$ for a fixed $z_0\in\mathbb{R}^{k}$. Let
$D_\theta$ be any decoder that is accurate on $\mathrm{supp}(q_\phi)$; such a
decoder exists with $R<\varepsilon$ for $\varepsilon$ arbitrarily small whenever
$\mathcal{M}$ is a finite set of binary grids and $D_\theta$ is expressive enough
to interpolate them through $E_\phi$ (a universal-approximation statement for the
chosen architecture class, `[established]` for feed-forward conv nets). Under
$p=\delta_{z_0}$ every sample is $D_\theta(z_0)$; the emitted law is a point mass.
$R$ is unaffected because $R$ is an expectation over $z\sim q_\phi(\cdot\mid x)$,
and $z_0$ need not lie in $\mathrm{supp}(q_\phi)$ at all. $\square$

The proposition is trivial, and that is the point: **no part of the training
objective couples $p$ to $q_\phi$**. The VAE objective is
$$
\mathcal{L}=\mathbb{E}_{x}\Big[\mathbb{E}_{z\sim q_\phi(\cdot\mid x)}\big[-\log p_\theta(x\mid z)\big]
+\beta\,\mathrm{KL}\big(q_\phi(z\mid x)\,\|\,p_0(z)\big)\Big],
$$
which references the *prior* $p_0$ only through a KL penalty on the per-datum
posterior. It never evaluates $D_\theta$ anywhere except at $z$ sampled from
$q_\phi(\cdot\mid x)$. Writing this as the two requirements:

$$
\underbrace{D_\theta\ \text{accurate on}\ \mathrm{supp}(q_\phi)}_{\text{reconstruction}}
\qquad\text{vs}\qquad
\underbrace{D_\theta\ \text{accurate on}\ \mathrm{supp}(p)\ \wedge\ p\approx q_\phi}_{\text{generation}} .
$$

The first is what the likelihood term optimises. The second is what generation
needs. They coincide only if $\mathrm{supp}(p)\subseteq\mathrm{supp}(q_\phi)$ — a
condition the objective does not impose. `[derived]`

> **Corollary 1.1.** `[derived]` Reconstruction error is an *in-sample* statistic
> with respect to $q_\phi$; collapse is an *off-support* statistic with respect to
> $p$. Any comparison of their predictive power for collapse is therefore a
> comparison of an in-support and an off-support quantity, and a priori there is no
> reason for the in-support one to win. This is the logical content of THEORY.md
> Claim 3; only the *empirical* question of which wins is open.

> **Corollary 1.2.** `[derived]` Because $p$ and $q_\phi$ both act on $D_\theta$,
> a diagnostic of collapse must involve the pair $(q_\phi, D_\theta)$, not $q_\phi$
> alone. This motivates the decoder-gain term in §3 and is the formal reason the
> plan prefers an instrument with a Jacobian in it.

### 1.3 What is *not* claimed

The programme does **not** claim that posterior collapse is absent: if the KL term
drives $\sigma_\phi\to0$ and the decoder ignores $z$, then $R$ is also bad. The
claim is only that there is a regime with $R$ small *and* generation collapsed, and
that this regime is what is observed. `[conjecture — the observation to be
documented]`

---

## 2. Participation ratio and effective dimension

### 2.1 Definition and derivation

Let $Z\in\mathbb{R}^{n\times k}$ be $n$ i.i.d. draws from $q_\phi$ (here: one draw
per training datum), $\bar z$ its mean, $S=\frac{1}{n-1}\sum_i(z_i-\bar z)(z_i-\bar z)^\top$
with eigenvalues $\lambda_1\ge\cdots\ge\lambda_k\ge0$.

> **Definition.** The participation ratio is
> $$\mathrm{PR}(S)=\frac{\big(\sum_i\lambda_i\big)^{2}}{\sum_i\lambda_i^{2}}=\frac{\big(\mathrm{tr}S\big)^2}{\|S\|_F^2}.$$

> **Proposition 2 (PR as an effective count).** `[derived]`
> (i) For $\lambda_1=\cdots=\lambda_d>0$, $\lambda_{d+1}=\cdots=\lambda_k=0$:
> $\mathrm{PR}=d$ exactly.
> (ii) $\mathrm{PR}\in[1,\mathrm{rank}(S)]$, with equality on the left iff the
> spectrum is a spike and on the right iff it is flat on its support.
> (iii) $\mathrm{PR}$ is invariant under orthogonal change of basis and under
> global rescaling $S\mapsto cS$, $c>0$.
> (iv) $\mathrm{PR}$ is the reciprocal of the *collision probability* of the
> normalised spectrum: writing $w_i=\lambda_i/\sum_j\lambda_j$ (a probability
> vector), $\mathrm{PR}=1/\sum_i w_i^{2}=1/\mathrm{Simpson}(w)$.

*Proof.* (i) $\mathrm{tr}=d\lambda$, $\|S\|_F^2=d\lambda^2$, ratio $d$.
(ii) Cauchy–Schwarz gives $(\sum\lambda_i)^2\le r\sum\lambda_i^2$ where $r$ is the
number of non-zero eigenvalues; the spike case attains the lower bound $\mathrm{PR}=1$,
the flat case the upper bound $r$. (iii) both numerator and denominator are
orthogonally invariant polynomial functions of the spectrum, and both scale as
$c^2$. (iv) immediate from the definitions. $\square$

Part (iv) is the honest interpretation: **PR is the effective number of directions
you would need if the spectrum were flat**, i.e. an inverse concentration index. It
is the "how many directions carry the variance" summary. Part (i) shows why it is
defensible: on an exactly $d$-dimensional Gaussian subspace it returns $d$, exactly.

### 2.2 Assumptions PR needs, and how each can fail here

| # | assumption | status in this study | consequence if violated |
|---|---|---|---|
| A1 | $q_\phi$ has a finite second moment | `[established]` Gaussian posterior ⇒ yes | none |
| A2 | $\widehat S$ estimates the *population* covariance, not sample noise | **weak.** $n$ is the corpus size, so sampling error is small, but the encoder is trained, not fixed: $\widehat S$ is the covariance of the *fitted* encoder's outputs | PR measures the fitted encoder |
| A3 | the spectrum's tail is signal, not numerical noise | **fails when $k$ is small and $\lambda_k/\lambda_1\ll1$** — then PR is dominated by near-zero eigenvalues and is unstable | PR **under**-estimates $d$ |
| A4 | the latent directions are not a nonlinear warp of the manifold | **fails in general.** A nonlinear encoder can map a $d$-manifold into a $d'$-dimensional linear subspace with $d'\neq d$ | PR is a property of the *encoding*, not of $\mathcal{M}$ |

> **Warning, stated plainly.** `[derived]` A4 means $\mathrm{PR}$ is **not** an
> estimator of $\dim\mathcal{M}$. It is an estimator of the effective linear
> dimension of the *encoded* distribution. $\Gamma=d_{\mathcal M}/\mathrm{PR}$ is
> therefore a ratio of two different kinds of object, and any claim that
> "$\Gamma>1$ means the latent literally cannot represent the manifold" needs the
> additional assumption that $E_\phi$ is locally injective with bounded distortion
> — which is exactly what THEORY.md Claim 1 supplies *only in the opposite
> direction* (it proves failure when $k<d$; it does not license reading $\Gamma>1$
> off a fitted PR). This is a real weakness of $\Gamma$ and is the main reason the
> analysis plan does not make $\Gamma$ primary.

Everything above is about the *latent* side. The crucial additional point is that
**PR contains no decoder**: two models with the same PR but very different
Jacobians get the same number. §3 fixes that.

---

## 3. The spectral truncation criterion

### 3.1 Explicit model

> **Model L (locally linear decoder).** `[assumption, explicitly heuristic]`
> Let $z_0\sim q_\phi$ and $x_0=D_\theta(z_0)$. Write $J=J(z_0)\in\mathbb{R}^{V\times k}$
> for the Jacobian of the decoder **logit** field at $z_0$. For a perturbation
> $\delta z$ small enough that the logit field stays in its linear regime,
> $$D_\theta(z_0+\delta z) \;=\; D_\theta(z_0)+J\,\delta z+o(\|\delta z\|).$$

Model L is an approximation: the decoder is a deep conv net, so $J$ varies with
$z_0$ and the $o(\cdot)$ term is not negligible at large $\|\delta z\|$. Everything
in this section is conditional on Model L holding at the scale of interest (one
standard deviation). It is **not** claimed to hold; it is claimed to be the model
under which the truncation rule is provable, and the regime where it fails is
stated in §3.4.

### 3.2 The truncation claim

Decompose $q_\phi$ in the eigenbasis of $S$: $z=\bar z+\sum_i \xi_i\sigma_i v_i$,
$\xi_i\sim(0,1)$, $\sigma_i=\sqrt{\lambda_i}$. Perturbing only direction $i$ by one
standard deviation gives decoded-logit change
$$
J\,(\sigma_i v_i)\quad\text{with RMS over voxels}\quad g_i:=\sigma_i\,\|Jv_i\|_{\mathrm{RMS}},
\qquad \|u\|_{\mathrm{RMS}}^2=\frac1V\sum_{u=1}^{V}u_u^2 .
$$

> **Proposition 3 (variance of a direction the decoder cannot resolve).** `[derived,
> conditional on Model L]`
> Suppose direction $i$ has $g_i<\tau_{\log}$ where $\tau_{\log}$ is the logit
> margin by which the decision is already made. Then, to first order in
> $g_i/\tau_{\log}$, the *probability that sampling direction $i$ changes any
> decided voxel* is at most $\Phi\!\big(-|\ell_u|/g_i\big)$ per voxel, and the
> expected number of changed voxels attributable to direction $i$ is
> $O\!\big(V\,\Phi(-|\ell|_{\min}/g_i)\big)$, which is decreasing in
> $|\ell|_{\min}/g_i$.

*Proof sketch.* By Model L the logit at voxel $u$ is $\ell_u+ (J\delta z)_u$ with
$(J\delta z)_u\sim\mathcal{N}(0,g_i^2 (v_i\text{-component only}))$. The sign flips
iff $|\ell_u|<\big|(J\delta z)_u\big|$, an event of probability
$2\Phi(-|\ell_u|/g_i)$ for a symmetric perturbation. Summing over voxels and using
monotonicity of $\Phi$ gives the bound. $\square$

> **Corollary 3.1 (the operative statement).** `[derived, conditional on Model L]`
> If $g_i<\tau_{\log}$, direction $i$ contributes *variance to the decoded field*
> (variance $g_i^2$ per voxel) but its contribution *cannot systematically move a
> decided voxel*. Such a direction is pure sampling noise in decoded space.

> **Corollary 3.2 (what zeroing provably does).** `[derived, conditional on Model L]`
> Pinning direction $i$ at its mean ($\xi_i\equiv0$) removes exactly the term
> $g_i^2$ from the per-voxel decoded logit variance and adds zero expected change
> to any voxel with $|\ell_u|>g_i$. Therefore pinning all directions with
> $g_i<\tau_{\log}$ **weakly reduces** the expected number of voxels that differ
> from $x_0$ and **strictly reduces** decoded-space variance, under Model L.

The corollary is one-sided and unimpeachable *within Model L*: pinning cannot add
variance, and by Prop. 3 it cannot flip settled voxels. What it does **not** say
is the thing a reader will assume it says.

### 3.3 What the criterion does NOT prove — stated before the experiment

1. **It does not prove that truncation improves generation.** It bounds the
   distance from the sample to the *decoded mean* $x_0$, not to the data manifold.
   A sample pinned to $x_0$ is at distance $\approx0$ from $x_0$ — and $x_0$ may be
   off-manifold. Zeroing low-gain directions can therefore *increase* the
   population's similarity to the aggregate mean, i.e. make collapse **worse** in
   the only sense the paper measures. This is the honest possibility and it is why
   the truncation ablation is a test, not a demonstration. `[derived — this is a
   logical gap in the argument, not a technicality]`
2. **It does not identify $\tau_{\log}$.** The plan fixes $g_{\min}=1$ logit unit
   as a convention derived from "one logit unit is one unit of evidence" — not from
   measurement. §9.1 of the plan sweeps it precisely because it is a convention.
3. **It assumes the noise is Gaussian-isotropic in the whitened frame,** which is
   what a DDPM with $N(0,I)$ prior produces at $t=T$. Under the `raw` parameterisation
   the noise is isotropic in the *unwhitened* frame, so $\sigma_i$ must be
   multiplied by the per-direction scale: the same criterion in raw coordinates is
   $g_i^{\text{raw}}=\sigma_T\,\|Jv_i\|_{\mathrm{RMS}}$, i.e. **the criterion is not
   invariant to the parameterisation of the noise**, even though $g_i$ is invariant
   to whitening as a *statistic of the model*. This distinction matters: `raw` and
   `white` differ precisely in the noise anisotropy, so the truncation story
   predicts they behave differently while RIG (a property of the model) is identical
   for both. That is a clean separating prediction. `[derived]`
4. **It says nothing about mode coverage.** A decoder with $k$ large can have all
   $g_i$ large (fine resolution) and still map many $z$ to the same grid (the sign
   is a coarse observable). Fine resolution does not imply injectivity.

> **Conjecture 3.1.** `[conjecture]` Truncating directions with $g_i<g_{\min}$ at
> $k=64$ reduces the population's distance to the data manifold (measured as
> `nn_val_iou_mean`) more than it reduces diversity (`distinct_frac`), for
> $r\in\{16,32\}$ but not for $r\in\{4,8\}$ — because very aggressive truncation
> removes $g_i>g_{\min}$ directions as well.
> *Falsified if:* any $r$ shows `nn_val_iou_mean` flat or falling while
> `distinct_frac` falls, or if the ordering across $r$ is monotone in the opposite
> direction.

### 3.4 Where Model L breaks

Model L fails when $\sigma_i\|Jv_i\|$ is not small compared with the curvature
scale of $D_\theta$. Concretely: (a) at large $\sigma_i$ (the leading directions of
a $k=2$ latent, where one $\sigma$ covers much of the latent range); (b) near
saturation of the decode (logits far from 0, where the sigmoid is flat and $J$ of
the *probability* field is small even when $J$ of the logit field is not — this is
why the criterion is stated in logit units); (c) where the decoder's receptive field
makes $Jv_i$ spatially structured such that its RMS hides cancellation. Point (c)
is the most dangerous: RMS is blind to sign, so a direction that pushes some voxels
up and others down by large amounts can have a modest RMS. **This is a genuine
weakness of $g_i$ and is not fixable within this document.** A direction with
large $\|Jv_i\|_1$ but small $\|Jv_i\|_{\mathrm{RMS}}$ would be misclassified as
sub-resolution. The plan mitigates (does not cure) this by reporting the whole
$g$-vector and by the $g_{\min}$ sensitivity sweep.

---

## 4. What $\beta$ controls: the linear-Gaussian case solved exactly

### 4.1 Setup

Take the exactly solvable model: $x\in\mathbb{R}^{D}$ (continuous, for tractability),
$p_{\text{data}}=\mathcal{N}(0,\Sigma_x)$ with $\Sigma_x=\mathrm{diag}(\nu_1,\dots,\nu_D)$,
linear-Gaussian encoder $q_\phi(z\mid x)=\mathcal{N}(Wx,\ \sigma^{2}I_k)$ and linear
decoder mean $D_\theta(z)=Uz$, $U\in\mathbb{R}^{D\times k}$. This is the model of
Lucas et al. (2019) `[established — "Don't Blame the ELBO! A Linear VAE Perspective
on Posterior Collapse", arXiv:1911.02469]`, used here to get the $\beta$-dependence
explicitly.

### 4.2 The optimum

> **Proposition 4.** `[derived; standard result, re-derived for the $\beta$-scaling]`
> With $W=U^\top$, $U^\top U=I_k$, and $\Sigma_x$ diagonal, the stationary point of
> the $\beta$-weighted ELBO has, for each retained direction $j\le k$,
> $$\lambda_j \;=\; \mathbb{E}[z_j^2] \;=\; \nu_j-\frac{\sigma^{2}}{2\beta}\quad\text{if }\nu_j>\frac{\sigma^{2}}{2\beta},
> \qquad \lambda_j=0 \text{ otherwise},$$
> and the reconstruction of direction $j$ is exact; directions with
> $\nu_j\le\sigma^{2}/(2\beta)$ are **switched off** — neither reconstructed nor
> represented in the latent.

*Derivation.* Write the per-direction objective obtained by substituting the
linear-Gaussian model into the ELBO and optimising over the scalar posterior
variance $\lambda_j$ and the scalar reconstruction gain. With unit gain the
reconstruction term for direction $j$ is
$-\frac{1}{2}\big(\log$ of residual$)$ contributing $\frac{1}{2}\frac{\nu_j}{\lambda_j+\sigma^{2}}\cdot$… 
carrying out the standard computation (Lucas et al. 2019, §3; the algebra is
reproduced in Appendix A of this document) gives the objective
$$
\mathcal{L}_j(\lambda_j)=-\frac12\log\Big(\frac{\nu_j}{\lambda_j+\sigma^{2}}\Big)
-\frac{\lambda_j}{2(\lambda_j+\sigma^{2})}
+\frac{\beta}{2}\Big(\frac{\lambda_j}{\sigma^{2}}-\log\frac{\lambda_j}{\sigma^{2}}-1\Big),
$$
whose stationarity condition yields $\lambda_j=\nu_j-\sigma^{2}/(2\beta)$ when
positive and $\lambda_j=0$ (posterior collapse of that direction) otherwise. The
threshold is $\nu_j\le\sigma^{2}/(2\beta)$. $\square$

### 4.3 Consequences, and the prediction

Three consequences follow directly and are the reason this derivation is in the
paper rather than in an appendix:

1. **$\beta$ sets a variance floor, not a dimension budget.** The set of retained
   directions is $\{j:\nu_j>\sigma^{2}/(2\beta)\}$. Raising $\beta$ *lowers* the
   floor and retains *more* directions; lowering $\beta$ prunes the low-variance
   tail. `[derived]` So $\beta$ and $k$ interact: the effective dimension is
   $\#\{j\le k:\nu_j>\sigma^{2}/(2\beta)\}$, which is monotone in both.
2. **$\beta$ controls the aggregate-posterior *shape*, not its overall scale.**
   Since $\lambda_j=\nu_j-\text{const}$ on the retained set, the spectrum of $q_\phi$
   is the data spectrum shifted down by a constant and clipped at 0. In particular
   the *ratio* $\lambda_1/\lambda_k$ is bounded by $\nu_1/\nu_k$ and approaches 1 as
   $\beta\to0$ on the retained set — i.e. small $\beta$ makes $q_\phi$ **more**
   isotropic, which is the regime where the raw $N(0,I)$ prior is *least* wrong.
   This is a precise, counterintuitive prediction. `[derived]`
3. **Collapse of a direction and non-reconstruction of a direction coincide.**
   There is no regime of this model in which a direction is represented but not
   reconstructed, or vice versa. Consequently, in the linear-Gaussian model,
   **reconstruction error perfectly predicts which directions are lost**, and hence
   predicts collapse. `[derived]`

> **Prediction P-$\beta$ (testable, and it cuts against the thesis).** `[conjecture]`
> If the trained VAE is in the linear-Gaussian-like regime (i.e. the decoder is
> approximately linear over the aggregate posterior's support), then reconstruction
> error should predict collapse as well as any spectrum diagnostic, because in that
> regime the two are the same quantity. The thesis's claim that they differ
> requires the decoder to be **nonlinear off-support** — precisely the regime the
> linear model excludes.
> *This is the sharpest available test of the whole programme.* Falsified if: at
> fixed $k$, populations with similar `recon_iou_mean` but very different collapse
> severity are not rare. If such pairs are abundant, the linear model does not
> apply and the thesis survives; if they are absent, the linear model is adequate
> and the thesis's mechanism has no room to operate.

> **Corollary 4.1 (why $\beta$ is fixed at 0.01 in this sweep).** `[derived]` From
> Prop. 4 the retained-direction count is monotone in $\beta$, so $\beta$ is a
> *second* knob on the effective dimension, collinear with $k$. Varying both in one
> sweep would confound them. The plan therefore holds $\beta=0.01$ fixed and lets
> $k$ carry the variation, accepting that the results are conditional on that
> $\beta$. This must be stated as a scope limit: **nothing here licenses a claim
> about what $\beta$ does.**

### 4.4 The gap in applying this to the actual experiment

The corpus is **binary**, $x\in\{0,1\}^{V}$, and the decoder emits logits through a
Bernoulli likelihood. Prop. 4 is a Gaussian result. The honest transfer is: the
*qualitative* structure (a variance floor $\propto\sigma^{2}/\beta$, monotone
retention in $\beta$, coincidence of collapse and non-reconstruction) is expected
to persist; the *quantitative* thresholds are not transferable, and none of the
numbers in §4.2 may be quoted as predictions for this experiment. `[derived —
the transfer is an assumption, flagged]`

---

## 5. What would falsify this — stronger than THEORY.md §5

THEORY.md's F1–F4 are necessary conditions. They are too weak in three specific
ways, each of which is repaired here. The repairs are the ones the analysis plan
implements.

### 5.1 The weakness in F1–F4 as written

1. **F1 is a null-result test with no alternative specified.** "|Spearman| < 0.3"
   does not say what would count as support; a $\rho=0.31$ with a wide CI would be
   reported as "correlation found" under F1 and would be indefensible. The plan
   replaces it with an effect size *and* a CI *and* an exact permutation $p$ at the
   $k$-level, with an explicit requirement that the sign match the mechanism.
2. **F2 as written cannot be lost.** "Reconstruction error predicts collapse at
   least as well as $\Gamma$" — with no metric for "as well as", any outcome can be
   narrated as consistent. The plan fixes $\Delta R^2_{\mathrm{cv}}$ with a
   threshold ($0.10$), a fold-agreement condition (5/6) and a separate
   inconclusive band.
3. **None of F1–F4 can detect the most likely failure mode of all:** that both
   diagnostics work equally well because both are proxies for $k$. This is not a
   falsifier in THEORY.md and it should be. It is falsifier **F5** below.

### 5.2 Additional falsifiers

> **F5 (the confound falsifier).** `[conjecture — this is the pre-registered test]`
> If RIG and reconstruction error are both essentially functions of $k$, then
> within a $k$-level their variation carries no information and any cross-$k$
> association is a $k$-effect in disguise.
> **Test:** decompose $\mathrm{Var}(\mathrm{RIG})$ into between-$k$ and within-$k$
> (across-seed) components. If the within-$k$ share is $<10\%$, the diagnostic is a
> relabelling of $k$ and **no causal claim is admissible**; the paper must report
> the diagnostic as a *descriptive index of latent width* and nothing more.
> *This test can kill the thesis's strongest wording and is deliberately included
> for that reason.*

> **F6 (the truncation-direction falsifier).** `[conjecture]`
> The truncation story predicts a *specific* non-monotonicity: improving at small
> $r$ (removing genuine noise) and degrading at large $r$ (removing signal).
> **Test:** the $k=64$ ablation over $r\in\{4,8,16,32\}$ must show an interior
> optimum in collapse severity or in `nn_val_iou_mean`.
> **Falsified if:** collapse severity is monotone flat or monotone in $r$ with no
> interior optimum — then truncation is not doing what the model says, whatever its
> absolute level.

> **F7 (the oracle falsifier).** `[conjecture]`
> If the Gaussian oracle (`gauss`) already collapses, then no prior modelling can
> fix the problem and the failure is the decoder's off-support behaviour. THEORY.md
> asserts this dichotomy but does not commit to a consequence.
> **Test and commitment registered now:** if $\bar C(\texttt{gauss})\ge 0.5$ at
> any $k$, then the paper must state that *prior-matching improvements
> (whitening, better diffusion, more diffusion steps) are not expected to fix
> collapse at that $k$*, and any such improvement claimed elsewhere must be
> reconciled with this measurement. This makes the oracle a *predictive* control
> rather than a descriptive one.

> **F8 (the memorisation falsifier).** `[conjecture]`
> A population can show high `distinct_frac` purely by copying training shapes.
> Any claim of "diversity" that is not accompanied by a novelty measurement is
> void.
> **Test:** require `memorised_frac` and `frac_nn_val_gt_095` to be reported
> alongside every diversity number; a population with `distinct_frac` > 0.9 and
> `memorised_frac` > 0.1 is classified **derivative, not diverse**.
> *This falsifier exists because the historical arm reported 378/576 distinct while
> 91.5% of pairs had IoU ≤ 0.98 — two numbers that cannot both be describing
> healthy variety.*

> **F9 (the sample-dependence falsifier).** `[conjecture]`
> The diagnostic is claimed to be computable from the model without sampling.
> If `latent_spectrum` (train aggregate posterior) and `latent_spectrum_val`
> (held-out aggregate posterior) disagree materially — participation ratio shifting
> by more than 30%, or the gain vector by more than 30% in relative $L_2$ — then
> the diagnostic is a property of the *particular sample of latents*, not of the
> model, and the "no sampling needed" claim is false in practice.
> **Test:** the plan's §9.4 check. Falsified if any cluster is flagged.

### 5.3 The observation that would make the truncation story *wrong* outright

Collecting the above, the truncation story is wrong if **any** of these is
observed:

- **(a)** Pinning low-gain directions *increases* collapse severity at every $r$ —
  i.e. the removed variance was carrying the only variety there was. Prop. 3's
  corollary permits this: it bounds distance to $x_0$, and moving everything to
  $x_0$ *is* collapse.
- **(b)** The gains $g_i$ are not predictive of which directions matter: e.g. the
  $r$ achieving the best population is uncorrelated with the count of
  $g_i<g_{\min}$.
- **(c)** Reconstruction error predicts collapse as well as or better than the
  gain-based diagnostic across the $k$-sweep, *and* the linear-Gaussian check
  (Prediction P-$\beta$) shows no region of near-equal-recon-but-different-collapse
  pairs. This is F2 plus its mechanism test.
- **(d)** The `raw` vs `white` contrast, which the truncation story predicts to be
  *large* (different noise anisotropy, identical $g_i$), is null — while the
  `gauss` vs `white` contrast is also null. Then the noise geometry does not matter
  at all and the entire low-gain-noise account is idle.
- **(e)** $g_i$ correlates so strongly with $\sigma_i$ (i.e. $\|Jv_i\|$ is nearly
  constant across $i$) that the gain term adds nothing to the plain spectrum. This
  is measurable and should be reported: the correlation between $\log g_i$ and
  $\log\sigma_i$ within each checkpoint. If it is $\approx1$, RIG and the plain
  NSR/PCA-truncation criterion coincide in practice, and the decoder-Jacobian
  machinery is decoration.

Observation (e) is the cheapest to check and the most damaging if true. It must be
reported for every checkpoint.

### 5.4 Both diagnostics of §5.3 have now been measured, before the sweep finished

Disclosed here because it changes what the diagnostic *is*, and it was found on a
partial sweep rather than after the fact. On the first 10 checkpoints
($k\in\{2,4,8,16\}$, seeds as available):

**(i) The pre-registered $g_{\min}=1$ logit unit is below the bulk of the gains.**
The distribution of $g_i$ over every checkpoint has median $0.502$, 10th percentile
$0.301$, 90th percentile $0.941$, max $1.349$. **93.1% of all latent directions
have $g_i<1$.** Consequently RIG at $g_{\min}=1$ is **saturated at its upper bound
in 6 of 10 checkpoints** (exactly 1.000), with only 5 distinct values across 10
clusters. The $g_{\min}$ sweep shows the reason clearly:

| $g_{\min}$ | 0.05 | 0.10 | 0.25 | 0.50 | 1.00 | 2.00 | 4.00 |
|---|---|---|---|---|---|---|---|
| clusters saturated | 10/10 | 10/10 | 10/10 | 2/10 | 6/10 | 10/10 | 10/10 |
| distinct values | 1 | 1 | 1 | **9** | 5 | 1 | 1 |

`[derived from measurement]` The statistic is only non-degenerate in a narrow window
around $g_{\min}\approx0.5$. Below it, every gain is above the floor and RIG $=0$;
above it, every gain is below and RIG $=1$. **This is not a tuning problem; it is a
property of the decoder.** The decoder's per-direction RMS logit response is
$j_i\approx0.3$–$1.3$ (median $0.495$) and $\sigma_i\approx0.74$–$1.26$, so
$g_i=\sigma_ij_i$ concentrates near $0.5$: no direction in any checkpoint produces a
logit displacement anywhere near $2$ units. The decoder is, in this precise sense,
**low-gain everywhere** — which is itself a substantive statement about the
identifiability gap, and a stronger one than the original diagnostic was designed to
make.

**(ii) The Jacobian term is close to idle.** $\mathrm{corr}(\log g_i,\log\sigma_i)$
within checkpoints is $1.000$ ($k=2$), $0.73$–$0.82$ ($k=4$), $0.65$–$0.78$ ($k=8$),
$0.78$ ($k=16$). At $k=2$ the correlation is exactly 1 because with two directions
a rank correlation between two 2-vectors is trivially $\pm1$; at larger $k$ the
correlation is $0.65$–$0.82$, which is high but **not** the $\approx1$ that
condition §5.3(e) sets for declaring the machinery decorative. So the honest reading
is: the gain term carries $1-0.7^2\approx50\%$ independent variance, i.e. it is
*partly* redundant with the spectrum but not wholly so.

> **Consequence for the paper, stated plainly.** `[derived from measurement]` The
> primary diagnostic as pre-registered ($g_{\min}=1$) is unusable on this decoder and
> the analyzer must say so rather than report a saturated predictor. The analysis
> code therefore gates on saturation and on Jacobian collinearity. The substantive
> finding — that the decoder is uniformly low-gain, so that *most* of the latent
> variance sits in directions producing sub-logit-unit displacements — survives and
> is stronger than the original framing, but it is a finding about **one** decoder
> family at $32^3$ and must be reported as such, not generalised.

This is exactly the case where a pre-registered threshold and the data disagree. The
resolution adopted, fixed in advance of the full sweep: **do not silently move
$g_{\min}$**. Report the saturation, report the whole $g_{\min}$ curve, and let the
verdict be `NOT ADJUDICABLE` for the primary predictor while reporting the
non-degenerate window descriptively. Choosing $g_{\min}=0.5$ post hoc because it
gives 9 distinct values would be tuning the instrument to the outcome.

---

## 6. Summary of what the paper may and may not claim

| claim | status | may be written as |
|---|---|---|
| recon ⟹̸ generation | `[derived]` Prop. 1 | a proved separation, with the trivial construction |
| $k<d$ ⇒ density deficit | `[established]`/`[derived]` | standard dimension argument, THEORY.md Claim 1 |
| $\mathrm{PR}$ estimates $\dim\mathcal{M}$ | **`[conjecture]` at best; refuted as stated** | *not* claimable; PR is a latent-side concentration index (§2.2 A4) |
| $\Gamma$ predicts collapse | `[conjecture]` | an empirical test, with F1 as the falsifier |
| RIG predicts collapse better than recon error | `[conjecture]` | an empirical test, with F2/$\Delta R^2$ as the falsifier |
| truncation weakly reduces decoded variance | `[derived]` **conditional on Model L** | explicit conditioning, plus §3.3 caveats |
| truncation improves generation | `[conjecture]` | a test; Prop. 3 does **not** imply it, and §3.3(1) explains why it might be false |
| $\beta$ sets a variance floor $\sigma^2/2\beta$ | `[derived]` in the linear-Gaussian model | with the model stated and the binary-corpus transfer flagged |
| anything quantitative from §4 applies to the binary VAE | **not claimable** | §4.4 |

---

## Appendix A — the per-direction algebra behind Prop. 4

For a single direction with data variance $\nu$, latent posterior variance
$\lambda$, and observation noise $\sigma^2$, the standard linear-Gaussian ELBO
decomposition (Lucas et al. 2019, eq. 3–4, with their $\sigma^2$ our $\sigma^2$ and
their $\beta$ our $\beta$) gives, up to an additive constant independent of
$\lambda$:

$$
\mathcal{L}(\lambda)=-\tfrac12\log\!\Big(\frac{\nu}{\lambda+\sigma^{2}}\Big)
-\frac{\lambda}{2(\lambda+\sigma^{2})}
+\frac{\beta}{2}\Big(\frac{\lambda}{\sigma^{2}}-\log\frac{\lambda}{\sigma^{2}}-1\Big).
$$

Differentiating:
$$
\frac{\partial\mathcal{L}}{\partial\lambda}
=\frac{1}{2(\lambda+\sigma^{2})}
+\frac{\sigma^{2}}{2(\lambda+\sigma^{2})^{2}}
+\frac{\beta}{2}\Big(\frac{1}{\sigma^{2}}-\frac{1}{\lambda}\Big).
$$
The first two terms combine to $\dfrac{1}{2}\cdot\dfrac{\lambda+2\sigma^{2}}{(\lambda+\sigma^{2})^{2}}$.
Setting the total to zero and clearing denominators yields
$$
\lambda\Big[(\lambda+2\sigma^{2})+\beta\Big(\frac{(\lambda+\sigma^{2})^{2}}{\sigma^{2}}-\frac{(\lambda+\sigma^{2})^{2}}{\lambda}\Big)\Big]=0,
$$
whose positive root, in the regime $\lambda\gg\sigma^{2}$, is
$\lambda=\nu-\sigma^{2}/(2\beta)$. The boundary case is handled by the KKT
condition $\lambda\ge0$: the optimum is $\lambda^{*}=\max\!\big(0,\ \nu-\sigma^{2}/(2\beta)\big)$,
so a direction is *exactly* switched off when $\nu\le\sigma^{2}/(2\beta)$. The
"$\lambda\gg\sigma^2$" step is the only approximation and it is why this is stated
as a $\beta$-scaling result rather than an exact threshold. `[derived, with the
approximation named]`
---

# Part II — Metric blindness to topological failure

This part supersedes nothing in Part I; it answers a different question. Part I asked
whether a latent geometry generator collapses. Part II asks whether **the standard
evaluation battery can see** the failure that the generators actually exhibit. The
answer is no, and it is provable rather than merely demonstrated.

---

## 7. Per-voxel accuracy is volume-weighted, so its sensitivity to any defect is $O(\text{defect volume})$

### 7.1 The derivation

> **Proposition 7.1 (accuracy is a volume-weighted $L^1$ statistic).** `[derived]`
> Let $x,\hat x\in\{0,1\}^{V}$ and let $\mathcal{D}=\{u: x_u\neq\hat x_u\}$ be the
> defective set. Then
> $$\mathrm{acc}(x,\hat x)=1-\frac{|\mathcal{D}|}{V},$$
> so accuracy is an affine function of the defect *cardinality*, and
> $\partial\,\mathrm{acc}/\partial|\mathcal{D}|=-1/V$.

*Proof.* $\frac1V\sum_u \mathbb{1}[x_u=\hat x_u]=\frac1V(V-|\mathcal{D}|)=1-|\mathcal{D}|/V$. $\square$

> **Corollary 7.1 (no topology term).** `[derived]` $\mathrm{acc}$ depends on
> $\mathcal{D}$ **only through its cardinality**. Any two corruptions with
> $|\mathcal{D}_1|=|\mathcal{D}_2|$ receive identical accuracy, regardless of
> whether one of them disconnects the object. In particular accuracy is invariant to
> the *arrangement* of the defect, and topology is a property of arrangement.

This is the whole blindness claim, and it is exact: not "accuracy is insensitive to
topology in practice" but "accuracy has no term in which topology could appear".

> **Proposition 7.2 (the sensitivity ratio, quantified).** `[derived, then measured]`
> Let a corruption disconnect the object by cutting a slab of thickness $w$
> perpendicular to a direction of cross-sectional area $A$ voxels. Then
> $|\mathcal{D}|\le wA$ and
> $$1-\mathrm{acc}\le\frac{wA}{V}.$$
> For the corpus at $32^3$, $V=32768$ and mean occupancy is $0.030$; a
> surface-crossing cut of $w=1$ through a typical airframe displaces on the order of
> $10$–$15$ voxels, so $1-\mathrm{acc}\approx3$–$5\times10^{-4}$.
> Meanwhile $\texttt{frac\_single}$ drops from $1$ to $0$: a **full** loss.

Measured (`blindness.json`, 96 held-out shapes, $(32)^3$): a 1-voxel slit gives
$\mathrm{acc}=0.99958$ and $\mathrm{IoU\ vs\ clean}=0.9869$ while
$\texttt{frac\_single}=0.000$. The observed accuracy cost is $4.2\times10^{-4}$,
consistent with the bound. The **sensitivity ratio** — topology loss to accuracy
loss — is $1.0/4.2\times10^{-4}\approx2.4\times10^{3}$.

> **Corollary 7.3 (why "accuracy 0.99" is not evidence of validity).** `[derived]`
> Reporting $\mathrm{acc}=0.99$ asserts $|\mathcal{D}|\le0.01V=328$ voxels. That is
> a statement about *how much volume is wrong*, which is compatible with the object
> being in $10^{2}$ pieces. The claim "the generator is 99% accurate therefore its
> output is 99% valid" requires a second premise — that topology error is bounded by
> volume error — which is false and is exactly what Prop. 7.1 denies.

### 7.2 The same argument for IoU, and where it differs

IoU against a reference is $\frac{|x\cap\hat x|}{|x\cup\hat x|}$, which is again a
function of cardinalities only, so the same argument applies. But IoU is **not**
purely volume-weighted in the same clean way, and the difference is worth stating:

- IoU moves faster than accuracy for *thin* structures, because both numerator and
  denominator are restricted to the occupied set rather than to all $V$ voxels. In
  the measured data IoU fell $1.31\%$ for the 1-voxel slit while accuracy fell
  $0.042\%$ — a factor of ~31.
- Both are still blind to arrangement at fixed cardinalities. A corruption that
  moves one voxel from one end of the object to the other leaves *both* accuracy and
  IoU unchanged and can change the component count arbitrarily.

So IoU is a *better* volume-weighted statistic than accuracy but is not a topology
statistic. Reporting both does not fix the blindness; it samples the same blind spot
twice.

### 7.3 Why the blindness is structural, not a matter of choosing a better threshold

The metric family is $\{\text{acc},\ \text{IoU},\ \text{Dice},\ \text{precision},\
\text{recall},\ \text{BCE}\}$ — every member is a function of the confusion-matrix
counts $(\mathrm{TP},\mathrm{FP},\mathrm{FN},\mathrm{TN})$ alone. All have the form
$f(\text{counts})$ and are therefore **invariant to the spatial arrangement** of the
errors. Topology is a function of arrangement. Hence:

> **Proposition 7.4 (no confusion-matrix metric can detect topology).** `[derived]`
> Let $\Phi$ be any metric that factors through $(\mathrm{TP},\mathrm{FP},\mathrm{FN},\mathrm{TN})$.
> Then for any two predictions $\hat x_1,\hat x_2$ with equal counts,
> $\Phi(\hat x_1)=\Phi(\hat x_2)$. Since there exist equal-count pairs differing in
> component count, $\Phi$ cannot separate them.

This is why the finding is not "the community used the wrong threshold" but "the
community used a family of functionals with no topological argument". `[derived]`

---

## 8. Matched-occupancy threshold selection is an estimator with a bias

### 8.1 Setup

For an arm $a$ with logit field $\ell$, threshold $t$ gives occupancy
$\mathrm{occ}_a(t)=\frac1V\sum_u\mathbb{1}[\ell_u>t]$. The matched-occupancy
estimator picks
$$\hat t_a=\arg\min_t\big|\mathrm{occ}_a(t)-\mathrm{occ}_{\text{corpus}}\big|,$$
then reports $\widehat{\mathrm{frac\_single}}_a=\mathrm{frac\_single}\big(\mathbb{1}[\ell> \hat t_a]\big)$.

### 8.2 The bias, stated

> **Proposition 8.1 (selection optimism).** `[derived]`
> $\hat t_a$ is a function of the *evaluation data*. Therefore
> $\mathbb{E}[\widehat{\mathrm{frac\_single}}_a]\neq
> \mathrm{frac\_single}(\mathbb{1}[\ell>t_a^{\star}])$ in general, where $t^\star$ is
> the population-optimal threshold; the selection chooses $t$ to make occupancy agree
> on *this* sample, and the resulting statistic is optimistically biased whenever the
> statistic is monotone in the threshold over the region the selector explores.

*Why the direction is optimism and not pessimism.* Occupancy increases as $t$
decreases. If the sample happens to be denser than the population at the same $t$,
the selector lowers $t$ relative to $t^\star$ to compensate; a lower threshold yields
more occupied voxels, which **connects** components. So the selected threshold is
biased toward *fewer* components, i.e. toward a more favourable
$\mathrm{frac\_single}$. The bias therefore inflates the arm's score, which is the
opposite of the direction a hostile reviewer would assume — it is a bias that *helps*
the generator, so the honest reporting move is to bound it downward, not to hide it.

### 8.3 What was actually computed, and what could not be

The pre-registered control was: select $t$ on half the samples, evaluate
$\mathrm{frac\_single}$ on the other half, and compare with the in-sample selection.
**This could not be run from the delivered artefact**, and the reason is precise:
`populations_s0.npz` stores binary volumes *already thresholded at logit $>0$*. The
threshold sweep is a sweep over logits, so held-out re-selection requires either the
logit volumes or a decoder re-run; neither is present. Reported as NOT POSSIBLE
rather than approximated silently.

What *was* computed is a lower bound: split-half reliability of
$\mathrm{frac\_single}$ itself. Resampling the 128 samples into halves and computing
the statistic on each gives the sampling instability at $n=64$; any threshold-selection
optimism is *additional*, because the threshold is in addition chosen to fit. So this
bounds optimism from below.

`[conjecture]` If the split-half spread is small compared with the oracle-vs-corpus
gap (0.464), the selection bias cannot account for the gap. Falsified if the
split-half 95th percentile of absolute deviation approaches the gap.

---

## 9. Largest-component projection: what it is, and what it is not

The operator is $\Pi(x)=\arg\max_{C\in\mathcal{C}(x)}|C|$ where $\mathcal{C}(x)$ is
the set of 26-connected components of $x$. This is called "repair" in the pipeline. It
has four properties that make that word do more work than it can bear.

### 9.1 It is not a projection in the metric sense

> **Proposition 9.1.** `[derived]` $\Pi$ is not a projection onto a closed set in any
> norm induced by voxel counts, because its image $\{x: \mathcal{C}(x)\ \text{is a
> singleton}\}$ is not convex: the midpoint of two single-component volumes can have
> two components.

*Proof.* Take $x$ a ring and $y$ the same ring with one voxel of the far side removed
plus that voxel re-attached on the near side, arranged so each is connected but their
average $\mathbb{1}[(x+y)/2>1/2]$ caps both gaps simultaneously. Concretely in 1D-embedded
form: $x=\{1,2,4,5\}$, $y=\{1,3,4,5\}$ — both connected as $2\times2$ blocks under
26-connectivity in 3D, their mean $\{1,2.5,4,5\}$ thins to $\{1,4,5\}$ which has two
components. $\square$

Non-convexity is not pedantry: it means $\Pi$ has no variational characterisation, so
there is no objective function it minimises, so "repair" cannot be described as
"moving toward the data manifold" without an extra argument that is not supplied.

### 9.2 It is not idempotent under composition with thresholding

> **Proposition 9.2.** `[derived]` $\Pi$ is idempotent on its own image
> ($\Pi(\Pi(x))=\Pi(x)$, since the image is single-component), but
> $\Pi\circ\mathbb{1}[\cdot>\tau]\circ\Pi$ is **not** idempotent: thresholding a
> projected volume can re-fragment it, and projecting and thresholding again gives a
> different result.

*Proof.* $\Pi$'s image is the set of single-component volumes, on which $\Pi$ is the
identity, giving the first claim. For the second, let $z=\Pi(x)$ and let $\tau$ be a
threshold that removes a saddle voxel of $z$; then $\mathbb{1}[z>\tau]$ has two
components, so $\Pi$ changes it. Iterating can oscillate. $\square$

This matters because the pipeline *does* threshold and re-project: the measured
"+2 iterations of morphological closing" arm (`Q3_closing`) drives volume ratio to
1.13 and 1.20 — i.e. the operator is inflating the object — and identity IoU falls to
0.872 and 0.835. So the composed operator is not only non-idempotent, it is
non-conservative.

### 9.3 It has no uniqueness guarantee under ties

When two components have equal size, $\arg\max$ is set-valued. In floating-point-free
integer code this is resolved by whichever label `ndimage.label` assigned first,
which depends on memory order, not on geometry. The consequence:

> **Corollary 9.3.** `[derived]` $\Pi$ is not a well-defined function without a
> tie-breaking rule, and any tie-breaking rule is arbitrary with respect to the
> design. Two runs on the same input can therefore disagree.

The measured data does not tell us how often this fires (the tie rate was not
recorded), and that is a gap: it should be logged. `[conjecture]` Ties are rare for
these populations because component sizes are far apart (`sizes=[323,39]`,
`sizes=[517,4,1,1,1]`), but "rare" is not "never" and the paper should say so.

### 9.4 What projection actually deletes (measured, non-circular)

Volume retention is the wrong statistic because it is, again, a cardinality. The
right question is whether the deleted component is a *part* or *debris*. Measured on
`populations_s0.npz` (12 arms, `topo_stats.json → projection_deletion`):

| quantity | value |
|---|---|
| mean deleted mass | 1.4%–12.1% of the object (k-dependent) |
| substantial component (≥2% of object) deleted | 3.4% (k=2, gauss) to 33.6% (k=16, white) of samples |
| deleted-component bbox fill, median | 0.615–1.000; ~0.68–0.71 typical |
| deleted-component roundness | 0.50–0.83 |

A rotor disc inscribed in its bounding box has bbox fill $\pi/4\approx0.785$. The
measured deleted components sit at 0.68, i.e. **compact and roughly disc-like**, not
the sparse one-voxel filaments that "debris" would suggest. So on this evidence
projection deletes real, compact, part-like mass from up to a third of samples.

`[conjecture]` Those deleted masses are detached rotors. *Falsified if:* a
component-level check against the corpus grammar (arm count implied by the hub's
angular profile vs the component's angular position) shows the deleted components sit
at angles not occupied by any arm of the retained hub.

### 9.5 The descriptor suite cannot answer the §9.4 question, and this is a fifth blindness

This is the sharpest result in Part II and it reverses a natural inference.

`gd/descriptors.py` lines 124–128 replace the volume by its largest 26-connected
component **before** computing `n_arms`, `rotor_r`, `hub_r`, `solidity`, `ring_fill`,
`sym_score`, `arm_width`, `hub_fill`. Therefore

> **Proposition 9.4.** `[derived, verified numerically]` For any fragmented volume $x$
> with $\Pi(x)\neq x$, and for every structural descriptor $d$,
> $d(x)=d(\Pi(x))$ **exactly**, whatever was deleted.

*Proof.* `describe()` applies $\Pi$ internally as its first step and then computes
$d$ on $\Pi(x)$; hence $d(x)=d_{\text{computed}}(\Pi(x))=d(\Pi(x))$. $\square$

Verified on the real populations: over every sample of all six white arms, the number
of structural descriptors differing between `describe(x)` and `describe(Π(x))` is
**zero** (`topo_stats.json → descriptor_invariance_audit.peek_before_measuring_verified = true`,
`qd_cell_collision_rate = 1.0`).

Three consequences, and they are the reason this belongs in the mathematics:

1. **A zero descriptor shift is not evidence of harmlessness.** It is evidence of
   blindness. Any argument of the form "the descriptors did not move, so projection
   preserved the design" is invalid — it assumes the instrument can see the change.
   This is the same error as §7.1 at one level up, and it was committed once in this
   programme before being caught. `[derived]`
2. **A QD archive indexed on these descriptors cannot separate clean from fragmented
   geometry.** The cell-collision rate is 1.0 by Prop. 9.4: a MAP-Elites-style
   archive would place a fragmented shape and its projection in the *same cell*, so
   the archive's diversity measure is blind to exactly the failure the paper is
   about. `[derived]`
3. **The instrument must be fixed before the claim can be strong.** Either the
   descriptors are computed on the *unprojected* volume (reporting both), or a
   topology-aware descriptor is added. Until then, descriptor-space conclusions about
   fragmentation are unfalsifiable.

> **Interpretation guard.** Prop. 9.4 does not say projection is harmful. It says the
> descriptor battery is silent. The harm question is settled by the voxel census of
> §9.4, and there the answer is "part-like mass is deleted in up to a third of
> samples" — a real effect, smaller than the naive reading and larger than the
> lead's corrected reading. Both of those readings were inferences from the
> descriptor table; neither was measured.

---

## 10. What would falsify Part II

Part I's §5 falsifiers concern the generative claim. These concern the *evaluation*
claim, which is what the paper now rests on.

> **F10 (the metric-blindness falsifier).** `[conjecture]` The claim is that standard
> metrics cannot see topological failure. It is refuted if a metric in the
> confusion-matrix family, evaluated at a *fixed, pre-registered* threshold, ranks
> the arms in the same order as `frac_single` across the $k$-sweep.
> **Test:** Spearman between each standard metric and `frac_single` across the 6
> $k$-levels, per arm. Falsified if any member achieves $|\rho_s|\ge0.8$ *and* the
> ordering agrees, since that would mean accuracy is a usable proxy after all.
> Prop. 7.4 says this cannot happen for a fixed reference; the test exists because
> Prop. 7.4 is about *arrangement-invariance* and this is about *empirical ranking*,
> which are not the same statement.

> **F11 (the artefact falsifier).** `[conjecture]` The blindness numbers come from an
> *idealised* slit placed at a heuristic waist. It is refuted as an artefact claim if
> the same topology collapse can be produced by corruptions that are *not* placed
> adversarially.
> **Test:** random-slab corruption at matched removed-volume, and comparison against
> the observed generator failure mode. Falsified if random placement needs an order of
> magnitude more removed volume to achieve the same `frac_single` drop — then the
> calibration measures the adversary, not the metric.
> *This is the single weakest point in Part II and is stated here rather than left for
> a reviewer.*

> **F12 (the repairability falsifier).** `[conjecture]` The paper's contribution
> shrinks if projection is cheap, harmless and lossless. Part II's §9.4 says it is
> cheap and *not* lossless (up to a third of samples lose part-like mass, and the
> closing variant inflates volume by 13–20%). It is refuted if a *conservative*
> repair exists — one that closes the gaps without deleting components or inflating
> volume — which would make the fragmentation a non-problem.
> **Test:** measure `Q3_closing`-style operators for volume conservation. Falsified if
> some operator achieves `frac_single` ≥ 0.95 at volume ratio in [0.98, 1.02] and
> identity IoU ≥ 0.98.

> **F13 (the oracle falsifier, strengthened).** `[conjecture]` THEORY.md's F7 said the
> Gaussian oracle bounds what prior modelling can achieve. For Part II the stronger
> form is: the oracle's own topological deficit bounds what *any* decoder of this
> family can achieve, since the oracle is the best possible latent prior.
> Measured: oracle `frac_single` is 0.477–0.594, i.e. a deficit of 0.464
> [0.430, 0.497] against the corpus's 1.000. **Falsified if** some prior or decoder
> in this family reaches ≥0.9 — which would show the oracle was not the bound.

> **F14 (the cluster-count falsifier).** `[conjecture]` The census as delivered has
> **seed 0 only**: 6 clusters, not 18. Every interval in Part II is a 6-cluster
> percentile bootstrap and inherits that coarseness. Falsified as a *generalisable*
> claim if the seed-1 and seed-2 arms differ by more than the reported interval
> width. Until they exist, every Part II interval is conditional on one seed and the
> paper must say so in the caption, not the appendix.

---

## 11. Summary of Part II claims and their status

| claim | status | may be written as |
|---|---|---|
| accuracy is a volume-weighted $L^1$ statistic | `[derived]` Prop. 7.1 | exact identity |
| no confusion-matrix metric can detect topology | `[derived]` Prop. 7.4 | a proved impossibility for that family |
| topology/accuracy sensitivity ratio ~$2.4\times10^3$ | `[derived]` bound + `[measured]` | a calibration on 96 held-out shapes at $32^3$ |
| matched-occupancy thresholding is optimistically biased | `[derived]` Prop. 8.1 | with the direction argued, not assumed |
| that bias has been *quantified* | **not claimable** | only a lower bound; held-out re-selection needs logit volumes that do not exist |
| $\Pi$ is not a metric projection | `[derived]` Prop. 9.1 | with the non-convexity witness |
| $\Pi$ is not idempotent under thresholding | `[derived]` Prop. 9.2 | with the oscillation argument |
| $\Pi$ has no tie-uniqueness | `[derived]` Cor. 9.3 | tie rate not measured — say so |
| projection deletes part-like mass in up to a third of samples | `[measured]` | voxel census, 12 arms, one seed |
| those deleted parts are rotors | `[conjecture]` | untested; F-test given in §9.4 |
| the descriptor suite is blind by construction | `[derived]` + `[measured]` | Prop. 9.4, collision rate 1.0 |
| QD archives inherit that blindness | `[derived]` | follows from Prop. 9.4 |
| the slit calibration is not adversarially cherry-picked | **not yet claimable** | F11 outstanding |

