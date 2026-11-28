# The Identifiability Gap: Why Engineering-Geometry Generators Reconstruct But Do Not Generate

**Working notes toward the primary contribution.** These are the mathematical
foundations the experiments must test; every claim here is tagged as
`[established]` (prior literature), `[derived]` (my derivation, checkable) or
`[conjecture]` (testable hypothesis, not yet evidence).

---

## 1. The observation to explain

Across the repository's history and independently in the literature, the same
pattern recurs: a latent generative model of 3D engineering geometry attains low
reconstruction error, yet its free-running samples collapse — near-constant
outputs, occupancy far from the data distribution, and near-duplicate populations
scoring high on validity heuristics.

This is not the standard posterior-collapse story. In posterior collapse the
decoder ignores $z$; then *reconstruction* is also bad. Here reconstruction is
good. So the encoder-decoder pair does transfer information. The failure is
specifically that the **generative prior** over $z$ does not match the
**aggregate posterior** the decoder was trained against.

Notation. Design space $\mathcal{X} \subset \{0,1\}^{N}$ ($N=96^3$), encoder
$E_\phi$, decoder $D_\theta$, latent prior $p(z)$ used at sampling time,
aggregate posterior $q_\phi(z) = \mathbb{E}_{x\sim p_{\text{data}}}[q_\phi(z\mid x)]$.

Reconstruction succeeds $\iff$ $D_\theta$ is accurate on $\mathrm{supp}(q_\phi)$.
Generation succeeds $\iff$ $D_\theta$ is accurate on $\mathrm{supp}(p)$ **and**
$p$ is a good model of $q_\phi$. These are different requirements. Nothing in the
training objective forces the second. `[derived]`

## 2. A lower bound that locates the failure

Let $\mathcal{M} = \mathrm{supp}(p_{\text{data}})$ have intrinsic dimension $d$.
Let the latent be $\mathbb{R}^{k}$ and let the decoder be $L$-Lipschitz.

**Claim 1 (density deficit).** If $k < d$, then for any encoder the image
$E_\phi(\mathcal{M})$ is a $k$-dimensional set and cannot be locally injective on
$\mathcal{M}$; the decoder must therefore map distinct designs to the same latent.
The generative distribution then systematically *under*-covers $\mathcal{M}$: the
expected fraction of design space reachable by sampling $p$ is bounded away from 1
regardless of training length. `[derived; standard dimension argument]`

**Claim 2 (the gap is measurable, not rhetorical).** Define the identifiability
gap
$$\Gamma \;=\; \frac{\widehat{d}_{\mathcal{M}}}{\widehat{d}_{\text{eff}}(q_\phi)}$$
where $\widehat{d}_{\text{eff}}$ is the participation ratio of the aggregate
posterior covariance. $\Gamma>1$ means the latent is asked to represent more
manifold than it has dimensions for. This is computable from a trained model and
a corpus, with no sampling. `[derived]`

**Claim 3 (predictive content).** $\Gamma$ predicts free-running collapse
severity, and does so better than reconstruction error does, because
reconstruction error is evaluated only on $\mathrm{supp}(q_\phi)$ while collapse
is a property of the mismatch between $p$ and $q_\phi$. `[conjecture — the
central experiment]`

Claim 3 is the paper's spine. It is falsifiable in the strongest sense: if
reconstruction error predicts collapse as well as $\Gamma$ does, the thesis is
wrong and must be reported as such.

## 3. Why the usual fixes do not close the gap

- **Whitening / standardising latents.** Rescales $q_\phi$ to unit covariance.
  Changes $\widehat{d}_{\text{eff}}$ not at all (participation ratio is
  scale-invariant up to the whitening map). If $\Gamma$ is the binding
  constraint, whitening cannot help; it only fixes *conditioning* of the
  diffusion process. This predicts the historical pattern: normalisation fixes
  changed sample *sharpness* without fixing collapse. `[conjecture, testable]`
- **Bigger decoder / longer training.** Improves $D_\theta$ on
  $\mathrm{supp}(q_\phi)$ — i.e. reconstruction — while leaving $\Gamma$
  unchanged. Predicts: reconstruction improves, generation does not. `[conjecture]`
- **Classifier-free guidance.** Sharpens samples toward high-density regions of
  $p$. Cannot create mass where $p$ has none. Predicts: guidance makes collapse
  *worse* in diversity while improving per-sample plausibility — the classic
  guidance/diversity trade-off, here operating on a prior that is already too
  narrow. `[conjecture]`
- **Occupancy matching / loss reweighting.** Corrects the marginal occupancy
  statistic ($\approx$1.3% of voxels). Changes the *scale* of the output, not its
  *variety*. Predicts: fixes the "too empty / too full" failure, leaves
  duplicate-rate failure untouched. `[conjecture]`

Each of these predictions is a separating experiment: they distinguish "the
latent is too small" from "the optimiser is bad" from "the loss is mis-weighted".

## 4. The alternative that does not have the gap

If the failure is representational, the cure is a representation whose dimension
is *matched to the design family by construction* rather than learned under
compression pressure.

For this corpus — multirotor UAVs, verified by inspection to be hubs with $k$
radial arms and rotor discs — the natural parameterisation is a **grammar**:
$$\text{design} \;=\; \mathcal{G}\big(k,\; \ell,\; r_{\text{hub}},\; r_{\text{rotor}},\; w,\; h,\; \{\theta_i\},\; \{\Delta z_i\}\big)$$
i.e. arm count, arm length, hub radius, rotor radius, arm width, body height,
arm angular offsets, rotor vertical offsets. Dimension $\approx 7 + 2k$.

This is **feasible by construction**: every sample in the parameter box
rasterises to a connected, symmetric, physically interpretable multirotor. There
is no decoder to be inaccurate off-support, hence no off-support failure mode.

The scientific question is then not "is grammar better than diffusion" (a
category error) but: **at matched parameter count, matched training data and
matched sampling budget, does a generative model with $\Gamma\le 1$ beat one with
$\Gamma>1$ on the joint criterion of validity, diversity, novelty and
condition-responsiveness?** If yes, the identifiability gap is causal, not
correlational. If no, the gap is a red herring and the paper must say so.
`[central experiment]`

## 5. What would make this wrong

I commit in advance to these falsifiers:

- **F1.** $\Gamma$ does not correlate with collapse severity across seeds and
  configurations (|Spearman| < 0.3).
- **F2.** Reconstruction error predicts collapse at least as well as $\Gamma$.
- **F3.** A latent model with $k > d$ (no dimension deficit) still collapses —
  meaning the cause is optimisation, not representation.
- **F4.** The grammar model, though feasible by construction, produces a design
  population no more diverse or novel than a latent model — meaning the "gap" was
  never the binding constraint.

Any of these, if observed, is reported as a negative finding and the thesis is
revised. F3 and F4 are the ones I expect to be most informative.

## 6. Honest scope limits, stated up front

- The corpus is 2,000 multirotor UAVs, not fixed-wing aircraft. Aerodynamic
  claims are therefore limited to what a low-Mach solver can say about
  rotorcraft-fuselage-scale bodies, and the paper will not claim wing design.
- One 8 GB GPU. No claim of state-of-the-art generative quality at scale.
- The "physics" layer is a reduced-order proxy plus an internal LBM cross-check,
  not converged CFD. Any aerodynamic statement is labelled by fidelity level.