# Pre-Registered Statistical Analysis Plan — Stage A (latent-width sweep)

**Status: SIGNED BEFORE RESULTS EXIST.** At the moment of writing,
`research_programme/data/stage_a.jsonl` does **not** exist. No collapse metric,
no spectrum, and no reconstruction number from this experiment has been
inspected by the author of this plan. The only quantitative inputs available at
signing time are the *prior* artefacts listed in §0.1, which were produced for
different purposes.

Author: theory-stats (statistics division). Date: 2026-11-28 (Asia/Calcutta).
Change control: this plan is append-only. Any deviation is recorded in §12 with
its date and reason, and the deviation is reported in the paper. Thresholds in
§5–§6 are not to be edited after the first look at the data.

---

## 0. What is being tested, and what was already known at signing

### 0.1 Prior artefacts (not results of this experiment)

| artefact | content | use here |
|---|---|---|
| `THEORY.md` | identifiability-gap thesis; falsifiers F1–F4 | hypothesis source |
| `data/manifold.json` | corpus intrinsic-dimension estimates on 3 representations | fixed constant $d_{\mathcal M}$ (§3.4) |
| `data/id_calibration.json` | ID-estimator calibration on known manifolds incl. binary | bias correction argument (§3.5) |
| `gd/stage_a.py` | the harness; defines every column | interface (§11) |

### 0.2 The hypotheses, stated as estimands

Let $k\in\{2,4,8,16,32,64\}$, $s\in\{0,1,2\}$ (seed), and let
$m\in\{\texttt{mean},\texttt{gauss},\texttt{raw},\texttt{white}\}$ index the
sampler. Write $C(k,s,m)\in[0,1]$ for collapse severity (§2) and
$X(k,s)$ for a predictor computed from the trained VAE alone (§3).

- **H1 (primary).** $X_{\text{RIG}}$ is negatively associated with
  $C(\cdot,\cdot,\texttt{white})$ across the 18 $(k,s)$ clusters.
- **H2 (horse race, the paper's spine).** $X_{\text{RIG}}$ predicts $C$ better
  than reconstruction error does, out of sample across the $k$-sweep.
- **H3 (ordering).** For a fixed $k$, the samplers order as
  $C(\texttt{mean}) \ge C(\texttt{raw}) \ge C(\texttt{white}) \ge C(\texttt{gauss})$.

H1/H2 are directional and are the confirmatory tests. H3 is descriptive and is
*not* multiplicity-corrected; it is reported with CIs and no verdict.

---

## 1. Unit of analysis and dependence structure

Observations are the $6\times3\times4 = 72$ sampler populations. They are **not**
independent: the four samplers at a given $(k,s)$ share one VAE, one spectrum and
one decoder. Independence must be granted at the level of the trained model.

- **Independent unit: the $(k,s)$ configuration. $n=18$.**
- Within a configuration, the four sampler populations are *repeated measures*
  under a controlled manipulation (the prior). They are analysed as such:
  contrasts between samplers are **paired** within cluster.
- Predictors $X(k,s)$ are cluster-level constants: they have **zero within-cluster
  variance by construction**. Consequence, fixed now: *no model may regress an
  observation-level outcome on a cluster-level predictor with cluster fixed
  effects* — the design matrix would be singular. Cluster-level prediction is
  therefore tested at cluster level (§5), with the outcome for a **pre-specified
  sampler** or a pre-specified within-cluster aggregate.
- Seeds are exchangeable replicates of the training stochasticity. $k$ is a
  designed factor, not a sample from a population; generalisation to unseen $k$
  is assessed by leave-one-$k$-out, not by treating $k$ as random.

---

## 2. Outcomes

### 2.1 Primary outcome: `collapse_severity` $C$

$$
C \;=\; \tfrac12\,\texttt{static\_frac} \;+\; \tfrac12\,\texttt{frac\_pairs\_iou\_gt\_098}
\;\in\; [0,1].
$$

**Justification for this scalar.** Collapse in this programme has one operational
meaning: *the population contains few distinguishable designs*. Two fractions
measure that at two different scales, and both are already pre-registered
thresholds inside `stage_a.population_metrics` (written before this plan):

1. `static_frac` $=\;\Pr[\max_{j\ne i}\mathrm{IoU}(x_i,x_j) > 0.999]$ — the
   sample-level probability that a sample has a near-twin among the others.
   Scale: *is this sample redundant?*
2. `frac_pairs_iou_gt_098` — the pair-level probability that two samples are
   >0.98 similar. Scale: *is the population low-variety even without exact twins?*

Why not the alternatives: `distinct_frac` ($1-$exact-duplicate rate) is a hard
threshold on the full 32768-bit array, so a single-voxel difference makes two
collapsed samples "distinct" — it systematically under-reports collapse and is
the least robust column in the harness. `mean_pair_iou` is continuous but has no
natural scale (its null value depends on occupancy), so it cannot be averaged with
anything; it is used as a **co-secondary** (§2.2). `arms_entropy` is defined only
on a descriptor that is itself estimated, and is quantised at small populations.

Equal weights are chosen because there is **no data-dependent weight**: any
weighting fitted to these outcomes would make the horse race circular. A single
scalar is admittedly lossy — it cannot distinguish "all samples identical" from
"two clusters of near-duplicates" — hence §2.2.

### 2.2 Named secondary outcomes (pre-registered, reported in the paper)

| name | definition | what it adds | direction of failure |
|---|---|---|---|
| `S_dup` | $1-\texttt{distinct\_frac}$ | exact-duplicate rate | ↑ worse |
| `S_iou` | `mean_pair_iou` | scale-free population concentration, no threshold saturation | ↑ worse |
| `S_stat` | `static_frac` | component of $C$ alone | ↑ worse |
| `S_pair` | `frac_pairs_iou_gt_098` | component of $C$ alone | ↑ worse |
| `S_mode` | $1-\texttt{arms\_entropy}/\log(\#\text{observed arm classes})$ | loss of discrete structural variety | ↑ worse |
| `S_occ` | $|\log(\texttt{occ\_cv}/\texttt{occ\_cv}^{\text{corpus}})|$ — **requires the corpus constant; if absent, reported as NOT COMPUTED, never substituted** | does the population also lose occupancy spread | ↑ worse |
| `S_mem` | `memorised_frac` | the *other* failure mode: exact training-set copying (must not be confused with collapse) | ↑ different failure |

`S_mem` is pre-registered **specifically so that a high `distinct_frac` caused by
memorisation cannot be mistaken for healthy diversity.** Any claim of "diversity"
in the paper must be accompanied by `S_mem`.

### 2.3 Which sampler supplies the primary outcome

Primary analysis uses **`white`**: diffusion with an $N(0,I)$ prior in whitened
space. It is the only sampler whose prior is simultaneously (a) a legitimate
generative prior, not an oracle, and (b) matched in scale to the aggregate
posterior. Using it means a failure cannot be blamed on the prior's shape or
scale, which is precisely the configuration in which the *spectrum/decoder*
diagnostic should be predictive.

`raw` is the pre-registered replication sampler (historical configuration), and
`gauss` is the **oracle control** used in H3 only: `gauss` bounds what any prior
modelling could achieve. `mean` is the degenerate floor and is used only as a
sanity floor ($C(\texttt{mean})$ should be $\approx 1$; if it is not, the metric
is broken and the analysis stops — see §10).

---

## 3. Predictors

All predictors are computed from `latent_spectrum`, i.e. from the trained VAE and
the aggregate posterior alone. None of them uses a generated sample. This is the
point of the thesis: the diagnostic must be computable *without* running the
sampler.

Setup. Let $C_z = \frac{1}{n-1}\sum_i (z_i-\bar z)(z_i-\bar z)^\top$, with
eigen-decomposition $C_z = \sum_i \lambda_i v_i v_i^\top$, $\lambda_1\ge\dots\ge\lambda_k$,
$\sigma_i=\sqrt{\lambda_i}$. Let $J(x)=\partial D_\theta/\partial z$ at the decoded
point. Define the **per-direction decoded gain**

$$
g_i \;=\; \sigma_i\,\|J v_i\|_{\mathrm{RMS}},
\qquad \|Jv\|_{\mathrm{RMS}}^2=\frac{1}{|V|}\sum_{u\in V}\big(Jv\big)_u^2 ,
$$

recorded as `gain[i]`. $g_i$ is the RMS displacement of the decoder's **logit**
field caused by a one-standard-deviation move along eigendirection $i$.

> **Invariance (used repeatedly below).** Under whitening
> $z' = \mathrm{diag}(\sigma)^{-1}U^\top(z-\bar z)$, a unit step along $e_i$ in
> whitened coordinates corresponds to $\Delta z=\sigma_i v_i$ in raw coordinates,
> whose decoded response is exactly $g_i$. Hence **$g_i$ — and every functional of
> the $g_i$ alone — is invariant to whitening.** The same holds for the latent
> variance shares $\lambda_i/\sum\lambda$. This is why the plan expects the
> `raw`→`white` manipulation to change the *dynamics* of diffusion but not the
> diagnostic.

### 3.1 Primary predictor: `RIG` (Resolution-Inconsistent Gain share)

$$
\boxed{\;\mathrm{RIG} \;=\; \frac{\sum_{i:\,g_i < g_{\min}} \lambda_i}{\sum_{i=1}^{k}\lambda_i}\;\in\;[0,1]\;}
$$

with **$g_{\min}=1.0$ logit unit**, pre-registered. The name is a label for the
quantity defined by the formula; it is not a claim about a gap.

**Why $g_{\min}=1$.** The decoder's observable is $\mathrm{sign}(\text{logit})$.
A one-$\sigma$ move along direction $i$ perturbs the logit field by RMS magnitude
$g_i$. A voxel whose logit margin $|\ell_u|$ exceeds $g_i$ cannot be flipped by
that move in the worst case, and on average a fraction of order
$\Phi(-|\ell_u|/g_i)$ flips. Setting $g_{\min}=1$ asserts: *a direction whose
one-$\sigma$ effect is smaller than one logit unit cannot systematically change
any voxel.* This is a fixed, dimensionless, configuration-independent constant,
chosen a priori from the structure of the observable (sign of a logit), **not**
from any observed gain distribution. Sensitivity to $g_{\min}\in\{0.25,0.5,1,2,4\}$
is pre-registered in §9.

**Why this and not $\Gamma$ — the decisive argument.** Under the locally linear
decoder model, the decoded error contributed by sampling noise in direction $i$
is exactly $g_i$ in logit units, while the *variance* committed to that direction
is $\lambda_i$. Therefore $\mathrm{RIG}$ is exactly the fraction of sampling
variance that the decoder provably cannot resolve — it is the direct empirical
counterpart of the truncation criterion, and it is the only candidate that
contains a decoder term. $\Gamma = d_{\mathcal M}/\widehat d_{\mathrm{eff}}$
contains **no decoder term at all**: two latents with identical spectra but
different decoders receive the same $\Gamma$. Given that the entire gauss-vs-white
contrast is a decoder-and-prior matter, a decoder-blind diagnostic is a priori
the weaker instrument. This is a pre-registered *prediction*, and if it is wrong
it is reported as wrong.

**Second, independent reason (analytical, stated before data).** $\Gamma$ is
monotone **decreasing** in $k$ whenever $\widehat d_{\mathrm{eff}}$ grows with the
latent width (it must, being a participation ratio of a $k$-dimensional
covariance), while $\mathrm{RIG}$ is generically monotone **increasing** in $k$
(more directions, more of them sub-resolution). The two predictors therefore make
*opposite* predictions along the sweep. They are not monotone transforms of one
another, so the horse race between them is informative rather than a relabelling.

### 3.2 Competing predictor: reconstruction error

Two operationalisations, both pre-registered, both reported:

- `rec_err_iou` $= 1-\texttt{recon\_iou\_mean}$ (primary competitor)
- `rec_err_acc` $= 1-\texttt{recon\_acc\_mean}$ (replication)

`recon_iou_p05` is carried as a robustness variant. `recon_occ_mean` is **not** a
competitor; it is a calibration column (see §9.3).

### 3.3 Sensitivity predictors (same table, never the headline)

| name | definition | why kept |
|---|---|---|
| `Gamma` | $d_{\mathcal M}/\widehat d_{\mathrm{eff}}$, $\widehat d_{\mathrm{eff}}=\texttt{participation\_ratio}$ | the thesis's original statistic (THEORY.md Claim 2); must be adjudicated for F1 as literally written |
| `NSR_prefix` | $\sum_{i>r^\*}\lambda_i/\sum_i\lambda_i$ with $r^\*=\max\{r:\min_{i\le r}g_i\ge g_{\min}\}$ | the brief's variant (b); equals `RIG` only if the $g_i$ are monotone non-increasing, which they are **not** in general — the difference between the two is itself reported |
| `top1_share` | $\lambda_1/\sum_i\lambda_i$ | crude concentration; the planted signal in the selftest's null control |
| `n90` | `n_for_90pct`/$k$ | "how much of the latent is actually used" |
| `PR_frac` | `participation_ratio`/$k$ | idem, continuous |

### 3.4 The constant $d_{\mathcal M}$

Pre-registered as a **fixed triple**, not a fitted value:
$d_{\mathcal M}\in\{3.14,\;5.93,\;19\}$ = (descriptor MLE $k{=}10$, descriptor
participation ratio, descriptor PCA-99 dimension) from `data/manifold.json`.
$\Gamma$ is computed with the **central** value $3.14$ and the triple is reported
as a band. Rationale for not using the voxel-space estimates (1.10 / 12.76): the
binary-manifold calibration in `id_calibration.json` shows the voxel-space
estimators are badly biased in the discrete regime
(`binary_thresh_d8`: true 8, `mle_k10` 12.98, `pr` 17.11 — 1.6×/2.1× high), and
the corpus grids are exactly that regime. The descriptor-space estimate is used
because the descriptors are continuous and their calibration bias at $d\approx3$
is small (`uniform_ball_d3`: true 3, `mle_k10` 2.88). This choice is a
**vulnerability**, disclosed: if $d_{\mathcal M}$ is really $\approx 1$ (the
voxel-space MLE) then *every* $k\ge2$ has no dimension deficit and F3 is
triggered by construction. §6.3 handles this explicitly rather than hiding it.

### 3.5 A correction the plan refuses to make silently

The calibration table shows $\widehat d_{\mathrm{eff}}$ (participation ratio) is
biased by a factor that depends on the manifold. No bias correction is applied to
`Gamma`, because the correction factor for a *learned 64-dimensional latent of
binary voxel grids* is unknown and would be a fitted constant. Instead `Gamma` is
used **rank-only** (Spearman, CV-$R^2$), never as a calibrated magnitude, and the
paper must not quote "$\Gamma = 1.4$" as if 1 were a threshold. Only the sign of
$\Gamma-1$ is treated as interpretable, and even that only under §3.4.

---

## 4. No mixing of predictors and outcomes across levels

Pre-registered prohibition: a predictor computed from `latent_spectrum` (train
aggregate posterior) may not be paired with an outcome from a population whose
sampler was fit to `latent_spectrum_val`. `stage_a.py` fits both diffusion models
on the **train** aggregate posterior, so the primary pairing (train spectrum ↔
sampler outcome) is the valid one. `latent_spectrum_val` is used only in the
overfitting check §9.4, and if that check fails the primary analysis is reported
with that caveat rather than re-run on val predictors.

---

## 5. The horse race: exact adjudication rule

Computed on the **cluster table** ($n=18$), outcome $C$ (or `S_iou`) for the
`white` sampler, predictors `RIG` and `rec_err_iou`.

1. **Rank-transform** each predictor across the 18 clusters (mid-ranks for ties).
   Ranks, not raw values: the predictors are on incommensurable scales and the
   relation is only assumed monotone.
2. **Out-of-sample $R^2$** by leave-one-$k$-out CV (6 folds; all seeds of a held-out
   $k$ are predicted from the other 5 $k$'s, which is the generalisation the paper
   claims — to a *new latent width*). Fit OLS of $C$ on the rank predictor in each
   training fold; predict the held-out fold.
   $$R^2_{\mathrm{cv}} = 1-\frac{\sum_{\text{held out}}(y-\hat y)^2}{\sum_{\text{held out}}(y-\bar y_{\text{train}})^2}.$$
3. **Effect size of the race:** $\Delta = R^2_{\mathrm{cv}}(\texttt{RIG}) - R^2_{\mathrm{cv}}(\texttt{rec\_err\_iou})$.
4. **ADJUDICATION RULE (fixed).** *The primary diagnostic wins iff*
   $$\Delta \ge 0.10 \quad\textbf{AND}\quad \Delta>0 \text{ in at least } 5 \text{ of } 6 \text{ leave-one-}k\text{-out folds}.$$
   Both conditions are required. $0.10$ is chosen as the smallest $R^2$ increment
   that would change a practitioner's choice of diagnostic; it is stated as a
   convention, not derived.
5. **F2 is triggered** (thesis falsified on its own terms) iff $\Delta < 0.05$,
   with the band $[0.05,0.10)$ pre-registered as **INCONCLUSIVE** and reported as
   such — no verdict, no spin.
6. Reported alongside, never used to overturn (4): Spearman $\rho$ with CI (§7),
   and the same race for `raw` and `gauss` (replication), and for `S_iou`.

Because (4) is a two-sided-ish rule applied to a one-sided hypothesis, a win is
reported with the fold-level tally so a reader can see how fragile it is.

---

## 6. Falsifier adjudication (numeric thresholds, fixed now)

Notation: $C_{k,s,m}$ is severity, $\bar C_{k,m}$ its mean over the 3 seeds.

### F1 — no correlation
> THEORY.md: "$|\text{Spearman}|<0.3$ between $\Gamma$ and collapse severity."

Adjudicated **twice**, and both must be reported:

- **F1($\Gamma$)**: $|\rho_s(\Gamma, C_{\cdot,\cdot,\texttt{white}})|$ over
  $n=18$ clusters. **Triggered** iff $|\rho_s|<0.30$ **or** the 95% CI (§7)
  contains 0.
- **F1(RIG)**: same with `RIG`. **Triggered** iff $|\rho_s|<0.30$ **or** the CI
  contains 0.

A trigger means: the diagnostic does not track collapse, so no claim of
predictive content survives for that statistic. Note the asymmetry in severity:
F1(RIG) failing is fatal to this plan's primary; F1($\Gamma$) failing is fatal
only to THEORY.md's *original* statistic and is reported as a **revision of the
thesis's instrument**, not of its mechanism.

### F2 — reconstruction error is at least as good
Rule in §5.4–§5.5. **Triggered** iff $\Delta<0.05$. Additionally **triggered** iff
$\rho_s(\texttt{rec\_err\_iou}, C) $ has the wrong sign (recon error *negatively*
associated with collapse) **and** $|\rho_s|\ge0.30$ — a "recon error is
anticorrelated with collapse" result is stronger evidence against the thesis than
mere parity, and must not be absorbed into a tie.

### F3 — a $k>d$ model still collapses
Pre-registered operationalisation: "no dimension deficit" holds for
$k\in\{32,64\}$, since both exceed every central estimate of $d_{\mathcal M}$
(3.14, 5.93) and $k=32$ exceeds even the descriptor PCA-99 dimension (19).

$$
R_{32/2}=\frac{\bar C_{32,\texttt{white}}}{\bar C_{2,\texttt{white}}},\qquad
R_{64/2}=\frac{\bar C_{64,\texttt{white}}}{\bar C_{2,\texttt{white}}}.
$$

**Triggered** iff $\max(R_{32/2},R_{64/2}) \ge 0.50$: i.e. a model with at least
$1.7\times$ (k=32 vs 19) and up to $20\times$ (k=64 vs 3.14) more latent
dimensions than the manifold still retains half or more of the collapse observed
at the smallest width. $0.50$ is pre-registered because it is the smallest ratio
that makes "the dimension deficit is the binding constraint" untenable — at
$<0.5$ the wide model is at least twice as healthy, which is what the mechanism
predicts.

Degenerate-data guards, also pre-registered: if $\bar C_{2,\texttt{white}}<0.10$
the floor is too low for the ratio to mean anything; the ratio is then reported as
**NOT INTERPRETABLE** and F3 is **NOT ADJUDICABLE** (not "not triggered").

### F4 — grammar no better than a latent model
**Cannot be adjudicated from `stage_a.jsonl`**: the grammar arm is a different
experiment (§4 of THEORY.md) and no record kind for it exists in this schema.
`analyze.py` **must** print F4 as `NOT ADJUDICABLE` with the reason, and must not
emit a verdict. If records do appear whose `sampler` or `tag` identifies a grammar
arm, the pre-registered rule is:

**Triggered** iff
$\max_m \texttt{distinct\_frac}(\text{grammar}) \le \max_m \texttt{distinct\_frac}(\text{latent})$
**and** $\texttt{frac\_nn\_val\_gt\_095}(\text{grammar}) \ge \min_m \texttt{frac\_nn\_val\_gt\_095}(\text{latent})$
— i.e. the feasible-by-construction population is no more diverse and at least as
derivative. This rule is written now so that it cannot be tuned when the data land.

### 6.5 Verdict vocabulary (to prevent prose drift)

Only five strings may appear as a verdict: `CONFIRMED`, `FALSIFIED`,
`INCONCLUSIVE`, `NOT ADJUDICABLE`, `NOT INTERPRETABLE`. Each printed verdict must
be accompanied by the numbers that produced it. `analyze.py` enforces this.

---

## 7. Dependence-respecting inference

### 7.1 Effect sizes
Primary effect size is $\rho_s$ (Spearman) at cluster level, reported **with the
sign of the mechanism's prediction** (negative: high RIG ⇒ low severity-deficit…
note $C$ is *severity*, so the thesis predicts negative $\rho$ for a *health*
predictor and **positive** for RIG; the direction is fixed here: **the thesis
predicts $\rho_s(\mathrm{RIG},C)>0$**). Secondary effect size is $\Delta R^2_{\mathrm{cv}}$
from §5. Standardised mean differences are not used: with $n=18$ they are unstable
and the ranks are more honest.

### 7.2 CIs: cluster bootstrap over seeds
Resample the **3 seeds with replacement** (clusters are seed-homogeneous blocks of
6 $k$-levels), $B=2000$, percentile CI at 95%. This captures training-seed
variability, which is the dominant nuisance. It does **not** capture
$k$-generalisation; that is what §5.2's leave-one-$k$-out is for, and the two are
reported separately rather than blended into one interval. A BCa correction is
not attempted: with 3 resampling units the acceleration estimate is meaningless,
and percentile is reported with that caveat.

### 7.3 Exact permutation test over $k$-levels
Because predictors are essentially $k$-level quantities, the honest null is
"label permutation across the 6 $k$-levels". All $6!=720$ permutations are
enumerated (exact, not sampled), giving an exact $p$ with resolution $1/720 =
0.00139$. Reported as $p_{\mathrm{perm}}$. This test is *more* conservative than
the naive $n=18$ Spearman because it respects that only 6 distinct predictor values
exist.

### 7.4 Paired within-cluster contrasts (H3)
Sampler contrasts are computed **within** each $(k,s)$ and averaged, so the VAE is
its own control: $D_{m,m'}(k,s)=C_{k,s,m}-C_{k,s,m'}$. CI by the same seed
bootstrap. No cross-cluster pooling of levels.

### 7.5 Multiplicity
Confirmatory family $=\{\rho_s(\mathrm{RIG},C),\ \Delta,\ R_{32/2}\ \text{or}\ R_{64/2}\}$
— **three tests**. Holm–Bonferroni at family-wise $\alpha=0.05$, applied in
ascending $p$. ($p$ for $\Delta$ from a paired seed bootstrap, §7.2; for the ratio
from the same bootstrap.) Sensitivity predictors ($\Gamma$, `NSR_prefix`,
`top1_share`, `n90`, `PR_frac`, `rec_err_acc`) are **exploratory**: reported with
raw $p$ and explicitly labelled "exploratory, not multiplicity-corrected".
F4's rule is a single test and needs no correction.

---

## 8. Power and sensitivity — what this design cannot do

Blunt, and this is the most important section of the plan.

1. **Effective sample size is 6, not 18.** Every predictor is nearly a function of
   $k$. Three seeds add precision *within* a $k$-level; they add almost no
   independent variation in the predictor. The exact permutation $p$ has floor
   $0.0014$ and, more importantly, **$|\rho_s|\gtrsim0.7$ is required for
   significance at the $k$-level**. We will not be able to distinguish
   $\rho=0.5$ from $\rho=0.7$, nor detect a genuine moderate effect.
2. **$k$ is a confounder for every cluster-level claim.** RIG, reconstruction
   error and collapse severity are all primarily functions of $k$. A high
   $\rho_s(\mathrm{RIG},C)$ therefore establishes *co-variation along the sweep*,
   **not** that RIG causes collapse, and not even that RIG is the better summary
   of $k$. The horse race in §5 is, strictly, "which function of $k$ tracks
   severity better". Any causal wording in the paper is a scope violation. The
   only quasi-causal handle available is the *within-$k$, across-seed* variation —
   and see (4).
3. **Non-linearity is undetectable.** With 6 $k$-levels, a monotone-but-concave
   relation and a linear one are indistinguishable. The rank transform (§5.1)
   assumes only monotonicity, which is the weakest defensible assumption, but no
   shape claim may be made.
4. **Within-$k$ seed variation may be below the noise floor.** Pre-registered
   diagnostic: compute $\mathrm{Var}_{\text{between-}k}(\mathrm{RIG})$ and
   $\mathrm{Var}_{\text{within-}k,\text{across-seed}}(\mathrm{RIG})$. If the
   within-share is $<10\%$, the fixed-effect-on-$k$ analysis is **declared
   underpowered and its null result is reported as "underpowered", never as
   "no relation"**. This pre-commitment exists because a spurious null from a
   saturated design is the most likely way this paper would mislead.
5. **The three samplers are not three independent replications.** They share the
   VAE. Treating them as replications would triple-count $n$; it is forbidden.
6. **`gauss` is an oracle.** It bounds what prior modelling can achieve, so
   "gauss also collapses" is a strong statement about the decoder, but "gauss is
   good" says nothing about achievable performance, because the oracle uses the
   test-time aggregate posterior.
7. **No power calculation is offered for the confirmatory tests**, because no
   defensible effect-size prior exists: the literature contains no measurement of
   RIG on any system. Offering a number here would be rhetoric. What is offered
   instead is the sensitivity statement (1)–(6) and a pre-registered commitment to
   report the design as underpowered for moderate effects regardless of outcome.

---

## 9. Robustness and sensitivity analyses (all pre-registered)

1. **$g_{\min}$ sensitivity.** Repeat the whole primary analysis for
   $g_{\min}\in\{0.25,0.5,1,2,4\}$; report $\rho_s$ and $\Delta$ as a curve. If the
   verdict flips across this grid, report **INCONCLUSIVE** — a diagnostic whose
   verdict depends on an arbitrary logit threshold is not a diagnostic.
2. **Weight sensitivity for $C$.** Recompute the race with $C$ replaced by
   $(1,0)$, $(0,1)$ and `S_iou`. Agreement across all three is required for a
   `CONFIRMED`; disagreement downgrades to `INCONCLUSIVE`.
3. **Calibration check (occupancy).** Correlation of `occ_mean` with
   `recon_occ_mean` per sampler. If a sampler's occupancy is far from the corpus
   value (`recon_occ_mean`), that sampler's severity is partly a "too empty/too
   full" artefact; the analysis is then repeated on the subsample of populations
   within $\pm50\%$ relative occupancy and both results reported.
4. **Train/val spectrum overfitting check.** Compare `latent_spectrum` with
   `latent_spectrum_val`: report the ratio of `participation_ratio` and of the
   `gain` vector ($L_2$ relative difference). If PR differs by $>30\%$, the
   aggregate-posterior estimate does not generalise and the diagnostic is reported
   as **sample-dependent**, which weakens §3's "computable without sampling" claim
   and must be said.
5. **Leave-one-seed-out** replication of the race (3 folds). Direction agreement
   is required; magnitude is not.
6. **Anomaly scan.** Any cluster where `mean` sampler has $C<0.9$ is flagged: the
   degenerate emitter must collapse almost completely, so this indicates a metric
   or harness fault, not a finding (§10).

---

## 10. Decision table and stopping rules

| observation | action |
|---|---|
| `stage_a.jsonl` missing or 0 sampler records | exit non-zero with a clear message; **no results file written** |
| a required key missing in any record | raise, naming the record, the key and the `tag`; never substitute a default |
| `C(mean) < 0.9` in $>1$ cluster | print a `HARNESS SUSPECT` banner; all verdicts downgraded to `INCONCLUSIVE` and the reason given |
| fewer than 4 distinct $k$ levels present | run, write partial results, and mark every verdict `NOT ADJUDICABLE (insufficient k-levels)` |
| $n<6$ clusters | correlations not computed; report means only |
| truncated sweep (some $k$,seed missing) | report exactly which $(k,s)$ are present and which are absent; never impute |

Partial-data behaviour is mandatory because the sweep may be interrupted; a
partial JSONL must produce a partial, honest report rather than a crash or a
fabricated full table.

---

## 11. Required interface (columns and JSON keys)

### 11.1 Input: `research_programme/data/stage_a.jsonl`

One JSON object per line. Three record kinds, discriminated by `kind`:

**(a) sampler record** — `kind` absent. Required keys:

```
tag, k, seed, sampler, n,
distinct_frac, static_frac, mean_pair_iou, frac_pairs_iou_gt_098,
occ_mean, occ_cv, arms_entropy, memorised_frac, nn_val_iou_mean,
frac_nn_val_gt_095
```
`sampler ∈ {mean, gauss, raw, white} ∪ {trunc4, trunc8, trunc16, trunc32}`.
Optional but used if present: `distinct_arrays`, `p95_pair_iou`, `occ_std`,
`ncomp_mean`, `frac_single_component`, `solidity_mean`, `flatness_mean`,
`nn_train_iou_mean`, `frac_nn_train_gt_095`, `arms_hist`.

**(b) `vae_summary`** — required keys:

```
kind="vae_summary", tag, k, seed, res, beta,
recon_iou_mean, recon_acc_mean,
latent_spectrum{ eigvals[], sigma[], gain[], j_rms[],
                 participation_ratio, n_for_90pct, top1_share }
```
Optional: `recon_iou_p05`, `recon_occ_mean`, `final_bce`, `final_kld`,
`train_sec`, `latent_spectrum_val` (same sub-schema).

**(c) `trunc_summary`** — `kind="trunc_summary"`, carries `trunc_r` plus the
`vae_summary` keys. Consumed only for the truncation ablation table.

Invariants asserted by `analyze.py` before any statistic:
`len(eigvals)==len(sigma)==len(gain)==len(j_rms)==k`; `gain[i]≈sigma[i]*j_rms[i]`
to $10^{-6}$ relative; `sigma[i]≈sqrt(eigvals[i])`; eigvals non-increasing;
every value finite. Violations raise with the offending `tag`.

### 11.2 Output: `research_programme/data/analysis_results.json`

Top-level keys (all mandatory):

```
meta        {plan_version, generated_utc, input_path, n_records,
             clusters_present[(k,seed)], clusters_missing, k_levels,
             seeds, samplers, gfloor, d_M_triple, warnings[]}
diagnostics {per-cluster: {(k,seed): {RIG, NSR_prefix, Gamma, top1_share, n90,
             PR_frac, rec_err_iou, rec_err_acc, gain_lt_1_count, k, seed}}}
outcomes    {per (k,seed,sampler): {C, S_dup, S_iou, S_stat, S_pair, S_mode, S_mem}}
coverage    {floor_C_mean_sampler, harness_suspect: bool}
primary     {sampler, rho, rho_ci, p_perm, delta_r2cv, r2cv{...}, fold_signs,
             verdict_H1, verdict_H2, gfloor_sensitivity{}, weight_sensitivity{}}
falsifiers  {F1_gamma{}, F1_rig{}, F2{}, F3{}, F4{}}
    each: {verdict, statistic, value, threshold, detail, numbers{}}
h3_ordering {contrasts per sampler pair: mean diff, ci, n_clusters}
sensitivity {nsr_prefix_vs_rig, train_val_pr_ratio, occ_calibration, loso}
tables      [relative paths of the .tex files written]
```

### 11.3 Output: `research_programme/data/analysis_tables/` LaTeX tables
`table_severity.tex`, `table_diagnostics.tex`,
`table_horserace.tex`, `table_falsifiers.tex`, `table_truncation.tex` — all
`booktabs`, no `\usepackage` lines (the paper supplies the preamble), numbers
formatted to 3 significant figures, `--` for not-computed.

---

## 12. Deviations log

| date | deviation | reason | effect on verdicts |
|---|---|---|---|
| 2026-11-28 | Added §10 gate `OUTCOME_MIN_SD`: if the spread of $C$ across analysable clusters has sd $<0.01$, correlations and $\Delta R^2$ are not computed. | $C$ is a proportion averaged over $n=128$ samples; its binomial SE near $p\approx0$ is $\sqrt{p(1-p)/128}\approx0.006$, so clusters closer than $\sim0.01$ are indistinguishable. Without this, a nearly-constant outcome yielded $\Delta R^2_{cv}=+9.57$ on 2 $k$-levels — a number with no meaning. | Prevents a spurious win; strict (refuses to report rather than reporting noise). |
| 2026-11-28 | Implemented plan §10's "fewer than 4 distinct $k$ levels ⇒ every verdict NOT ADJUDICABLE" as an explicit hard gate (`MIN_K_LEVELS`), including F1–F3. | It was stated in the plan but only partially enforced; with 2–3 $k$-levels the leave-one-$k$-out machine produced confident-looking output. | Refuses adjudication on a partial sweep, as the plan requires. |
| 2026-11-28 | Added a **validity panel** (occupancy, novelty, memorisation per sampler) to stdout, and an explicit `NO COLLAPSE OBSERVED` diagnosis distinct from `degenerate outcome`. | On the first 9 clusters (k=2,4,8) every legitimate sampler had $C\le0.016$ while the degenerate floor had $C=1.0$: the metric works, but **collapse is absent at narrow widths**. The observed failure is off-manifold mass (occupancy 0.033 vs corpus 0.013; `nn_val_iou`≈0.54), not duplicate mass. Lumping that under "degenerate outcome" would have hidden the actual scientific situation. | No verdict affected (all remain NOT ADJUDICABLE on a partial sweep); it changes what the paper can *say*, and is recorded here rather than discovered post hoc. |

### 12.1 Observation made before the full sweep (disclosed, not a verdict)

At $k\in\{2,4,8\}$, seeds 0–2, 9 clusters:

- `mean` (degenerate emitter): $C=1.000$ in all 9 — the metric's positive control passes.
- `gauss`, `raw`, `white`: $C\in[0.000,0.016]$, i.e. **no collapse**.
- But occupancy is $\approx2.5\times$ the corpus value for `raw`/`white`
  (0.033–0.035 vs 0.013) and `nn_val_iou`$\approx0.54$ — the populations are
  *diverse but off-manifold*, not collapsed.

This is disclosed now because it bears on the thesis: at these widths the failure
mode is not the one THEORY.md is about. Whether collapse appears at larger $k$ is
the open question the remaining sweep answers. No threshold was changed in
response to this observation.