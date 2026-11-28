# Decisions Log

Format: **Decision** / *Alternatives considered* / *Rationale* / *What would change my mind*.
Newest last. Entries marked `[pre-registered]` were written before the relevant
data existed and are not to be edited afterwards.

---

## D01 — Collapse severity is a fixed-weight two-threshold scalar `[pre-registered]`

**Decision.** Define collapse severity
$C=\tfrac12\,\texttt{static\_frac}+\tfrac12\,\texttt{frac\_pairs\_iou\_gt\_098}$,
with equal weights fixed in advance, and carry `S_dup`, `S_iou`, `S_stat`,
`S_pair`, `S_mode`, `S_mem` as named secondaries.

**Alternatives considered.**
1. `1 - distinct_frac` as the sole outcome — rejected: exact-array equality is a
   hard threshold on 32768 bits, so one voxel of difference reads as "distinct" and
   collapse is systematically under-reported. It is the brittle column that already
   produced the historical 378/576-distinct-but-91.5%-near-duplicate contradiction.
2. `mean_pair_iou` alone — rejected: it is the best continuous measure but has no
   natural scale (its null depends on occupancy), so it cannot be combined with
   anything or read against a fixed threshold. Kept as co-secondary.
3. A single composite obtained by PCA or by a fitted weighting — rejected outright:
   any weight fitted on these outcomes makes the horse race circular, because the
   outcome would be partly constructed from the thing being predicted.
4. A multivariate outcome (MANOVA-style) — rejected for power: the independent
   unit count is 18, and burning 6 degrees of freedom on a 6-variate outcome leaves
   nothing.

**Rationale.** Two membership questions about "few distinguishable designs" at two
scales (sample-level and pair-level), both already threshold-fixed inside
`stage_a.population_metrics` before this plan was written, both bounded in $[0,1]$,
both monotone in the same direction. Equal weights are chosen because they are the
only weights that are not data-dependent.

**What would change my mind.** If the two components empirically disagree in sign
across the sweep, the scalar is incoherent and must be replaced by the pair
reported separately (the plan's §9.2 weight sensitivity is designed to detect
exactly this, and a disagreement downgrades any `CONFIRMED` to `INCONCLUSIVE`).

---

## D02 — Primary diagnostic is RIG (resolution-inconsistent gain share), not $\Gamma$ `[pre-registered]`

**Decision.** Primary predictor
$\mathrm{RIG}=\sum_{i:g_i<g_{\min}}\lambda_i/\sum_i\lambda_i$ with
$g_{\min}=1$ logit unit and $g_i=\sigma_i\|Jv_i\|_{\mathrm{RMS}}$. THEORY.md's
$\Gamma=d_{\mathcal M}/\widehat d_{\mathrm{eff}}$ is demoted to a **sensitivity**
predictor and adjudicated separately as F1($\Gamma$), so the thesis's own statistic
is still tested literally.

**Alternatives considered.**
1. $\Gamma$ as primary (the thesis's original) — rejected on two grounds.
   *Mathematical*: $\Gamma$ contains no decoder term, so two latents with identical
   spectra but different decoders receive the same $\Gamma$; yet the entire
   `gauss`-vs-`white` contrast is a decoder-and-prior matter. A decoder-blind
   instrument is a priori the weaker one. *Structural*: $d_{\mathcal M}$ is not
   identifiable from this corpus — the three representations give 3.14, 5.93, 19
   (descriptors) and 1.10, 12.76 (voxels), and the discrete-regime calibration shows
   the voxel estimators are 1.6–2.1× biased. So $\Gamma$'s *numerator* is uncertain
   by more than a factor of 10.
2. The brief's variant (b), $\mathrm{NSR}=\sum_{i>r^*}\lambda_i/\sum_i\lambda_i$ —
   rejected as primary because it requires the gains to be monotone
   non-increasing, which they are not; the prefix rule then silently truncates at
   the first sub-resolution direction and ignores later large-gain ones. Kept as a
   sensitivity predictor, and the RIG-vs-NSR divergence is itself reported.
3. `top1_share` / `n_for_90pct` / `participation_ratio` — rejected as primary: all
   are decoder-free, so they cannot distinguish "the latent is concentrated" from
   "the decoder cannot resolve what the latent carries".

**Rationale.** RIG is the direct empirical counterpart of the truncation criterion:
under the locally linear decoder model, direction $i$ contributes decoded-logit
variance $g_i^2$ and latent variance $\lambda_i$; RIG is exactly the share of
sampling variance committed to directions the decoder provably cannot resolve. It is
invariant to whitening (which a unit step in whitened coordinates maps to
$\sigma_iv_i$), so it is a property of the model rather than of the sampler
parameterisation — which is what makes it usable as a *pre-sampling* diagnostic.
Second, independent reason: along a $k$-sweep $\Gamma$ is monotone *decreasing*
while RIG is generically *increasing*, so the two make opposite predictions and the
race between them is informative rather than a relabelling.

**What would change my mind.** (a) If $\log g_i$ and $\log\sigma_i$ correlate at
$\approx1$ within checkpoints, the Jacobian term adds nothing and RIG collapses to a
plain spectrum truncation — MATH_NOTES §5.3(e) makes this a required, reported
check, and if it holds the honest move is to report RIG as "spectrum truncation"
and drop the Jacobian language. (b) If the $g_{\min}$ grid flips the verdict, RIG is
an artefact of a convention and must be reported `INCONCLUSIVE`.

---

## D03 — `white` is the primary sampler; `raw` replicates; `gauss` is an oracle control `[pre-registered]`

**Decision.** Primary outcome uses the `white` sampler. `raw` is the replication.
`gauss` enters only H3 (ordering) and F7. `mean` is a metric-sanity floor.

**Alternatives considered.**
1. `raw` as primary because it is the historical configuration — rejected: `raw`
   confounds two failures (prior mismatch *and* scale mismatch), so a collapse there
   is unattributable.
2. `gauss` as primary because it is the best achievable — rejected: it is an oracle
   that consumes the test-time aggregate posterior, so it cannot fail for the reason
   of interest and would make the diagnostic look useless by construction.
3. Averaging over samplers — rejected: it mixes a degenerate floor, an oracle and
   two legitimate priors into one number with no interpretation.

**Rationale.** `white` is the only sampler that is simultaneously a legitimate
generative prior and scale-matched to $q_\phi$. In that configuration a failure
cannot be blamed on the prior's shape or scale, which is exactly when a
spectrum/decoder diagnostic should be predictive.

**What would change my mind.** If `raw` and `white` collapse equally at every $k$,
then the parameterisation does not matter and the choice of primary sampler is
immaterial — that itself is a finding (it would falsify the noise-anisotropy part of
the truncation story, MATH_NOTES §5.3(d)).

---

## D04 — Independent unit is the $(k,\text{seed})$ configuration; inference is at cluster level `[pre-registered]`

**Decision.** $n=18$ clusters. Predictors are cluster-level constants, so no
observation-level regression with cluster fixed effects is ever run. CIs by seed
cluster bootstrap ($B=2000$, percentile); $p$-values by **exact permutation across
the 6 $k$-levels** (all $6!=720$, resolution $0.0014$); sampler contrasts are paired
within cluster.

**Alternatives considered.**
1. Treat the 72 populations as independent — rejected as outright wrong: four
   samplers share one VAE, one spectrum and one decoder, so this triples the
   apparent $n$ and would produce confident nonsense.
2. Mixed-effects model with random intercept per $(k,\text{seed})$ — rejected
   because the predictors have **zero within-cluster variance**; the design matrix
   is singular. This is a mathematical impossibility, not a preference.
3. Permuting the 18 observations individually — rejected: only 6 distinct predictor
   values exist, so individual permutation assumes independence the design does not
   have. Level-permutation is the honest null.
4. BCa bootstrap — rejected: with 3 resampling units the acceleration constant is
   meaningless; percentile is reported with that caveat rather than dressed up.

**Rationale.** The dependence structure is a nested one (samples within population
within checkpoint), and the checkpoint is the only level at which the predictor
varies.

**What would change my mind.** Nothing about the *unit* — that is forced by the
design. But if the within-$k$ seed variance of the predictors turns out to be
non-trivial (the plan's F5 check, threshold 10% share), then a within-$k$
across-seed analysis becomes viable and should be added; conversely if it is
near-zero, all within-$k$ analysis must be declared underpowered rather than
reported as a null.

---

## D05 — Horse race adjudicated by leave-one-$k$-out $\Delta R^2_{\mathrm{cv}}$ with a fold-agreement condition `[pre-registered]`

**Decision.** Rank-transform both predictors, fit univariate OLS, predict held-out
$k$-levels, and require **both** $\Delta R^2_{\mathrm{cv}}\ge0.10$ **and** RIG better
in $\ge5/6$ folds for a "win"; $\Delta<0.05$ triggers F2; $[0.05,0.10)$ is
pre-registered `INCONCLUSIVE`.

**Alternatives considered.**
1. Partial correlation controlling for $k$ — rejected: with 6 $k$-levels, partialling
   $k$ out of both variables leaves almost nothing, and it answers a different
   question ("is there residual association?") than the one the paper needs ("which
   diagnostic should a practitioner use?").
2. AIC/BIC comparison of nested models — rejected: nested models here would be
   $C\sim\text{RIG}$ vs $C\sim\text{RIG}+\text{rec}$, which cannot express the
   *competing* rather than *complementary* nature of the two predictors.
3. In-sample $R^2$ — rejected: with 18 points and 2 predictors, in-sample $R^2$ is
   optimistic by construction and the whole claim is about generalisation to a new
   latent width.
4. Leave-one-seed-out instead of leave-one-$k$-out — kept as a *secondary* (§9.5),
   not primary: the paper's claim is about a new $k$, not a new seed.

**Rationale.** The claim being adjudicated is "RIG is the better instrument for
choosing a latent width". That is a claim about extrapolation across $k$, so the CV
must hold out $k$. The fold-agreement condition exists because $R^2_{\mathrm{cv}}$ at
$n=18$ is unstable — the selftest shows a *null* replicate can reach
$\Delta=+0.46$ while the fold condition still refuses the win (5% false-win rate
over 20 null replicates). The conjunction is doing real work.

**What would change my mind.** If the selftest's null false-win rate had exceeded
~15%, the fold condition would be insufficient and a stricter rule (e.g. requiring
the sign of the per-fold advantage to be consistent via a sign test) would be
needed. It did not (observed 5%).

---

## D06 — $\beta$ is held fixed at 0.01, and no claim about $\beta$ is made `[pre-registered]`

**Decision.** $\beta=0.01$ throughout. MATH_NOTES §4 derives what $\beta$ controls
in the linear-Gaussian case but the paper may **not** quote those thresholds for the
binary VAE.

**Alternatives considered.**
1. A $\beta$-sweep crossed with the $k$-sweep — rejected on identifiability, not
   cost: Prop. 4 shows the retained-direction count is monotone in $\beta$, so
   $\beta$ is a *second* knob on effective dimension, collinear with $k$. Varying
   both in one experiment would confound them and no analysis could separate them
   at this sample size.
2. Reporting $\Gamma$ or RIG as a $\beta$-independent quantity — rejected: they are
   $\beta$-conditional and must be labelled as such.

**Rationale.** One knob, cleanly identified, with the collinearity disclosed rather
than hidden.

**What would change my mind.** If reconstruction IoU is near-saturated at all $k$
(e.g. >0.95 everywhere), the fixed $\beta$ has made the sweep uninformative about
the reconstruction arm, and a $\beta$-sweep would become necessary rather than
optional. That is a real risk and should be checked on the first complete $k$
level.

---

## D07 — Defensive failure: reject the record, never substitute `[pre-registered]`

**Decision.** A missing required column, a non-finite value, or a spectrum
invariant violation (length $\ne k$, $\sigma\ne\sqrt{\lambda}$, $g_i\ne\sigma_ij_i$,
eigenvalues not non-increasing) causes the record to be **skipped and counted**,
with the tag and key named. It never causes a silent default. A malformed line does
not abort the run; a run with zero usable records exits 2 and writes nothing.

**Alternatives considered.**
1. Fail the whole run on one bad record — rejected: the sweep writes JSONL
   incrementally and may be interrupted mid-line, so a truncated final line is
   expected and must not destroy a partial analysis.
2. Impute or default the missing value — rejected on principle: the entire value of
   a pre-registered analysis is that it cannot absorb surprises. A default would let
   a harness bug masquerade as a result.
3. Best-effort with a warning — rejected for the same reason.

**Rationale.** The failure mode this guards against is the one already seen in this
programme's history: a metric that is structurally constant (`static_frac` was once
always 1.0 because the self-match sat on the IoU diagonal) silently producing a
confident, meaningless table.

**What would change my mind.** Nothing. But it is worth noting the cost: if a
producer change renames a column, the analysis will refuse rather than adapt, and
that will look like a bug. That is the intended behaviour.

---

## D08 — F4 is reported `NOT_ADJUDICABLE` rather than omitted

**Decision.** The grammar arm has no representation in the Stage A schema. F4 is
printed explicitly as `NOT_ADJUDICABLE` with the reason, and the falsifier table
carries the row.

**Alternatives considered.**
1. Silently omitting F4 — rejected: a missing falsifier reads as a passed one.
2. Adjudicating F4 from proxy columns — rejected: no column in the schema measures
   the grammar arm, and inventing a proxy would be fabrication.
3. Writing the F4 rule but not running it — this is what is done; the rule is
   pre-registered now (plan §6 F4) so that it cannot be tuned when data arrive.

**Rationale.** Report the absence loudly. The rule exists in advance; the data do
not.

**What would change my mind.** Grammar-arm records appearing in the JSONL with a
distinguishing `sampler`/`tag`. The pre-registered rule in plan §6 F4 then applies
without modification.

---

## D09 — Null-case selftest asserts *calibration over replicates*, not a single null draw

**Decision.** The `--selftest` null case runs 20 independent null replicates and
asserts (i) mean $\rho\approx0$, (ii) permutation FPR $\le0.20$ (observed 0.05),
(iii) the full H2 win rule fires in $\le15\%$ of nulls (observed 5%). It does **not**
assert that any single null draw produces $|\rho|<0.3$.

**Alternatives considered.**
1. A single null draw with a loose $|\rho|<0.5$ assertion — this was the first
   implementation, and it **failed** on a draw with $\rho=-0.63$. The tempting fix
   was to loosen the threshold until it passed. That would have been fitting the
   test to the noise — precisely what a selftest exists to prevent.
2. A single null draw with a wide CI-spanning-zero assertion — also unsound: with
   $n=18$ clusters and 3 bootstrap units, a CI can exclude zero on a null draw.
3. Testing the statistic rather than the procedure — rejected: the statistic's
   sampling distribution at this $n$ is the thing that is unknown, and asserting a
   property of one draw confuses the two.

**Rationale.** A selftest of an *inference procedure* must test the procedure's
operating characteristics — bias and false-positive rate — which are properties of
the sampling distribution, not of one realisation. Testing one draw tests the RNG.

**What would change my mind.** If the null replicates had shown bias (mean $\rho$
far from 0) or FPR well above nominal, the procedure would be broken and the plan's
inference section would have to be revised before any real data were analysed. They
did not.

---

## D10 — The gauss sampler is promoted from descriptive control to a falsifier (F7)

**Decision.** If $\bar C(\texttt{gauss})\ge0.5$ at any $k$, the paper must state that
prior-matching improvements are not expected to fix collapse at that $k$, and any
contradicting claim must be reconciled with the measurement.

**Alternatives considered.**
1. Reporting the oracle as a descriptive row only (what THEORY.md and the harness
   docstring imply) — rejected: a control that cannot constrain any claim is
   decoration.
2. Using the oracle as the primary outcome — rejected (see D03).

**Rationale.** The oracle is the *only* arm that separates "the decoder is bad
off-support" from "the prior is wrong". Making it a committed consequence converts a
descriptive contrast into a falsifiable prediction.

**What would change my mind.** If the oracle's occupancy is far from the corpus
value, its severity is partly a calibration artefact and the F7 consequence must be
suspended pending the plan's §9.3 occupancy check. That check is mandatory before F7
is reported.

---

## D11 — "No collapse observed" is a distinct outcome from "metric degenerate", and the analyzer must say which

**Decision.** The analysis distinguishes three situations that all yield a flat
outcome: (a) the metric is broken — caught by the `mean`-sampler floor check;
(b) the metric works but no population collapsed — reported as `NO COLLAPSE
OBSERVED` with the max severity over legitimate samplers; (c) the outcome varies but
too little to estimate an association — reported as `degenerate outcome` with the sd.
The gate threshold is sd $<0.01$, justified by the binomial SE of a proportion at
$n=128$ ($\approx0.006$).

**Alternatives considered.**
1. A plain variance floor ($\mathrm{Var}<10^{-10}$) — this was the first
   implementation. It let a near-constant outcome through and produced
   $\Delta R^2_{cv}=+9.57$ from 2 $k$-levels. Rejected as a real bug, not a
   threshold preference.
2. Treating flat severity as a *result* ("the thesis is falsified: no collapse") —
   rejected for now: it is a partial sweep with 3 of 6 $k$-levels, and the collapse
   hypothesis specifically concerns wide latents. Reporting falsification from the
   narrow end would be exactly the pre-registration violation the plan forbids.
3. Silencing the flat outcome and printing only the F-verdicts — rejected: the
   reader must be able to see that the outcome had no gradient, otherwise
   `NOT ADJUDICABLE` looks like a technicality rather than a substantive finding.

**Rationale.** Every one of these states looks identical in a summary table and
means something completely different. The distinction is what separates "we could
not test it" from "we tested it and the effect is absent" — and conflating those is
the single most common way an analysis like this misleads.

**What would change my mind.** If, once all 6 $k$-levels are in, the legitimate
samplers still show $C<0.10$ everywhere, then (b) is not a caveat but the paper's
headline negative result, and the framing must change from "collapse severity" to
"off-manifold validity", which is what the live data at $k\le8$ already suggests
(occupancy 2.5× corpus, `nn_val_iou`≈0.54, severity ≈0.002).

---

## D12 — Validity is reported alongside collapse, because they are different failures

**Decision.** Every analysis prints occupancy, `nn_val_iou_mean` and
`memorised_frac` per sampler beside the collapse severity, and any diversity claim
must carry a novelty number.

**Alternatives considered.**
1. Reporting collapse alone (what the plan originally specified as the primary) —
   rejected after observing the live $k\le8$ data, where severity is ≈0 while the
   populations are clearly wrong in occupancy and novelty. Collapse alone would have
   described these populations as "healthy".
2. Folding occupancy error into $C$ — rejected: that would make the primary outcome
   a compound of two failures with different mechanisms, uninterpretable when they
   disagree (which is exactly the observed case).

**Rationale.** The programme's own history has this failure twice: 378/576 distinct
while 91.5% of pairs had IoU ≤ 0.98. A diversity statistic without a novelty
statistic is not evidence of anything.

**What would change my mind.** Nothing — but note the cost: the primary outcome is
now explicitly narrower than "sample quality", so the paper cannot claim to have
measured generative quality overall, only collapse and (separately) validity.

---

## D13 — $g_{\min}$ stays at the pre-registered 1.0 even though it saturates; saturation is reported, not tuned away

**Decision.** $\mathrm{RIG}$ with $g_{\min}=1.0$ logit unit remains the primary
predictor as pre-registered. On the partial sweep it is saturated at 0 or 1 in 6 of
10 checkpoints. The analyzer therefore (a) reports saturation as an explicit gate,
(b) reports the full $g_{\min}$ curve, and (c) returns `NOT ADJUDICABLE` for the
primary rather than a number derived from a pinned predictor. $g_{\min}$ is **not**
moved to 0.5 even though that would give 9 distinct values.

**Alternatives considered.**
1. Move $g_{\min}$ to 0.5 because it is non-degenerate — rejected as post-hoc tuning.
   The whole value of pre-registration is that the threshold was chosen from the
   structure of the observable (sign of a logit), not from the spread of the data.
   Choosing 0.5 after seeing that 1.0 saturates would make the subsequent correlation
   unfalsifiable.
2. Switch the primary predictor to $\Gamma$ or `top1_share` — rejected for now: that
   is swapping the hypothesis after seeing data, and $\Gamma$'s numerator is itself
   uncertain by a factor of ~10 (D02).
3. Keep 1.0 and simply not report the saturation — rejected outright; that is the
   failure mode the whole plan exists to prevent.
4. Redefine RIG as a continuous function of the gains (e.g. $\sum_i\lambda_i
   \Phi(-g_{\min}/g_i)/\sum_i\lambda_i$) — genuinely better statistically (no
   saturation by construction), but it is a **new statistic** invented after seeing
   the data. It may be reported as an explicitly-labelled exploratory variant, never
   as the pre-registered primary, and if it is reported the paper must say it was
   conceived after observing the saturation.

**Rationale.** The measurement that the pre-registered threshold saturates is itself
a result: it says the decoder is low-gain almost everywhere (median $g_i=0.50$, 93%
of directions below 1 logit unit). That is a more interesting statement about the
identifiability gap than a correlation coefficient would have been, and it is only
credible if the threshold was not moved.

**What would change my mind.** If, across the full 6-level sweep, $g_{\min}=0.5$
also saturates or its verdict contradicts the $g_{\min}=1$ picture, then no
threshold in this family is usable and the gain-share construction must be abandoned
in favour of the continuous variant — reported as a failed instrument, with the
$g_{\min}$ curve as the evidence.

---

## D14 — F4 becomes adjudicable when `stage_b.jsonl` exists, but is refused when both sides sit on a metric bound

**Decision.** The analyzer merges `data/stage_b.jsonl` (Stage B grammar arm, schema
differing: `k` is the literal string `"grammar"` and metrics are nested under
`metrics`) when present, and adjudicates F4 by the plan's pre-registered conjunction.
If both comparisons are **ties at the metric bound**, the status is
`NOT_INTERPRETABLE`, not `FIRES`.

**Alternatives considered.**
1. Leaving F4 permanently `NOT_ADJUDICABLE` — rejected once grammar records
   appeared: the pre-registered rule exists precisely so it can be applied without
   tuning.
2. Taking the plan's conjunction literally and reporting `FIRES` — this is what the
   first implementation did, and it is wrong. The observed values were
   grammar `distinct_frac`=1.000 vs latent 1.000 and grammar
   `frac_nn_val_gt_095`=0.000 vs latent 0.000. Both comparisons are satisfied by
   equality, so "the grammar is no more diverse and at least as derivative" is true
   **vacuously**: the metrics are saturated for every arm and cannot separate them.
   Reporting that as a falsification of the grammar arm would be a fabricated
   negative result produced by a conjunction of two $\le$/$\ge$ tests at their
   bounds.
3. Adding a tolerance so ties count as non-firing — rejected: that swaps one
   arbitrary convention for another and makes the rule unfalsifiable in the other
   direction.

**Rationale.** A one-sided conjunction evaluated at the bound has no discriminating
power. `distinct_frac`=1.0 is the ceiling (no exact duplicates) and
`frac_nn_val_gt_095`=0.0 is the floor; when *every* arm is at both, the rule is not
measuring anything. The correct report is that these two columns cannot adjudicate
F4 at this sample size and that a discriminating statistic (e.g. `mean_pair_iou`,
which is continuous in $[0,1]$ and was 0.225 for the grammar versus 0.5–1.0 for the
latent arms) is needed.

**What would change my mind.** Nothing about the tie refusal. But note a substantive
observation that must be carried into the paper: the grammar arm's `mean_pair_iou`
is **0.225** versus 0.5–1.0 for the latent samplers, i.e. the grammar populations are
genuinely far more spread out — at the cost of an occupancy of **0.100** versus the
corpus 0.013 (7.7×). So the grammar achieves diversity by generating a *different,
much denser class of object*. Any F4 claim must be accompanied by that occupancy
number, and the code now emits `occupancy_warning` for exactly this reason.

---

## D15 — A concurrently-written input file must degrade, never crash and never silently pass

**Decision.** `stage_b.jsonl` is optional. If absent, empty, or unreadable, F4 is
`NOT_ADJUDICABLE` with the reason printed; the rest of the analysis proceeds. A
file that is present but truncated mid-line is handled by the same
skip-and-count path as the main JSONL.

**Alternatives considered.**
1. Requiring `stage_b.jsonl` and failing the run — rejected: the sweep and the
   grammar arm are written by different processes on different schedules, so
   coupling them makes the analysis unusable during the run.
2. Treating an empty file as "grammar arm evaluated and found absent" — rejected:
   an empty file is indistinguishable from *not yet written*, so it must map to
   `NOT_ADJUDICABLE`, never to a verdict.

**Rationale.** This is a live multi-writer directory. During this session
`stage_b.jsonl` went from 2,615 bytes (3 valid grammar records) to 0 bytes between
two consecutive calls, because a producer was rewriting it. An analysis that either
crashed or silently reported "no grammar arm present" as a finding would be
misleading in opposite directions.

**What would change my mind.** Nothing. The cost is that a reader cannot tell from
the stdout whether F4 is `NOT_ADJUDICABLE` because the grammar arm does not exist or
because the file was momentarily empty; the `detail` string therefore names the
path, and the run prints the record count it read.

---

## D16 - Topology statistics protocol `[pre-registered]`

Written after the Stage A closure and before the Part II numbers were treated as
results. Implements `gd/topo_stats.py`; thresholds below are transcribed from that
file and are not to be edited after the census is complete.

**Scope change.** Part I (identifiability gap) is closed as a genuine negative
result: F1-F4 all `NOT ADJUDICABLE` because the collapse metric saturated
(max legitimate-sampler severity 0.016 vs 1.00 for the degenerate floor) and RIG
saturated at its bound under the pre-registered `g_min = 1.0`. The primitive now
under test is **metric blindness to topological failure**: standard voxel metrics
cannot see connectivity loss, and that loss is what the generators produce.

**Independent unit.** The resampling unit is the **(k, seed) configuration**, never
the 128 samples per arm, which are dependent draws from one checkpoint.
`connectivity.json` as delivered carries **seed 0 only**: 6 clusters, not 18.
Consequences, fixed now:

- every interval is a 6-cluster percentile bootstrap (`B = 4000`);
- the bootstrap is *not* reported at all below `MIN_CLUSTERS_FOR_CI = 4`;
- with 6 clusters the interval is coarse and its nominal 95% coverage is
  approximate; the paper must state "6 clusters, one seed" in the table caption,
  not the appendix;
- no claim of seed-to-seed generality is made. If seeds 1 and 2 arrive and their
  values differ by more than the reported interval width, every Part II interval
  is superseded.

**Thirteen pre-registered decisions and their reasons.** Each names what would
overturn it, in the log-entry form used above.

### D16.1 Accuracy and IoU are declared volume-weighted, not merely noisy

*Alternatives considered:* treat the blindness as an empirical observation, report
it descriptively.
*Rationale:* Proposition 7.4 makes it structural - every metric that factors through
the confusion matrix is invariant to the spatial arrangement of errors, and topology
is a property of arrangement. An empirical observation invites "your metric was
poorly tuned"; a proved invariance does not.
*What would change my mind:* a confusion-matrix metric that empirically ranks the
arms the same way `frac_single` does (F10). If one exists, the invariance argument is
still true but operationally irrelevant, and the paper must say so.

### D16.2 Matched-occupancy bias is bounded below, not quantified

*Alternatives considered:* (a) run held-out threshold re-selection as the lead asked;
(b) approximate it; (c) omit it.
*Rationale:* (a) is **impossible from the delivered artefact**:
`populations_s0.npz` stores binary volumes already thresholded at logit > 0, while
the sweep is over logits. Held-out re-selection needs logit volumes or a decoder
re-run. (b) would be fabrication. (c) hides a real objection. Chosen instead: report
the split-half reliability of `frac_single` as a **lower bound** on selection
optimism, and state explicitly that it is a lower bound because the threshold is
additionally fitted.
*Measured:* max split-half sd 0.0455; max 95th-percentile absolute deviation 0.094.
The oracle-vs-corpus gap is 0.464 [0.430, 0.497]. So selection optimism bounded at
0.094 cannot account for a 0.464 gap - the control is adequate even though it is only
a bound.
*What would change my mind:* logit volumes appearing; then run the real thing.

### D16.3 The oracle deficit is the headline quantity

*Rationale:* the Gaussian oracle consumes the empirical aggregate posterior and has no
learned score model. Its deficit against the corpus (`frac_single` 0.536 vs 1.000,
deficit 0.464 [0.430, 0.497]) therefore bounds what *any* prior in this family can
achieve, and it localises the loss to the decoder plus off-support aggregate-posterior
behaviour rather than to diffusion training. This is the strongest single number the
paper has.
*What would change my mind:* F13 - any prior or decoder in this family reaching 0.9.

### D16.4 `n_comp3d` is excluded from every verdict as tautological

*Decision:* `TAUTOLOGICAL_DESCRIPTORS = ("n_comp3d", "n_comp_top", "min_feature")`.
Largest-component projection is *defined* to reduce the component count to 1, so a
verdict that fires on a `n_comp3d` shift is a tautology.
*Alternatives considered:* keep it, "because it is a real metric".
*Rationale:* it fires for every input by construction, so it has no discriminating
power. A v1 of this analysis returned `SUPPORTED` with `largest_shift_sd = 50.07`
that came entirely from `n_comp3d`. That verdict was wrong, is retained in the JSON
as `verdict_v1_circular` for audit, and is not used.
*What would change my mind:* nothing - but note the cost: the operator's own target
metric is now unavailable as evidence, which is why the verdict had to move to the
voxel census.

### D16.5 The descriptor battery is DECLARED BLIND, and this reverses a natural inference

*Decision:* report `descriptor_invariance_audit.instrument_verdict =
BLIND_BY_CONSTRUCTION` and `qd_cell_collision_rate = 1.0`.
*Rationale:* `gd/descriptors.py` lines 124-128 replace the volume by its largest
26-connected component *before* measuring `n_arms`, `rotor_r`, `hub_r`, `solidity`,
`ring_fill`, `sym_score`, `arm_width`, `hub_fill`. Hence those descriptors are
**bit-identical** for a fragmented volume and its projection (verified: zero differs
across every sample of all six white arms). A zero descriptor shift is therefore
evidence of *blindness*, not of harmlessness. This is Proposition 7.1's error one
level up.
*Alternatives considered:* accept the invariance as evidence that projection is
harmless (the reading proposed by the lead). **Rejected with evidence** - that
inference assumes the instrument can see the change, and it provably cannot.
*Consequence:* a QD archive indexed on these descriptors cannot separate clean from
fragmented geometry; `qd_cell_collision_rate = 1.0` means clean and fragmented shapes
land in the same cell by definition. This is a *fifth* blindness, and it is the one
that most weakens quality-diversity methodology.
*What would change my mind:* computing the descriptors on the *unprojected* volume
and reporting both. Then descriptor-space claims become testable, and this verdict
should be recomputed.

### D16.6 Projection verdict rests on the voxel census, and is conditionally SUPPORTED

*Measured:* substantial components (>= 2% of the object) are deleted from 3.4% of
samples at k=2 (gauss) rising to 33.6% at k=16 (white). Mean deleted mass 6.2% of the
object. Deleted components are compact: bbox fill median 0.615-1.000, typically
0.68-0.71, against 0.785 for a disc inscribed in its box; roundness 0.50-0.83.
*Verdict:* `SUPPORTED` - part-like mass is deleted in up to a third of samples.
*Alternatives considered:* (a) `REFUTED` on the descriptor evidence, as the lead
proposed; (b) `NOT_ADJUDICABLE` because the only structural instrument is blind.
*Rationale:* (a) is invalid for the reason in D16.5. (b) is too weak: the voxel census
is an independent, non-circular instrument and it measures a real effect. So the
verdict is SUPPORTED on the census, with `descriptor_suite_can_test_this = false`
recorded alongside it so no reader mistakes descriptor invariance for corroboration.
*What would change my mind:* F12 - a conservative repair achieving `frac_single` >= 0.95
at volume ratio in [0.98, 1.02] and identity IoU >= 0.98. That would show the
fragmentation is a non-problem and the contribution reduces to "the metrics are blind
to something easy to fix".

### D16.7 First-touch bias, disclosed: two of my own verdicts were wrong and were corrected by measurement

*Decision:* record both corrections in the JSON (`verdict_v1_circular`) rather than
overwrite them.
*What happened, in order:*
1. v1 reported `semantic_destruction: SUPPORTED` from `largest_shift_sd = 50.07` -
   circular, entirely from the tautological `n_comp3d`.
2. The correction proposed was "descriptors did not move, therefore projection is
   structure-preserving" - also wrong, because the descriptors are blind by
   construction (D16.5).
3. The corrected verdict comes from an instrument that can see the effect (voxel
   census), and reports the descriptor table as a *limitation* rather than as support.
*Rationale for keeping the history:* a correction that is not auditable is
indistinguishable from a number that was always right. The paper's credibility rests
on the blindness claim; if the authors were themselves fooled by the blindness once,
that is evidence for the claim, not against it, provided it is disclosed.

### D16.8 The slit calibration is declared vulnerable to the cherry-picking objection

*Decision:* report the blindness calibration *and* flag it as the weakest point
(F11 in MATH_NOTES).
*Rationale:* the slit is placed at a heuristic "waist" (minimum occupied cross-section
along the longest axis). A reviewer will ask whether that is a fair corruption or a
worst case. Measured: a 1-voxel slit costs 4.2e-4 accuracy and 0.0131 IoU while
dropping `frac_single` 1.000 -> 0.000, a sensitivity ratio of ~2.4e3.
*Alternatives considered:* present it without the caveat. Rejected - the caveat is
true and cheap.
*Required follow-up before the claim is strong:* random-slab corruption at matched
removed volume, and a comparison against the *observed* generator failure mode rather
than an idealised slit. Until that exists, the calibration is a demonstration that
blindness is *possible* at small volume cost, not a measurement of how often it
happens.

### D16.9 Cluster bootstrap, not observation bootstrap, and no CI below 4 clusters

*Decision:* `cluster_bootstrap_mean` resamples whole (k,seed) configurations;
returns `ci95 = None` with an explicit note below `MIN_CLUSTERS_FOR_CI = 4`.
*Alternatives considered:* bootstrap the 128 samples per arm (triples the apparent n
and would give a spuriously narrow interval); BCa interval (with 6 units the
acceleration constant is meaningless).
*Rationale:* the samples within an arm are dependent draws from one checkpoint; only
the checkpoint is exchangeable.

### D16.10 Everything in Part II is conditional on one seed

*Decision:* every Part II number carries "6 clusters, seed 0". No seed-generality
claim is made.
*What would change my mind:* seeds 1 and 2 arriving and agreeing within the reported
intervals. Then the caption changes and the claim strengthens; until then it does not.

### D16.11 Is the paper still worth writing? Yes, narrower, and the narrowing is the finding

*Position, with the reason:*
- The **generative** claim is weaker than hoped: the failure is repairable at ~98%
  volume retention, and the oracle's deficit (0.464) is a decoder property, not a
  diffusion property.
- The **evaluation** claim is stronger than hoped and is now triply supported:
  (i) accuracy is provably arrangement-blind (Prop. 7.4); (ii) matched-occupancy
  selection cannot explain the oracle gap (bias bounded at 0.094 vs a gap of 0.464);
  (iii) the descriptor/QD battery is blind *by construction* (`n_arms`, `rotor_r`,
  `hub_r`, `solidity` unchanged to the last bit, collision rate 1.0).
- So the contribution is **"the standard evaluation battery - including the
  descriptor space that QD methods archive on - is blind to a failure mode that
  actual generators exhibit, and the blindness is provable, not incidental."**
*Why not narrower still:* if the fragmentation were cosmetic, the blindness would be
a curiosity. It is not cosmetic: up to a third of samples lose compact, part-like
mass of ~6% of the object on average, and the repair that fixes it inflates volume by
13-20% in the closing variant while dropping identity IoU to 0.83-0.87. Repair is
neither free nor lossless.
*What would make me abandon this form:* F11 firing (slit is a cherry-picked worst
case) *and* F12 firing (a conservative repair exists). Either alone the paper
survives; both together leave only "metrics are imperfect", which is not publishable.
