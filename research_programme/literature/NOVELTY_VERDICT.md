# NOVELTY VERDICT

**Programme:** The Identifiability Gap / latent-geometry collapse.
**Date:** 2026-11-28. **Division:** Contemporary Literature & Novelty.
**Evidence base:** `verified_refs.bib` (135 entries), `PRIOR_ART_MATRIX.md` (103 tabulated
papers), raw API responses in `literature/_api/`. Every identifier below was read back from
arXiv or Crossref; no citation in this file is from memory.

---

## 0. The experiment this verdict is aimed at

A 3D-conv **VAE over binary voxel occupancy** of **2,313 AircraftVerse multirotor UAVs**,
latent width **k ∈ {2,4,8,16,32,64}**, evaluated with **four matched samplers that differ only
in the distribution imposed on z**:

1. constant mean emitter,
2. **Gaussian oracle** fitted to the aggregate posterior,
3. raw-latent DDPM,
4. whitened-latent DDPM;

plus a **truncation ablation at k=64** retaining the top-*r* whitened directions,
**r ∈ {4,8,16,32}**, with a measured **per-eigendirection decoder Jacobian RMS** and
**gain_i = σ_i · ‖J v_i‖**. Claim under test: directions whose decoded gain falls below the
decoder's own resolution carry no signal but do inject sampling noise; hence full whitening
is worse than truncation and an **interior optimum in r** exists. Additionally a
**feasible-by-construction parametric grammar** generator (hub + *k* arms + rotor discs,
dim ≈ 4+5*k*) compared under matched corpus/split/evaluation.

The verdict below answers the two questions that decide whether this is a paper or a
replication, then ranks the four framings.

---

## 1. Has anyone published "spectral truncation / partial whitening of VAE latents before latent diffusion"?

**No one has published that exact recipe. But every ingredient is published, and one paper is
close enough that we must state our contribution relative to it.**

### 1a. The closest work: `mounayer2025vrrae` — Variational Rank Reduction Autoencoders

**Jad Mounayer, Alicia Tierz, Jerome Tomezyk, Chady Ghnatios, Francisco Chinesta,
"Variational Rank Reduction Autoencoders", arXiv:2505.09458 (2025).** Verified abstract, read
in full. Code: `github.com/JadM133/RRAEs` (JAX/Equinox).

What it does, in its own words: deterministic Rank Reduction Autoencoders "enforce by
construction a regularization on the latent space by **applying a truncated SVD**"; the
variational version adds KL regularisation, and the authors claim "the regularization induced
by the SVD not only makes VRRAEs **better generators than VAEs**, but also **reduces the
possibility of posterior collapse**."

Supporting lineage from the same group, also verified:
- `mounayer2024rrae` (arXiv:2405.13980) — the deterministic RRAE: truncated SVD during
  training, bottleneck defined by **latent-matrix rank**, plus an adaptive rank selector.
- `tierz2025vrrae` (arXiv:2509.08515) — VRRAE + DeepONets for **generative thermal design**;
  explicitly an *engineering* generative-design application, and explicitly argues that a
  truncated SVD inside the latent space yields continuous, interpretable representations that
  "mitigate posterior collapse".

**Therefore: "truncate the latent basis, then generate" is already published, including in an
engineering-design setting.** Also relevant: `takhanov2023jacobianrank` (arXiv:2306.14194)
constrains the **Jacobian rank** of an autoencoder so its range is a *k*-dimensional manifold —
i.e. "restrict the latent to a low-dimensional submanifold" as a *training* constraint.

### 1b. The closest work on the *whitening* half: `jeong2026rbldc`

**Hyunseok Jeong, Jaeho Jeon, Young-Sik Kim, "RB-LDC: Redundancy-Balanced Latent Coding for
Noise-Robust Diffusion Latents", arXiv:2611.13955 (2026).**

This paper already writes the sentence our mechanism needs. Verified abstract: *"**After
whitening, forward diffusion corrupts every direction at the same SNR, despite unequal
decoder sensitivities.**"* It then studies "an invertible linear layer between the encoder and
diffusion process that **shifts each direction's log-SNR**", derives an **exact spectral
expression** for LMMSE recovery risk, and shows the optimal allocation "**aligns with the
decoder's expected pullback metric**", computed from **Jacobian-based sensitivity estimates**,
following a **power law in sensitivity**.

**This is our mechanism, formalised better than we planned to formalise it, in the image
domain.** Our `gain_i = σ_i · ‖J v_i‖` is a close cousin of their decoder-sensitivity-weighted
per-direction risk. This is the single most serious threat to the "spectral-truncation recipe"
framing, and it must be cited prominently rather than buried.

### 1c. The closest work on the *spectrum-should-be-biased* half: `liu2025spectralbiasing`

**Shizhan Liu, Xinran Deng, Zhuoyi Yang, Jiayan Teng, Xiaotao Gu, Jie Tang, "Delving into
Latent Spectral Biasing of Video VAEs for Superior Diffusability", arXiv:2512.05394**
(v1 Dec 2025, v3 Jul 2026; ECCV 2026). Code: `github.com/zai-org/SSVAE`.

Verified abstract: it identifies "two spectral properties essential for diffusion training",
one being "a **channel-wise eigenspectrum dominated by a few modes**", and induces them with
regularisers, getting 3× faster convergence and +10% video reward. The authors' framing —
quoted on the project's model card — is that **"biased, rather than uniform, spectra lead to
improved diffusability."**

**That is the qualitative core of our whitening prediction, stated in 2025.** Whitening is the
operation that makes a spectrum *uniform*; this paper says uniform is the wrong target. We are
therefore not discovering that full whitening is bad — we would be *reproducing a known
qualitative result in a new domain*, unless we add what they did not: a **measured interior
optimum in r** and a **per-direction gain criterion** that predicts where the optimum sits.

### 1d. Two adjacent papers that shape how we must phrase the claim

- **`li2026varianceexp` (arXiv:2603.21085, CVPR 2026)** — "Taming Sampling Perturbations with
  Variance Expansion Loss". Argues β-VAE tokenizers "produce **overly compact latent
  manifolds** that are highly sensitive to stochastic perturbations" and **expands** latent
  variance to fix it. **This points the opposite way from a naive reading of our hypothesis.**
  Consequence: we cannot claim "more latent variance is harmful". We must claim the narrower
  thing — *variance injected into directions whose decoded gain is below the decoder's
  resolution is wasted and actively harmful, while variance in high-gain directions is
  necessary*. Both papers can be true at once, but only if we say it precisely.
- **`liu2026lvrae` (arXiv:2602.08620)** — attributes decoder fragility to "**excessive decoder
  responses along directions off the data manifold**" and fixes it by **noise injection into
  the generated latent**. That is our "off-manifold garbage" language, already in print.

### 1e. Verdict on question 1

**Incremental, not novel, at the level of the recipe.** The defensible residual novelty is:
(i) the specific object — **retain top-r whitened PCA directions and zero the rest, inside a
diffusion sampler, on a voxel-occupancy engineering-geometry latent**; (ii) the **explicit
interior optimum in r** as a measured quantity rather than an implied regularisation
preference; (iii) the **gain_i criterion tied to decoder resolution** as the *predictor* of
where that optimum lies. Item (iii) is the only genuinely new theoretical content, and it is
close to RB-LDC's sensitivity weighting.

**Absence-of-evidence caveat.** Four targeted arXiv queries returned **zero** hits:
`abs:"truncated" AND abs:"latent" AND abs:"diffusion" AND abs:"principal"`;
`all:"PCA" AND all:"latent" AND all:"diffusion" AND all:"truncation"`;
`abs:"whiten" AND abs:"3D shape"`;
`abs:"PCA" AND abs:"latent" AND abs:"3D shape generation"`.
Zero arXiv hits is **not** proof that the recipe is unpublished — it may exist in a journal,
a thesis, or under different vocabulary. It is evidence, not a guarantee.

---

## 2. Has anyone published that reconstruction-vs-generation mismatch in latent 3D generative models is explained by latent spectrum / intrinsic dimension?

**The general claim is published repeatedly — for images, video, and general deep generative
models. The specific claim, for 3D engineering geometry, is not.**

### 2a. "Reconstruction quality does not predict generation quality, and latent geometry does"

Three independent verified statements:

- **`zhong2026diffusability` (arXiv:2606.03578)** — *"better reconstruction quality of a
  tokenizer does not necessarily translate into better generation quality"*; introduces
  **Velocity Irreducible Variance (VIV)** and reports it is "one of the most stable predictors
  of generation quality". This is our Claim 3's structure — *a latent statistic beats
  reconstruction error as a predictor* — already instantiated, with a different statistic, on
  image tokenizers.
- **`yue2026pae` (arXiv:2605.07915)** — finds three latent-manifold properties "**more
  consistent with downstream generation quality than reconstruction fidelity**"; SOTA gFID
  1.03 on ImageNet 256.
- **`li2026varianceexp` (arXiv:2603.21085)** — robustness to sampling perturbation, not
  reconstruction accuracy, governs generation quality.

**This is the most important finding in this entire report.** Our Claim 3 is *"latent-spectrum
geometry predicts collapse better than reconstruction error does."* That proposition — with
"latent-spectrum geometry" replaced by VIV, or by manifold continuity, or by perturbation
robustness — is **already established three times over in the image domain.** A reviewer will
say: *of course* a latent statistic predicts generation better than reconstruction error; that
is the accepted 2026 position in tokenizer design. Our result would be a domain transfer.

### 2b. "Dimensional collapse is the mechanism"

- **`achilli2024losingdim` (arXiv:2410.08727)** — "**Losing dimensions: Geometric memorization
  in generative diffusion**". Verified abstract: as data become scarce, diffusion models
  "experience a **smooth collapse where their capacity to vary across independent directions
  diminishes**"; they **measure latent dimensionality via the learned score field**; "salient
  features collapse first, then finer details, leading to near point-wise replication."

  **This is the closest published description of our phenomenon.** Note how precisely it
  matches our observation of near-constant, near-duplicate outputs. The differences that
  matter: their driver is **data scarcity in pixel-space diffusion**, ours is a
  **prior/decoder mismatch in a VAE latent**; theirs is memorization, ours is
  collapse-to-mean.

- **`rogel2026intrinsicgeom` (arXiv:2606.26408)** — validates that the ID recovered from a
  diffusion model's score function **matches the analytical degrees of freedom** of a
  constraint manifold, on UR5 and Franka IK. This is the cleanest existing *validation* that
  the ID-recovery measurement is meaningful — on a different object.
- **`stanczuk2022dimension` (arXiv:2212.12611)** — the ID-from-score estimator itself.
- **`wu2026lowdim` (2605.30153)**, **`zhang2026manifolddiff` (2603.20645)**,
  **`potaptchik2024linear` (2410.09046)** — theory: diffusion sample complexity and
  convergence scale with **intrinsic dimension**, so ID is *the* controlling quantity.

### 2c. The per-direction spectral criterion for collapse already exists

This is the sharpest technical threat and it is **four papers deep**:

- **`li2025phasetransition` (arXiv:2510.01621, Physica A)** — "posterior collapse occurs when
  the **decoder variance exceeds the largest eigenvalue of the data covariance matrix**."
- **`hirn2026spectroscopy` (arXiv:2605.22691)** — collapse **is** latent feature selection;
  each coordinate's importance "**is given by the corresponding PCA eigenvalue**"; β produces
  "a ranked spectrum of collapse events".
- **`hirn2026effective` (arXiv:2608.10599)** — in non-linear VAEs, β "acts as a **spectral
  cutoff** by collapsing low-utility latent coordinates"; the **ordering is preserved over
  resolved ranks**.
- **`li2026residualspectral` (arXiv:2610.11257)** — dimension-wise collapse as a fluctuation
  theory; a direction reactivates when "**decoder variance falls below the residual spectral
  upper edge**."

**Read that last line against our `gain_i`.** Our claim is: a direction is useless when its
decoded gain `σ_i‖J v_i‖` is below the decoder's resolution. Their claim is: a direction is
dead when decoder variance falls below a spectral edge. These are the same criterion in
different coordinates. **We must cite all four and position Γ as a global aggregation of a
per-direction criterion that is already established.**

### 2d. Verdict on question 2

**The proposition is published for images/video; the per-direction spectral criterion is
published four times; the 3D-engineering-geometry instance is not published.** Also note the
measurement hazard: `chun2025dimrep` shows the **participation ratio is badly biased at small
sample size** — our corpus is 2,313 samples, and Γ is defined *via* the participation ratio.
And `schulte2026rethinking` argues common ID estimators "are not tracking the true underlying
ID" at all. **Γ as currently defined is therefore vulnerable on measurement grounds before it
is vulnerable on novelty grounds.**

---

## 3. The closest published work, and precisely what remains new

### Closest overall

**`mounayer2025vrrae` — arXiv:2505.09458** (truncated SVD latent + VAE + explicit
generation-quality and posterior-collapse benefits), with **`jeong2026rbldc` —
arXiv:2611.13955** as the closest on the *mechanism* (per-direction decoder sensitivity ×
latent scale governs what whitening destroys).

If the paper needs **one** identifier for "closest prior work", cite **arXiv:2505.09458** for
the recipe and **arXiv:2611.13955** for the theory. Naming only one would be misleading.

### What remains genuinely new — stated narrowly so it survives review

1. **The domain object.** No verified paper measures this on **binary voxel occupancy of
   engineering geometry** (multirotor UAVs from AircraftVerse). All spectral/diffusability work
   is images or video; all 3D work uses SDF/mesh/point/vecset/octree representations and does
   not report a reconstruction-vs-generation gap. *Strength: medium.* Domain transfer alone is
   a workshop paper, not a main-track contribution.

2. **The matched-sampler ablation as a controlled decomposition.** Four samplers that differ
   **only** in the distribution imposed on z, across a **k-sweep {2…64}**, is a cleaner
   experimental design than anything verified here. It isolates *prior mismatch* from
   *decoder error* — and the **oracle-Gaussian sampler is the key control**: if an oracle prior
   fitted to the aggregate posterior also collapses, the prior is not the binding constraint
   and the thesis is falsified. **No verified paper runs this control.** *Strength: this is the
   strongest genuine novelty we have.*

3. **The interior optimum in r as a measured curve.** `liu2025spectralbiasing` asserts biased
   spectra help; `mounayer2025vrrae` truncates by rank. **Neither reports a non-monotonic
   accuracy-vs-r curve with a located interior optimum**, which is what our `r ∈ {4,8,16,32}`
   ablation at k=64 measures. *Strength: medium-good, if the optimum is real and reproducible.*

4. **The matched-budget learned-vs-procedural comparison.** `yang2026airfoilgen` already
   claims "valid-by-construction" for airfoils, so feasibility-by-construction is not novel.
   What is not present: a grammar model and a learned latent model compared on **the same
   corpus, same split, same evaluation, same sampling budget**, on a **joint**
   validity/diversity/novelty/conditioning criterion. *Strength: medium; it is a benchmark
   contribution, and benchmarks need breadth we do not have (one corpus, one GPU).*

5. **The falsification structure.** TH-1…TH-4 are pre-committed with thresholds
   (|Spearman| < 0.3, etc.). Publishing a **negative result** with a matched-budget control is
   a real contribution in a literature that mostly reports positive recipes.

### What is *not* new (do not claim)

- Truncating a latent basis before generation — `mounayer2025vrrae`, `mounayer2024rrae`.
- "Biased/uniform latent spectra determine diffusability" — `liu2025spectralbiasing`.
- "Whitening equalises SNR across directions despite unequal decoder sensitivity" —
  `jeong2026rbldc`. **This is almost our exact sentence.**
- "Per-direction spectral cutoffs determine which latents collapse" — `li2025phasetransition`,
  `hirn2026spectroscopy`, `hirn2026effective`, `li2026residualspectral`.
- "Reconstruction quality does not predict generation quality; latent geometry does" —
  `zhong2026diffusability`, `yue2026pae`, `li2026varianceexp`.
- "Dimensional collapse → near point-wise replication" — `achilli2024losingdim`.
- "Intrinsic dimension is recoverable from a trained generative model" — `stanczuk2022dimension`,
  `rogel2026intrinsicgeom`.
- "Valid-by-construction generative design" — `yang2026airfoilgen`.
- "Gap between statistical-similarity metrics and design novelty" — `regenwetter2023beyond`.

---

## 4. Which framing is most defensible?

Ranked, with the reasoning that a hostile reviewer would apply.

### Rank 1 — **(a) mechanistic collapse diagnostic**, *but only in the matched-sampler form*

This is the most defensible framing **provided** the headline is the **oracle-vs-DDPM
decomposition** rather than "Γ predicts collapse". Reasons:

- The oracle sampler is a **falsification instrument**, not a metric. If oracle-Gaussian
  sampling of the aggregate posterior also collapses, then prior mismatch is *not* the cause
  and the paper has a clean negative result. If it does not collapse while DDPM-on-raw-latents
  does, the cause is localised in the prior/score model. **Either outcome is publishable and
  neither depends on Γ being a good statistic.**
- It survives the §2c threat: we are not claiming to *discover* the per-direction criterion,
  we are using it to *explain* a measured 3D phenomenon under a controlled decomposition.
- It survives the §2a threat: we are not claiming "latent geometry predicts generation better
  than reconstruction" as a general truth (already known); we are claiming a **specific
  decomposition of a specific failure in a specific representation family.**

**Condition for this framing to hold:** Γ must be reported as a *descriptive* statistic with
the bias-corrected participation ratio (`chun2025dimrep`) alongside, and with a synthetic
control of known ID. If Γ is presented as *the* predictor, framing (a) collapses into a weaker
version of `zhong2026diffusability`.

### Rank 2 — **(d) negative result on the identifiability gap**

Genuinely valuable if the data go that way, and cheap to make credible: the pre-committed
falsifiers already exist. A well-controlled negative result — "reconstruction-vs-generation
mismatch in 3D voxel VAEs is *not* explained by latent-spectrum geometry; an oracle prior fixes
it / does not fix it" — is publishable in a way that a marginal positive result is not.
**This is the safest fallback and should be prepared in parallel from day one**, because the
experiment is already designed to produce it.

### Rank 3 — **(c) matched-budget learned-vs-procedural comparison**

Real but weaker. It is a benchmark contribution on **one corpus with one GPU**; `ShapeBench`
(`2605.20763`) does matched-budget ASO benchmarking across **103 tasks and 8 shape classes**,
and `GLUE` (`2512.19469`) already coordinates generators for system-level feasibility. Our
version would be a single-corpus ablation. Worth **one section**, not the headline.

### Rank 4 — **(b) spectral-truncation sampling recipe**

**Least defensible as a headline.** The recipe is `mounayer2025vrrae`'s idea applied to a new
representation; the mechanism is `jeong2026rbldc`'s sentence; the qualitative prediction is
`liu2025spectralbiasing`'s finding; and `li2026varianceexp` publishes the opposite
prescription (expand variance) which we would have to reconcile explicitly. Reporting it as
"a recipe" invites the reviewer to reply "this is VRRAE with a different sampler". **Keep it
as a supporting experiment that explains *why* the diagnostic works**, not as the contribution.

### Recommended headline sentence

> We do not claim that latent spectral geometry governs generation quality — that is
> established for image and video tokenizers. We show, on voxelised engineering geometry and
> under a matched-sampler decomposition that isolates the sampling prior from the decoder,
> **which** of the two is responsible for free-running collapse, and we test whether the
> latent spectrum localises it better than reconstruction error does.

---

## 5. What existing work does BETTER than this repository

Stated plainly so the paper does not overclaim.

| Dimension | Who does it better | Identifier | What we must concede |
|---|---|---|---|
| **Per-direction theory of what whitening destroys** | RB-LDC derives an exact spectral expression for LMMSE risk under an energy budget and proves a **unique optimal allocation** with a power law in decoder sensitivity | `2611.13955` | Our `gain_i` and interior optimum in r are a heuristic version of a solved problem. We cannot present the criterion as new theory. |
| **Scale and rigour of latent-diffusability evidence** | Sweeps a large collection of tokenizers × several diffusion backbones; introduces and validates VIV | `2606.03578` | One corpus, one GPU, one architecture family. Our evidence will be far thinner. |
| **Formal proof that latent truncation helps generation** | VRRAE gives SVD-truncated latents with FID evidence and a collapse-reduction claim | `2505.09458` | We will have a curve; they have a method plus code. |
| **ID measurement validated against ground truth** | Recovers ID from the score function and checks it against *analytically known* manifold DOF | `2606.26408` | We have no ground-truth ID for our corpus. Γ is an estimate with no reference value. |
| **State-of-the-art 3D generation quality** | LION, 3DShape2VecSet, OctFusion, DiT-3D, BrepGen, etc. | `2210.06978`, `2301.11445`, `2408.14732`, `2307.01831`, `2401.15563` | We are not competing on generation quality and must never imply we are. OctFusion generates at 2.5 s/shape on a 4090; we have an 8 GB laptop GPU. |
| **Physics fidelity** | HiLiftAeroML: 1,800 WMLES runs on 300–500 M cell grids, validated against wind tunnel; Rak et al. give D3Q27 LBM-LES vs. measured Cp with stated RMSE | `2605.19565`, `2302.04951` | Our "physics" is a reduced-order proxy plus an internal LBM sanity check. **Do not use the word "validated" for our aerodynamics.** |
| **Engineering-design evaluation methodology** | Beyond Statistical Similarity curates design-specific metrics with released code | `10.1016/j.cad.2023.103609` | Our validity/diversity/novelty battery should adopt their metrics, not invent our own. |
| **Memorization/population-failure analysis in 3D** | Empirical memorization framework for 3D generative models, with code | `2512.23628` | Closest existing 3D population-failure study; we must cite it as prior art on the *measurement*, even though the phenomenon differs. |
| **Benchmark breadth for matched-budget comparison** | ShapeBench: 103 tasks, 8 shape categories, matched-budget SOTA baselines, CFD fidelity-gap protocol | `2605.20763` | Our matched-budget comparison covers one corpus. Frame it as a case study, not a benchmark. |

### Three specific overclaim risks

1. **"We identify the mechanism of latent-geometry collapse."** No — `jeong2026rbldc`
   identifies the mechanism for image latents, and `li2025phasetransition` /
   `hirn2026spectroscopy` identify the per-direction spectral criterion. We *instantiate and
   test* it on 3D engineering geometry.
2. **"Reconstruction-vs-generation mismatch is explained by latent spectrum."** As a general
   proposition this is already the accepted position (`2606.03578`, `2605.07915`,
   `2603.21085`). We may only claim the 3D/voxel instance and the matched-sampler
   decomposition.
3. **"Our grammar generator is feasible by construction."** `yang2026airfoilgen` already
   markets exactly this phrase. Ours is a different geometry family; say "feasible by
   construction *for the multirotor family*", never as a novel property of generative models.

---

## 6. Bottom line

**This is not a novel mechanism paper. It is a novel *setting and decomposition* paper, and it
must be written that way.**

The literature already contains: the mechanism (`2611.13955`), the qualitative spectral claim
(`2512.05394`), the truncation recipe (`2505.09458`), the per-direction collapse criterion
(`2510.01621`, `2605.22691`, `2608.10599`, `2610.11257`), the "reconstruction ≠ generation"
finding (`2606.03578`, `2605.07915`, `2603.21085`), and the dimensional-collapse phenomenology
(`2410.08727`). Publishing any of those as our discovery would be a serious misrepresentation.

What the literature does **not** contain is a **matched-sampler decomposition** — constant
mean, oracle-Gaussian aggregate posterior, raw DDPM, whitened DDPM — run across a **latent-width
sweep on binary voxelised engineering geometry**, with a **truncation curve** that locates an
interior optimum and a **gain criterion** that predicts where it sits, alongside a
**matched-budget procedural baseline**. That is a real, bounded, defensible contribution. It is
also fragile in one specific way worth stating internally: **if the oracle-Gaussian sampler
also collapses, the headline becomes a negative result** — which the falsifier set already
anticipates and which should be written up as a contribution rather than a failure.