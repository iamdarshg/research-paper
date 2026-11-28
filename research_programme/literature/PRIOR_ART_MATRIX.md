# PRIOR ART MATRIX

**Programme:** *The Identifiability Gap / latent-geometry collapse* — a latent generative
model of 3D engineering geometry (voxel occupancy) reconstructs well but its free-running
samples collapse.
**Compiled:** 2026-11-28. **Division:** Contemporary Literature & Novelty.

---

## 0. How this file was built, and what its limits are

**Verification protocol.** Every row below corresponds to a record that was read back from
an authoritative API response — the arXiv Atom API (`export.arxiv.org/api/query`) or the
Crossref REST API (`api.crossref.org/works/<DOI>`). The title, author list, year and
identifier in each row are the values the API returned, not values typed from memory. The
raw responses are on disk under `literature/_api/`. Prior-art *conclusions* were taken from
the returned abstract text, never inferred from a title.

**A deliberate, important limitation.** These rows were populated from **abstracts**, not
from full texts. Any field the abstract did not state is marked **`n/s`** (*not stated*) and
is **not** guessed. This is why the "dataset size", "compute" and "reported limitations"
columns are sparse: inventing plausible values would have been the single worst failure mode
available to this task. If a cell matters to the argument, it must be filled from the paper
body before it is cited as fact.

**Excluded.** Nothing was entered as UNVERIFIED-and-claimed. Where a topic yielded no
verified source (see §12, reference-area conventions) the gap is stated explicitly rather
than papered over.

**Legends.** *Relevance:* **A** = directly threatens or constitutes our contribution;
**B** = strong supporting context the paper must cite; **C** = peripheral / methodological
plumbing. `dim` = latent or representation dimensionality. `n/s` = not stated in abstract.

**Counts.** 135 entries in `verified_refs.bib` (133 arXiv + 2 Crossref). 103 papers are
tabulated below; the remainder are ancillary citations carried in the bib only.

---

## 1. Intrinsic-dimension estimation — the measurement our Claim 2 depends on

| # | Paper | Venue · year | Exact contribution | Repr. / dim | Architecture | Data | Cond. | Physics | Validation / baselines | Compute | Code / data |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **facco2017twonn** `1803.06992` | Sci. Rep. 7, 2017 (DOI 10.1038/s41598-017-11873-y) | ID estimator using only the distance to the 1st and 2nd nearest neighbour; exact for uniformly distributed data, consistent in general; block analysis separates relevant dims from high-dim noise | point sample, ambient `n/s` | none (estimator) | molecular-simulation and image data | — | — | vs. curvature/density-variation sensitivity of prior estimators | n/s | `n/s` |
| 2 | **fan2010pcaid** `1002.2050` | arXiv 2010 | Local-PCA ID estimation for non-linear structure: minimal cover, per-subset PCA, variance check over neighbourhood sizes | point sample | none (estimator) | synthetic + real | — | — | vs. global PCA (argued ineffective for non-linear data) | n/s | `n/s` |
| 3 | **bac2021scikitdimension** `2109.02596` | Entropy 23(10):1368, 2021 | Uniform Python implementation of most known ID estimators; benchmark over >500 real and synthetic datasets | generic | library | >500 datasets | — | — | cross-estimator benchmark | n/s | **yes** — `github.com/j-bac/scikit-dimension` |
| 4 | **chun2025dimrep** `2509.26560` | arXiv 2025 | **Shows the participation ratio of eigenvalues is strongly biased at small sample size**, and gives a bias-corrected estimator; applies it to calcium imaging, electrophysiology, fMRI and LLM activations | eigen-spectrum of a sample matrix | none (estimator) | neural recordings + LLM activations | — | — | vs. uncorrected participation ratio on synthetic data with known dim | n/s | `n/s` |
| 5 | **schulte2026rethinking** `2604.20276` | AISTATS 2026 | Argues theoretically and empirically that **common ID estimators are not tracking the true underlying ID** of a neural representation; reinterprets what drives reported ID results | neural representation | none (critique) | `n/s` | — | — | re-analysis of published ID results | n/s | `n/s` |
| 6 | **garrido2023rankme** `2210.02885` | ICML 2023 | Effective **rank** of a representation matrix as a label-free quality criterion; no hyper-parameters; used for model selection | representation matrix | none (metric) | hundreds of training episodes | — | — | vs. label-based selection | n/s | `n/s` |
| 7 | **marchetti2025fput** `2411.02058` | Chaos 35, 103118 (2025) | Estimates ID of FPUT trajectories by **three** routes — participation ratio, Kaiser rule, Kneedle — and shows they agree that ID grows with non-linearity | PCA spectrum of 4,000,000 points, N=32 oscillators | none (analysis) | 4·10⁶ trajectory points | — | statistical-mechanics model | cross-method agreement | n/s | `n/s` |
| 7b | **gomtsyan2019geomle** `1904.06151` | arXiv 2019 | Shows that accounting for the geometry of the unknown support yields a **polynomial correction to the standard MLE (Levina–Bickel-style) intrinsic-dimension estimate** for flat manifolds; the GeoMLE algorithm | point sample | none (estimator) | `n/s` | — | — | argues existing ID estimators are unreliable under non-linear embedding | n/s | `n/s` |

**Why this block matters to us.** Row 4 is a direct methodological hazard: our Claim 2
defines Γ using the **participation ratio of the aggregate-posterior covariance**, and our
corpus has only 2,313 samples. Chun et al. show that this estimator is biased precisely in
that regime. Row 5 is worse in kind — it claims the estimator family may not track true ID at
all. Both must be answered in the paper (e.g. by reporting the bias-corrected estimator
alongside, and by a synthetic control with known ID), or Claim 2's measured quantity is not
defensible as "intrinsic dimension".

---

## 2. Intrinsic dimension meets diffusion — the theory our framing sits inside

| # | Paper | Venue · year | Exact contribution | Repr. / dim | Architecture | Data | Cond. | Physics | Validation / baselines | Compute | Code / data |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 | **stanczuk2022dimension** `2212.12611` | arXiv 2022 | Proves the score function points along the normal bundle at low noise, giving an **ID estimator from a trained diffusion model**; first such estimator | ambient data | diffusion (score) | Euclidean + image | — | — | outperforms established statistical ID estimators | n/s | `n/s` |
| 9 | **achilli2024losingdim** `2410.08727` | arXiv 2024 | Memorization in diffusion is a **smooth dimensional collapse**: "capacity to vary across independent directions diminishes"; measures latent dimensionality **via the learned score field**; salient features collapse first | score-field latent dim | diffusion | synthetic + real | — | analogy to condensation | theory vs. synthetic and real data | n/s | `n/s` |
| 10 | **wu2026lowdim** `2605.30153` | arXiv 2026 | Sample complexity of diffusion on a union of low-dim subspaces is Õ(ε^{−k∨2}) in **intrinsic dimension k**, not ambient D | union of subspaces | diffusion (theory) | theory | — | — | improves on bounds needing bounded density/smoothness | — | `n/s` |
| 11 | **zhang2026manifolddiff** `2603.20645` | arXiv 2026 | Score decomposition for data on a smooth Riemannian manifold; statistical rates governed by **intrinsic dimension and manifold curvature** | Riemannian manifold | diffusion (theory) | theory | — | — | rates for score estimation and distribution learning | — | `n/s` |
| 12 | **potaptchik2024linear** `2410.09046` | arXiv 2024 | Number of diffusion steps to converge in KL is **linear in intrinsic dimension d** (up to logs), and this is sharp | manifold, dim d | diffusion (theory) | theory | — | — | vs. bounds linear in D or superlinear in d | — | `n/s` |
| 13 | **rogel2026intrinsicgeom** `2606.26408` | arXiv 2026 | Uses constrained inverse kinematics — manifolds with **analytically known** ID — as ground truth; recovered ID from the score function **matches the analytical DOF** for UR5 and Franka | configuration manifold | conditional diffusion | 2 robots × 7 constraint families | task-space constraint | rigid-body kinematics | analytical DOF as ground truth | n/s | `n/s` |
| 14 | **loaiza2024manifoldsurvey** `2404.02954` | arXiv 2024 (survey) | Survey of DGMs through the manifold hypothesis; proves likelihood numerical instability is unavoidable at low intrinsic dimension; **interprets latent diffusion as approximately minimising Wasserstein distance** | — | survey | — | — | — | — | — | `n/s` |

**Why this block matters.** Rows 9–13 establish, in five independent ways, that *latent
dimensionality is the right coordinate system in which to describe generative failure*.
Row 9 is the closest statement in the literature to our mechanism ("capacity to vary across
independent directions diminishes"), but it is about **memorization under data scarcity in
pixel-space diffusion**, not about a **VAE-decoder/prior mismatch in engineering geometry**.
Row 13 is the cleanest existing demonstration that a diffusion model's recovered ID equals
the true DOF — i.e. the measurement we want to make has been made, on a different object.

---

## 3. Latent spectrum, whitening and diffusability — **the novelty-critical block (i)**

| # | Paper | Venue · year | Exact contribution | Repr. / dim | Architecture | Data | Cond. | Physics | Validation / baselines | Compute | Code / data |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 15 | **liu2025spectralbiasing** `2512.05394` | arXiv v1 2025-12-05, v3 2026-07-24; ECCV 2026 | Statistical analysis of video-VAE latents identifies two spectral properties needed for diffusion: a **spatio-temporal spectrum biased to low frequencies** and a **channel-wise eigenspectrum dominated by a few modes**. Induces them with Local Correlation Regularization + Latent Masked Reconstruction (SSVAE) | video VAE latent | VAE + diffusion | video (n/s) | — | — | 3× faster text-to-video convergence, +10% video reward vs. strong open VAEs | n/s | **yes** — `github.com/zai-org/SSVAE` |
| 16 | **zhong2026diffusability** `2606.03578` | arXiv 2026 | Systematic study of "latent diffusability" across many tokenizers × several diffusion backbones; tests semantic separability, affine equivariance, distribution uniformity, spatial structure, spectral smoothness, manifold continuity; introduces **Velocity Irreducible Variance (VIV)** | image tokenizer latent | many tokenizers × several backbones | many tokenizers trained | — | — | VIV reported as the most stable predictor of generation quality | large (tokenizer sweep) | `n/s` |
| 17 | **yue2026pae** `2605.07915` | arXiv 2026 | Identifies three diffusion-friendly latent-manifold properties (coherent spatial structure, local manifold continuity, global manifold semantics) and shows they **correlate with generation quality more consistently than reconstruction fidelity**; Prior-Aligned AutoEncoder reaches gFID 1.03 on ImageNet 256 | image latent | AE + DiT-class backbone | ImageNet 256² | — | — | vs. prior tokenizers/RAE; 13× faster convergence | n/s | `n/s` |
| 18 | **li2026varianceexp** `2603.21085` | CVPR 2026 | Argues β-VAE tokenizers produce **overly compact latent manifolds** that are hypersensitive to stochastic sampling perturbations; proposes a **Variance Expansion** loss that counteracts variance collapse | image latent | β-VAE + diffusion | n/s | — | — | improves generation across several LDM architectures | n/s | `n/s` |
| 19 | **jeong2026rbldc** `2611.13955` | arXiv 2026 | States that **"after whitening, forward diffusion corrupts every direction at the same SNR, despite unequal decoder sensitivities"**; derives an exact spectral expression for LMMSE recovery risk of an invertible linear latent layer; allocation follows a **power law in decoder sensitivity** (exponent ½ for ε-prediction, ⅔ for x-prediction under cosine); instantiates RB-LDC with **Jacobian-based sensitivity** | image latent | invertible linear layer + diffusion | ImageNet 256² | — | — | SD-VAE and VA-VAE; 15 SNRs × 3 seeds; perturbed FID −17.1 on VA-VAE block-local | n/s | `n/s` |
| 20 | **liu2026lvrae** `2602.08620` | arXiv 2026 | Observes that high-dim information-rich latents make decoders perturbation-sensitive, and attributes this to **"excessive decoder responses along directions off the data manifold"**; fixes by decoder fine-tuning + **controlled noise injection** into the generated latent | image latent | representation AE | n/s | — | — | improved reconstruction + generative quality | n/s | **yes** — `github.com/modyu-liu/LVRAE` |
| 21 | **luo2026patchpca** `2611.12852` | NeurIPS 2026 (Spotlight) | Patch-wise PCA analysis of pixel-space flow matching; identifies a **bandwidth bottleneck**: velocity in minor components is dominated by the raw noisy input; x-prediction acts as an implicit conditional-mean decoder recovering discarded components | patch PCA | flow matching / DiT | ImageNet 256² | — | — | competitive ImageNet 256 | n/s | **yes** (stated) |
| 22 | **alido2025whitenedscore** `2505.10311` | arXiv 2025 | **Whitened Score** diffusion: learns the whitened score instead of the score, enabling stable training under **arbitrary anisotropic Gaussian** forward noising without covariance inversion | image | score SDE | imaging inverse problems | — | — | vs. standard score-based DMs on anisotropic processes | n/s | `n/s` |
| 23 | **vasic2026energynoise** `2610.07206` | arXiv 2026 | Energy-adaptive noise schedule **and whitening** for transform-domain diffusion; makes the forward schedule follow the spectral-energy organisation of the image | spectral coefficients | spectral diffusion | natural images | — | — | vs. coefficient scaling / normalisation / frequency prioritisation | n/s | `n/s` |

**Reading of this block — see `NOVELTY_VERDICT.md` §1 for the full argument.** Three facts
stand out. (i) Row 15 already asserts that a *biased* (low-rank, few-mode) latent spectrum
is **better** for diffusion than a uniform one — the qualitative half of our whitening
hypothesis, in the video domain. (ii) Row 19 already writes down the exact sentence our
mechanism needs ("after whitening ... every direction at the same SNR, despite unequal
decoder sensitivities") and already uses **per-direction decoder sensitivity times latent
scale** to reallocate capacity. (iii) Row 18 points the *opposite* way — it wants *more*
latent variance, not less — which means our story cannot be "more variance is bad"; it must
be specifically "variance injected where decoded gain is below the decoder's resolution is
wasted and harmful". That is a narrower and more defensible claim than "whitening is bad".

---

## 4. Rank-reduced / SVD-truncated latent spaces — **the novelty-critical block (ii)**

| # | Paper | Venue · year | Exact contribution | Repr. / dim | Architecture | Data | Cond. | Physics | Validation / baselines | Compute | Code / data |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 24 | **mounayer2024rrae** `2405.13980` | arXiv 2024 | **Rank Reduction Autoencoders**: regularise the latent space by applying a **truncated SVD during training**; the bottleneck is defined by the **rank of the latent matrix**, decoupling bottleneck size from encoder/decoder width; adaptive variant picks the rank | latent matrix, rank r | deterministic AE | synthetic, MNIST, Fashion-MNIST, CelebA | — | — | vs. vanilla AEs (large and small latent) and other regularising AEs | n/s | `n/s` |
| 25 | **mounayer2025vrrae** `2505.09458` | arXiv 2025 | **Variational** RRAE: truncated SVD in the latent space **plus KL regularisation**; claims the SVD regularisation "not only makes VRRAEs better generators than VAEs, but also **reduces the possibility of posterior collapse**" | latent, rank r | VAE + truncated SVD | synthetic + MNIST, CelebA, CIFAR-10 | — | — | FID on random generation and interpolation vs. VAE and RRAE | n/s | **yes** — `github.com/JadM133/RRAEs` (JAX/Equinox) |
| 26 | **tierz2025vrrae** `2509.08515` | arXiv 2025 | Pairs VRRAE with DeepONets for **generative thermal design**; argues AE/VAE latent spaces are unstructured with discontinuities, and the **truncated SVD inside the latent space** yields continuous, interpretable representations that "mitigate posterior collapse" | latent, rank r | VRRAE + DeepONet | engineering thermal problems | performance conditioning | **thermal / physics-operator** | design exploration + physical consistency | n/s | `n/s` |
| 27 | **takhanov2023jacobianrank** `2306.14194` | arXiv 2023 | Forces the **rank of the autoencoder Jacobian** ≤ k via a squared Ky-Fan k-antinorm penalty, so the range is a k-dimensional manifold by the Constant Rank Theorem | Jacobian rank k | AE + rank penalty | synthetic + real | — | — | vs. CAE+H | n/s | `n/s` |

**Reading.** Row 25 is the single most dangerous paper for our spectral-truncation framing:
it is a **VAE with a truncated SVD imposed on the latent space**, evaluated for **generation**
(not only reconstruction), and it explicitly claims a **reduction in posterior collapse**.
That is very close to "PCA-truncated latent + generative model". What it is *not*: it is not
latent **diffusion**, it does not truncate a *whitened* basis inside a diffusion sampler, it
reports no interior optimum in r, and it is evaluated on small image datasets — not on
engineering geometry. Rows 24/26 show the same group extending it. Our contribution must
therefore be stated **relative to VRRAE**, not as if the idea of truncating a latent basis
were new.

---

## 5. Posterior collapse and prior mismatch — the failure modes we differentiate from

| # | Paper | Venue · year | Exact contribution | Repr. / dim | Architecture | Data | Cond. | Physics | Validation / baselines | Compute | Code / data |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 28 | **lucas2019dontblame** `1911.02469` | NeurIPS 2019 | Linear-VAE ↔ pPCA correspondence explains collapse as local maxima of the marginal likelihood; ELBO adds no spurious maxima; exact VI recovers principal-component directions | k-dim latent | linear VAE | synthetic/analytic | — | — | predictive on high-capacity non-linear VAEs | — | `n/s` |
| 29 | **wang2021collapse** `2301.00537` | NeurIPS 2021 | Proves posterior collapses **iff** the latents are non-identifiable; proposes latent-identifiable VAEs via Brenier maps / input-convex NNs | k-dim latent | VAE + ICNN | synthetic + real | — | — | vs. existing collapse mitigations | n/s | `n/s` |
| 30 | **li2025phasetransition** `2510.01621` | Physica A (DOI 10.1016/j.physa.2025.131228), 2025 | Frames collapse as a **phase transition** with an explicit criterion: **collapse occurs when the decoder variance exceeds the largest eigenvalue of the data covariance** | k-dim latent | VAE (theory) | theory + experiments | — | — | critical-boundary / KL discontinuity | — | `n/s` |
| 31 | **hirn2026spectroscopy** `2605.22691` | arXiv 2026 | In linear-Gaussian VAEs, collapse **is latent feature selection**: importance of each coordinate is its reconstruction contribution, **given by the corresponding PCA eigenvalue**; β reveals a **ranked spectrum of collapse events** | k-dim latent | linear-Gaussian VAE | WorldClim | — | climate data | utility-threshold calibration; Landau scaling near collapse | n/s | `n/s` |
| 32 | **hirn2026effective** `2608.10599` | arXiv 2026 | Extends the above to **fully connected non-linear** VAEs: β acts as a **spectral cutoff** collapsing low-utility coordinates; ordering preserved over resolved ranks; effective-dimension curves show a head–tail trade-off | k-dim latent | non-linear VAE | WorldClim | — | climate data | onset thresholds vs. utilities | n/s | `n/s` |
| 33 | **li2026residualspectral** `2610.11257` | arXiv 2026 | Formulates **dimension-wise** posterior collapse as a fluctuation theory around partially collapsed states; the Hessian acts as a mass matrix; derives the exact mass spectrum; a direction reactivates when **decoder variance falls below the residual spectral upper edge** | per-direction latent | VAE | n/s | — | — | free-energy / stability analysis | n/s | `n/s` |
| 34 | **dai2019diagnosing** `1903.05789` | arXiv 2019 | Diagnoses VAE failure and proposes **two-stage** training with ex-post density estimation of the aggregate posterior | k-dim latent | VAE + GMM prior | image | — | — | vs. vanilla VAE | n/s | `n/s` |
| 35 | **tomczak2018vamp** `1705.07120` | AISTATS 2018 | **VampPrior**: a variational mixture of posteriors as an empirically optimal prior, closing part of the prior/aggregate-posterior gap | k-dim latent | VAE + mixture prior | MNIST/OMNIGLOT/CIFAR-10 | — | — | vs. standard Gaussian prior | n/s | `n/s` |
| 36 | **saha2024aggregate** `2311.07693` | ICPR 2024 | Reformulates the VAE objective to **match the aggregate posterior to the prior**; names the twin failures as **pockets/holes** in the latent distribution and posterior collapse | k-dim latent | VAE + KDE aggregate posterior | n/s | — | — | vs. VAE/WAE variants | n/s | `n/s` |
| 37 | **xu2019learningprior** `1905.13452` | arXiv 2019 | Proves the **necessity** of learning the prior when the aggregated posterior fails to match a unit Gaussian, and analyses why that happens | k-dim latent | VAE + RealNVP prior | n/s | — | — | test NLL with a single latent variable | n/s | `n/s` |
| 38 | **hao2023cvae** `2306.02565` | arXiv 2023 | Attributes low sample quality to the **"holes in the prior"** and solves the VAE as entropic optimal transport between prior and data | k-dim latent | C-VAE | synthetic + real | — | — | vs. VAE, WAE, InfoVAE | n/s | `n/s` |
| 39 | **zhang2022densitygap** `2211.00321` | arXiv 2022 | Identifies an explicit **trade-off between posterior collapse and the hole problem** (aggregate-posterior/prior mismatch) | k-dim latent | VAE + density-gap reg. | NLP | — | — | vs. collapse mitigations | n/s | `n/s` |
| 40 | **he2019lagging** `1901.05534` | ICLR 2019 | Collapse traced to the inference network lagging the decoder; fixes it by lagging inference updates | k-dim latent | VAE | text | — | — | vs. KL annealing / free bits | n/s | `n/s` |
| 41 | **dai2019usual** `1912.10702` | arXiv 2019 | Reassigns blame for collapse: it is **partly bad local minima of the autoencoder loss surface**, not only KL over-regularisation | k-dim latent | VAE | n/s | — | — | analysis vs. KL-blame narrative | n/s | `n/s` |
| 42 | **fu2019cyclical** `1903.10145` | ICML 2019 | Cyclical β annealing; shows KL vanishing is caused by the absence of good latent codes early in training | k-dim latent | VAE + autoregressive decoder | text | — | — | vs. monotonic annealing | n/s | `n/s` |
| 43 | **alemi2018fixing** `1711.00464` | ICLR 2018 | Free-bits / minimum-KL objective; separates rate from distortion and shows the ELBO's implicit rate constraint drives collapse | k-dim latent | VAE | image/text | — | — | rate–distortion analysis | n/s | `n/s` |

**Key structural point for our paper.** Rows 30–33 all converge on a **spectral criterion for
per-direction collapse** (decoder variance vs. an eigenvalue of the data/residual spectrum).
Our Γ = d̂_M / d̂_eff(q_φ) is a *global* ratio of the same ingredients. That is a genuinely
different quantity, but it is not conceptually novel in kind — it is a coarsening of a
per-direction criterion that four recent papers already own. This is the strongest argument
for framing (a) *diagnostic* only if we can show the global ratio predicts something the
per-direction spectrum does not.

---

## 6. 3D shape and CAD generation — the model class we are compared against

| # | Paper | Venue · year | Exact contribution | Repr. / dim | Architecture | Data | Cond. | Physics | Validation / baselines | Compute | Code / data |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 44 | **wu2021deepcad** `2105.09492` | ICCV 2021 (DOI 10.1109/ICCV48922.2021.00670, pp. 6752–6762) | "First 3D generative model for a drastically different shape representation" — a shape as a **sequence of CAD operations**; Transformer treating CAD ops as a language | CAD operation sequence | Transformer | **178,238 models** + construction sequences (publicly released) | unconditional | none | shape autoencoding + random shape generation | n/s | **yes** (dataset public) |
| 45 | **xu2022skexgen** `2207.04632` | ICML 2022 | Autoregressive generation of CAD construction sequences with **disentangled codebooks** (topology / geometry / extrusion) | CAD sequence | autoregressive + codebooks | `n/s` | — | none | vs. DeepCAD-class baselines | n/s | `n/s` |
| 46 | **liu2023meshdiffusion** `2303.08133` | ICLR 2023 (Spotlight) | Diffusion trained on a **direct mesh parameterisation via deformable tetrahedral grids**, exploiting the graph structure of meshes | deformable tetrahedral grid | diffusion | `n/s` | — | none | "multiple generative tasks"; argues prior mesh methods need sub-optimal post-processing | n/s | **yes** (stated) |
| 47 | **alliegro2023polydiff** `2312.11417` | arXiv 2023 | First diffusion model operating **natively on the polygonal mesh data structure**; treats meshes as **quantised triangle soups** corrupted with **categorical** noise; transformer denoiser | mesh (vertices + categorical faces) | discrete (categorical) diffusion, transformer denoiser | `n/s` | — | none | realistic and diverse mesh generation | n/s | `n/s` |
| 48 | **chou2023diffsdf** `2211.13757` | arXiv 2022 | Conditional generative modelling of **signed distance functions**; diffusion over an SDF field with a conditioning branch | SDF field | diffusion + auto-decoder | ShapeNet-class | **yes** (partial observation / class) | none | conditional generation & completion | n/s | **yes** (stated) |
| 49 | **li2023diffsdftext** `2212.03293` | CVPR 2023 | **Different paper, same name**: text-to-shape via **voxelised** diffusion (Voxelized Diffusion / VxD). Generates voxel/SDF grids from text | voxelised SDF grid | diffusion | text-shape pairs | **text** | none | vs. text-to-shape baselines | n/s | **yes** — project page |
| 50 | **zeng2022lion** `2210.06978` | NeurIPS 2022 | **Latent point diffusion**: a **VAE with a hierarchical latent** — a global shape latent plus a point-structured latent — with two hierarchical DDMs trained in those latent spaces | hierarchical latent (global + point-structured) | VAE + 2 hierarchical DDMs | ShapeNet | conditional synthesis + interpolation | none | beats DDMs operating directly on point clouds | n/s | **yes** (stated) |
| 51 | **zhang2023vecset** `2301.11445` | SIGGRAPH 2023 | **3DShape2VecSet**: encodes neural fields on a **set of latent vectors** with RBF-style + cross/self-attention, designed for transformer diffusion | vecset latent | transformer + diffusion | `n/s` | unconditioned + class-conditional | none | improved encoding and generative modelling | n/s | **yes** (stated) |
| 52 | **cheng2023sdfusion** `2212.04493` | CVPR 2023 | Encoder–decoder compressing shapes to a **compact latent**, with a diffusion model learned on it; task-specific encoders + dropout + cross-attention for multimodal control | compact latent | AE + latent diffusion | `n/s` | **image, text, partial shape**, strength-adjustable | none | outperforms prior work on completion, image-based reconstruction, text-to-3D | n/s | **yes** — project page |
| 53 | **xiong2025octfusion** `2408.14732` | CGF (SGP) 2025 | **Octree-based latent**: an octree VAE plus a **unified multi-scale U-Net** sharing weights across octree levels (avoids cascaded diffusion); arbitrary-resolution meshes that are continuous and manifold | octree latent | octree VAE + multi-scale U-Net diffusion | ShapeNet | — | none | **2.5 s per shape on a single RTX 4090**; manifold/continuous mesh extraction | **single RTX 4090** | `n/s` |
| 54 | **mo2023dit3d** `2307.01831` | arXiv 2023 | Plain **Diffusion Transformer denoising directly on voxelised point clouds** (no latent compression), with 3D positional/patch embeddings and a masked variant to cut attention cost | **voxelised point cloud (dense)** | DiT | ShapeNet (stated) | class | none | vs. U-Net-based 3D diffusion; scalability | n/s | **yes** — project page |
| 55 | **zhou2021pvd** `2104.03670` | NeurIPS 2021 | **Point-Voxel Diffusion**: unified probabilistic formulation for unconditional generation + multimodal completion on a hybrid point–voxel representation | hybrid point–voxel | diffusion | ShapeNet | **yes** (partial) | none | generation + completion | n/s | **yes** (stated) |
| 56 | **zheng2023lasdiffusion** `2305.04461` | SIGGRAPH 2023 (TOG 42(4)) | Two-stage diffusion: **occupancy** diffusion at low resolution to approximate the shape shell, then **SDF** diffusion **inside the occupied voxels**; driven by a **2D sketch** | low-res occupancy grid → high-res SDF | two-stage diffusion | `n/s` | **2D sketch image** | none | controllable local geometry editing | n/s | `n/s` |
| 57 | **xu2024brepgen** `2401.15563` | arXiv 2024 | Generates **B-rep directly** as a **structured latent geometry** in a hierarchical tree: root = CAD solid, then face/edge/vertex child nodes carrying bounding boxes + local-geometry latent codes; topology encoded **implicitly by node duplication** | B-rep hierarchical tree | diffusion on structured latent | `n/s` | — | none | B-rep generation validity | n/s | `n/s` |
| 58 | **liu2025hola** `2504.14257` | arXiv 2025 | **Holistic latent** unifying continuous geometry and discrete B-rep topology, turning topology learning into geometric reconstruction | B-rep, unified latent | diffusion | `n/s` | — | none | B-rep generation validity | n/s | `n/s` |
| 59 | **liu2026hidigen** `2604.02847` | arXiv 2026 | Hierarchical diffusion for B-rep with **explicit topological constraints** as a scaffold (face–edge incidence first) | B-rep | hierarchical diffusion | `n/s` | — | none | B-rep validity | n/s | `n/s` |
| 60 | **zhang2025brdf** `2511.14870` | arXiv 2025 | **B-Rep Distance Functions**: encodes B-rep as per-face UDFs; Marching-Cubes-like conversion that "never fails"; multi-branch latent diffusion | volumetric DF | multi-branch latent diffusion | `n/s` | — | none | watertight conversion + generation | n/s | `n/s` |
| 61 | **huang2024partaware** `2405.00998` | arXiv 2024 | **Latent 3D diffusion of neural voxel fields** with a **part-aware decoder** integrating part codes; latent 3D diffusion enables markedly higher resolution | neural voxel field latent | latent 3D diffusion + part-aware decoder | **4 data classes** | **part codes** | none | comparisons with SOTA on 4 classes | n/s | `n/s` |
| 62 | **liu2026superquadrics** `2606.08957` | arXiv 2026 | Moves diffusion from dense geometry to a **small set of superquadrics** — ~7 KB of parameters (pose, size, shape) per shape — arguing dense voxel/SDF/mesh/point diffusion is compute- and memory-bound and hard to scale | superquadric params (~7 KB) | diffusion | `n/s` | — | none | vs. high-cardinality diffusion representations | n/s | `n/s` |
| 63 | **wu2016dgan** `1610.07584` | NeurIPS 2016 | **3D-GAN**: volumetric-convolution GAN establishing a mapping from a **low-dimensional probabilistic space** to 3D objects, so shapes can be sampled without a reference image or CAD model | volumetric (voxel) | GAN (volumetric CNN) | `n/s` (abstract states no dataset) | — | none | qualitative generation + unsupervised 3D recognition | n/s | `n/s` |
| 64 | **yang2019pointflow** `1906.12320` | ICCV 2019 | Point-cloud generation as a **distribution of distributions** (shape-level then point-level), each learned with a **continuous normalizing flow**; invertibility gives exact likelihood in a variational framework | point cloud | CNF | `n/s` | class-conditional | none | SOTA point-cloud generation at the time | n/s | **yes** — `github.com/stevenygd/PointFlow` |
| 65 | **achlioptas2018pointcloud** `1707.02392` | ICML 2018 | Point-cloud AE + systematic study of GANs (raw and latent-space) and **GMMs**; introduces **fidelity and diversity measures based on matchings between sets of point clouds** — the ancestor of COV/MMD | point cloud | AE / GAN / GMM | `n/s` | class | none | finds GMMs in the AE latent space best overall | n/s | `n/s` |
| 66 | **pu2025memorization3d** `2512.23628` | arXiv 2025 | Empirical framework quantifying **memorization in 3D generative models**; finds it peaks at moderate guidance and rises with data diversity / finer conditioning; mitigated by longer VecSets and rotation augmentation | vecset | latent diffusion | `n/s` | **yes** | none | memorization metrics vs. existing methods | n/s | **yes** — `github.com/zlab-princeton/3d_mem` |

**What this block tells us.** The standard 3D-generation metric suite is **1-NNA / COV / MMD
/ JSD**. Its lineage begins with the set-matching fidelity/diversity measures of row 65, and
the named 1-NNA/COV/MMD/JSD protocol is conventionally attributed to row 64 (PointFlow) in the
literature — **but neither abstract states the acronyms, so the attribution is not verified
here** and must be checked against the papers' method sections before being written as fact.
Two things *are* verified: row 54 does mention COV, and row 47 mentions JSD, confirming the
suite is in active use. None of the verified 3D papers reports the
**reconstruction-vs-generation discrepancy** as a measured object. Row 66 is the closest
existing study of *population-level failure* in 3D generation, and it is about **memorization,
not collapse-to-constant**. That is the space our experiment occupies.

---

## 7. Aircraft / UAV generative design — our corpus and our closest engineering neighbours

| # | Paper | Venue · year | Exact contribution | Repr. / dim | Architecture | Data | Cond. | Physics | Validation / baselines | Compute | Code / data |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 67 | **cobb2023aircraftverse** `2306.05562` | **NeurIPS 2023** (DOI 10.52202/075280-1928, pp. 44524–44543) | **Our corpus.** 27,714 battery-powered aerial-vehicle designs, each with a symbolic design tree, STEP, STL, point cloud, and high-fidelity physics evaluations (max flight distance, hover time); plus baseline surrogate models | tree + STEP/STL + point cloud | surrogate baselines | **27,714 designs**, 12.3 GB | — | **multi-physics**: structures, CFD drag/lift, battery, flight dynamics | surrogate baselines across modalities | n/s | **yes** — `github.com/SRI-CSL/AircraftVerse`, Zenodo `10.5281/zenodo.6525446` |
| 68 | **samplawski2025agent** `2504.08981` | arXiv 2025 | **AGENT**: CodeT5+ (220 M params) over AircraftVerse JSON design trees; generates designs conditioned on hover time / max speed and acts as a physics surrogate | design tree (textual JSON) | LLM (CodeT5+) | AircraftVerse | **flight-dynamics properties** | **surrogate of AircraftVerse physics** | demonstrates conditional generation, single-GPU | **single GPU, 220 M params** | `n/s` |
| 69 | **aebersold2025glue** `2512.19469` | arXiv 2025 | **GLUE**: coordinates frozen pre-trained sub-generators to produce whole-system designs that are feasible, diverse and high-performing; requires differentiable, smooth latent→output maps | system-level | composition of frozen generators | pre-generated system designs | — | system-level couplings | data-driven vs. (second) approach benchmarked | n/s | `n/s` |
| 70 | **yang2026airfoilgen** `2605.20303` | arXiv 2026 | **"valid-by-construction"** + performance-aware **latent diffusion** for airfoils; argues existing generative approaches yield invalid geometries and poor performance control | airfoil geometry | latent diffusion | `n/s` | **aerodynamic performance** | aerodynamic (surrogate) | geometric validity + performance control | n/s | `n/s` |
| 71 | **wei2026diffgeo** `2609.00812` | **AIAA Journal 2026** (DOI 10.2514/1.J066320) | **DiffGeo**: latent-space diffusion for aerodynamic design-space exploration under **extreme data scarcity**; learned latent shape parameterisation + diffusion sampler | learned latent shape | VAE + diffusion | 2D airfoil benchmark + 3D cases | — | **aerodynamic** | vs. **GAN and VAE baselines** on quality, diversity, constraint adherence | n/s | `n/s` |
| 72 | **geng2026airfoil** `2601.16228` | **AIAA Journal 2026** (DOI 10.2514/1.J066962) | Compares diffusion on three airfoil encodings — **principal-component weights, ordered x–y coordinates, and 2D SDF** — and finds direct coordinate/SDF encoding beats PCA weights | PCA weights / x–y / SDF | diffusion | airfoil datasets | **aerodynamic** | aerodynamic | systematic encoding comparison | n/s | `n/s` |
| 73 | **chen2025adjointmanifold** `2507.23443` | arXiv 2025 | Trains a diffusion model on existing designs to learn a **smooth manifold of aerodynamically viable shapes**, imposed as an **equality constraint** in adjoint shape optimisation; backpropagates adjoint gradients through the diffusion model to its latent space | shape params → diffusion latent | diffusion + adjoint | existing designs | **objective gradients** | **full adjoint CFD** | adjoint gradients vs. conventional parameterisation | n/s | `n/s` |
| 74 | **graves2024airfoildiffusion** `2408.15898` | arXiv 2024 | Conditional diffusion generating airfoils from random vectors, conditionable on **lift/drag or geometric criteria** | airfoil | diffusion | pre-existing airfoils | **aerodynamic + geometric** | aerodynamic (surrogate) | conditional generation quality | n/s | `n/s` |
| 75 | **zhang2025funcgenfoil** `2502.10712` | arXiv 2025 | Airfoil generation/editing **in function space** (arbitrary resolution, smooth) instead of fixed point sets or Bézier parameters | function curve | function-space generative model | `n/s` | — | aerodynamic context | resolution adaptability | n/s | `n/s` |
| 76 | **chen2021ffdgan** `2101.02744` | arXiv 2021 | **FFD-GAN**: deep generative parameterisation of **3D** aerodynamic/hydrodynamic shapes (wings, blades, hulls) for shape optimisation | FFD control parameters | GAN | `n/s` | — | aerodynamic context | parameterisation compactness for optimisation | n/s | `n/s` |
| 77 | **diniz2025optiwing3d** `2512.12867` | arXiv 2025 | First public dataset of **shape-optimised 3D wings**: 1,552 simulations → **776 wing designs** from distinct extruded airfoils, with paired 2D counterparts | 3D wing geometry | dataset | **776 designs / 1,552 sims** | — | **high-fidelity aerodynamic optimisation** | benchmark for inverse design + design diversity | n/s | **yes** (public dataset) |
| 78 | **fazliani2026shapebench** `2605.20763` | arXiv 2026 | **ShapeBench**: open ASO benchmark, unified API, **103 tasks across 8 shape categories**, validated surrogate per task plus optional high-fidelity CFD verification for **fidelity-gap analysis**; matched-budget baselines | varied | benchmark | 103 tasks | — | **CFD + surrogates** | matched-budget SOTA baselines; fidelity-gap protocol | n/s | **yes** (open source) |
| 79 | **francés2026transonic** `2604.11263` | arXiv 2026 | Conditional DDPM for **NASA CRM wing surface pressure** vs. Mach, AoA and four control-surface deflections; uses a **principal-component representation as a non-truncated, reversible** reparameterisation | CRM surface, PCA (non-truncated) | conditional DDPM | NASA CRM cases | **flight condition + control deflections** | **transonic CFD data** | pressure-field accuracy | n/s | `n/s` |
| 80 | **ashton2026hiftaeroml** `2605.19565` | arXiv 2026 | **HiLiftAeroML**: first open high-fidelity CFD dataset for high-lift aerodynamics — **1,800 simulations, 180 CRM-HL variants, 10 AoA**, wall-modelled LES on **300–500 M cell** grids | volume/surface fields | dataset | **1,800 sims** | AoA sweep | **WMLES CFD, wind-tunnel validated** | agreement with wind-tunnel loads and section pressures | very large (300–500 M cells/case) | **yes** (open dataset) |
| 81 | **deng2025cfgddpm** `2503.07056` | arXiv 2025 | Airfoil **inverse design** with classifier-free-guided DDPM; argues GAN-based inverse design lacks precision and cannot expose performance coupling | airfoil | CFG-DDPM | `n/s` | **performance targets** | aerodynamic | vs. GAN inverse design | n/s | `n/s` |
| 82 | **yu2026cegan** `2610.35963` | arXiv 2026 | Condition-Enhanced GAN for commercial-aircraft aerodynamic configuration, with a **geometry feasibility penalty + aerodynamic performance penalty** and output filtering | aircraft configuration | GAN | `n/s` | **target performance** | aerodynamic surrogates | constraint violation + performance deviation | n/s | `n/s` |
| 83 | **wang2026tabpfn** `2602.02735` | arXiv 2026 | Zero-shot **parametric engineering design** generation with TabPFN: conditional generation from a few reference samples, no task-specific training | parametric design table | TabPFN (prior-fitted) | few-shot reference sets | **performance indicators** | none | vs. trained generative models on data efficiency | small (no training) | `n/s` |

**Two facts our paper must confront here.** (i) Row 70 already uses the phrase
**"valid-by-construction"** for exactly the property our grammar generator is supposed to
uniquely provide — so the *feasibility-by-construction* argument is not ours to claim as
novel; what can be new is the **matched-budget comparison against a learned latent model on
the same corpus**, which none of these do. (ii) Row 71 is an AIAA Journal paper doing
**latent diffusion vs. GAN and VAE baselines for aerodynamic design under data scarcity** —
that is the closest published *setting* to ours, and it must be cited as such.

**Licence caveat (must be handled in the paper).** AircraftVerse's arXiv abstract (row 67)
states it is released under **CC BY-SA**, while the Zenodo record `10.5281/zenodo.6525446`
rights field states **CC BY 4.0**. These are different licences with different obligations.
The paper must say which artefact it is quoting, or obtain clarification from the authors.
Also note: AircraftVerse distributes **STEP/STL/point clouds — not voxels**. Our 96³ binary
occupancy grids are our own rasterisation, so "matched training data" must be described as
*matched corpus provenance*, not matched representation.

---

## 8. Evaluating generative design models — and why IoU is the wrong novelty metric

| # | Paper | Venue · year | Exact contribution | Repr. | Architecture | Data | Cond. | Physics | Validation / baselines | Compute | Code / data |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 84 | **regenwetter2023beyond** (DOI 10.1016/j.cad.2023.103609) | **Computer-Aided Design 165:103609, 2023** | Review + practical guide: **"classic" likelihood/statistical metrics seldom translate to design problems** but see frequent use for lack of alternatives; curates design-specific metrics (constraint satisfaction, functional performance, **novelty**, conditioning) | — | — | 2D examples + bicycle frame + structural topology | — | structural topology | 4 DGMs across the metric suite | n/s | **yes** — `decode.mit.edu/projects/metrics/` |
| 85 | **regenwetter2022dtai** `2205.03005` | arXiv 2022 | **DTAI**: differentiable, tunable metric scoring a design's achievement of minimum performance targets; usable directly as a training loss | parametric design | GAN (PaDGAN) | FRAMED bicycle frame | **performance targets** | structural | comprehensive feasibility/diversity/target metrics | n/s | `n/s` |
| 86 | **regenwetter2022goalfeas** `2206.07170` | arXiv 2022 | DGM optimising performance + feasibility + diversity + target achievement jointly, benchmarked on **eight** design metrics | parametric | DGM | bicycle frame | **targets** | structural | 8 metrics, outperforms in 6/8 | n/s | `n/s` |

**Direct consequence for our paper.** Row 84 is the citation that legitimises our critique of
IoU-threshold novelty ("91.5% of pairs with IoU ≤ 0.98") as a *statistical-similarity*
metric that does not measure design novelty. We should cite it rather than invent the
critique ourselves.

---

## 9. Quality-diversity and illumination — the baseline family we must beat fairly

| # | Paper | Venue · year | Exact contribution | Repr. | Architecture | Data | Cond. | Physics | Validation / baselines | Compute | Code / data |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 87 | **mouret2015mapelites** `1504.04909` | arXiv 2015 | **MAP-Elites**: illuminates a search space by archiving the best solution per behavioural cell instead of returning one optimum | genotype | evolutionary archive | — | — | — | holistic distribution of high performers | n/s | `n/s` |
| 88 | **gaier2018sail** `1806.05865` | arXiv 2018 | **SAIL**: surrogate-assisted illumination, making MAP-Elites data-efficient enough for expensive design objectives | genotype | surrogate + illumination | — | — | design objectives | vs. MAP-Elites sample cost | n/s | `n/s` |
| 89 | **fontaine2020mario** `2007.05674` | arXiv 2020 | MAP-Elites **inside a GAN latent space**, with a differentiable "maturity" objective — latent-space illumination | GAN latent | GAN + MAP-Elites | game levels | **designer-specified dimensions** | none | vs. random latent sampling | n/s | `n/s` |
| 90 | **sarkar2021qdvae** `2102.12463` | arXiv 2021 | MAP-Elites **in a VAE latent space** for level generation and blending | VAE latent | VAE + MAP-Elites | game levels | — | none | vs. VAE sampling alone | n/s | `n/s` |

**Relevance.** Rows 89–90 are the precedent for "search the latent space rather than sample
it". If our latent model's *samples* collapse but its *latent space* is still navigable, that
is an important and publishable distinction — and these papers are the reason we must
measure it explicitly rather than assume sampling and search fail together.

---

## 10. Model collapse under recursive / synthetic training — the analogy we must not overdraw

| # | Paper | Venue · year | Exact contribution | Repr. | Architecture | Data | Cond. | Physics | Validation / baselines | Compute | Code / data |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 91 | **shumailov2023curse** `2305.17493` | arXiv 2023 | "The Curse of Recursion: Training on Generated Data Makes Models Forget" — model collapse from recursive training on own output | — | — | — | — | — | — | — | `n/s` |
| 92 | **shumailov2024nature** (DOI 10.1038/s41586-024-07566-y) | **Nature 631:755–759, 2024** | The peer-reviewed version, retitled **"AI models collapse when trained on recursively generated data"** | — | — | — | — | — | — | — | `n/s` |
| 93 | **gerstgrasser2024inevitable** `2404.01413` | arXiv 2024 | Argues collapse is **not inevitable** if real and synthetic data are *accumulated* rather than replaced | — | — | — | — | — | — | — | `n/s` |
| 94 | **seddik2024howbad** `2404.05090` | arXiv 2024 | Statistical model showing recursive training **erases distribution tails** | — | — | — | — | — | — | — | `n/s` |
| 95 | **suresh2024rate** `2412.17646` | arXiv 2024 | Quantifies the **rate** of collapse under maximum likelihood for well-studied families | — | — | — | — | — | — | — | `n/s` |
| 96 | **xu2025probabilistic** `2505.13947` | arXiv 2025 | Collapse as a **random walk** of the model estimate; conditions for occurrence and mitigation | — | — | — | — | — | — | — | `n/s` |
| 97 | **carlini2023extracting** `2301.13188` | arXiv 2023 | Diffusion models **memorize and emit** training images; >1000 examples extracted from SOTA models | image | diffusion | — | — | — | generate-and-filter pipeline | n/s | `n/s` |

**Why the analogy is weak and must be flagged.** Model collapse (rows 91–96) is a property of
**recursive training on synthetic data**. Our phenomenon is **single-generation free-running
sampling collapse** — no recursion, no synthetic retraining. Rows 91–96 are useful for
vocabulary ("tails disappear", "capacity to vary diminishes") but citing them as *the
mechanism* would be a category error. Row 97 (memorization) is the closer cousin, and row 66
is the closest 3D-specific evidence.

---

## 11. CFD / LBM verification and validation — the fidelity floor for any physics claim

| # | Paper | Venue · year | Exact contribution | Repr. | Architecture | Data | Cond. | Physics | Validation / baselines | Compute | Code / data |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 98 | **rak2023naca0012lbm** `2302.04951` | arXiv 2023 | NACA0012 at **Re = 191,000**, **LBM-LES with cumulant collision and the D3Q27 velocity set** + generalised wall function; validated against **wind-tunnel** Cp at AoA 2–8°; mesh-independence study; **max RMSE 0.105 (upper) / 0.089 (lower)** | — | D3Q27 cumulant LBM-LES | experiment + CFD | AoA sweep | **aerodynamics** | **experimental Cp validation**, mesh independence, RMSE | HPC/GPU | `n/s` |
| 99 | **yahia2021cuboidd3q27** `2107.14774` | arXiv 2021 | **D3Q27 central-moment LBM on a cuboid grid** with aspect-ratio corrections removing grid-anisotropy and non-Galilean errors; validated on benchmark flows | — | D3Q27 central moments | benchmarks | — | fluid | validated vs. benchmark flows; stability gains | n/s | `n/s` |
| 100 | **sawaf2026curvilinear** `2610.36971` | arXiv 2026 | **Curvilinear D3Q27 cumulant LBM** with local metric-Gaussian equilibrium; validated on warped-cube cases, Taylor–Green vortex, ABC flow, Poiseuille, peristaltic pumping and FSI | — | D3Q27 cumulant | analytic benchmarks | — | fluid / FSI | **viscous decay, freestream preservation, mass/momentum to round-off** | n/s | `n/s` |
| 101 | **zhang2015mrt3d** `1503.03337` | Comput. Math. Appl. 69(9):997–1019, 2015 | 14- and 18-velocity **MRT** 3D LBM models; Chapman–Enskog recovery of 3D incompressible NS; validated on Poiseuille, pulsatile flow and **3D lid-driven cavity** | — | MRT LBM | analytic + cavity benchmark | — | fluid | Poiseuille / pulsatile / 3D cavity | n/s | `n/s` |
| 102 | **diilio2018naca0012** `2006.10487` | Comput. Fluids 166:200–208, 2018 | Hybrid LBM (LBM + unstructured finite volume) for NACA0012 at **Re = 10³–10⁴**; **convergence study** to estimate overall accuracy; grid refinement | — | hybrid LBM | CFD | AoA sweep | **low-Re aerodynamics** | convergence study, grid refinement | n/s | `n/s` |

**What our paper may and may not claim.** Row 98 is the standard our LBM cross-check would
have to meet to be called *validated*: a D3Q27 cumulant solver compared against measured Cp
with a stated RMSE and a mesh-independence study. Our programme explicitly states its
physics layer is a **reduced-order proxy plus an internal LBM cross-check, not converged
CFD** — so these four papers define the gap we must *declare*, not close. Rows 99–102 give
the exact benchmark cases (3D lid-driven cavity, Taylor–Green vortex, Poiseuille) that a
credible D3Q27 sanity check should reproduce.

---

## 12. Gaps found — topics where I could NOT verify a source

These are recorded as gaps rather than filled with plausible-sounding inventions.

| Topic | Status | Consequence |
|---|---|---|
| **Reference-area conventions in aerodynamic coefficient reporting** | **No verified source.** arXiv query `abs:"reference area" AND abs:"aerodynamic coefficients"` returned **0 hits**; `abs:"drag coefficient" AND abs:"frontal area"` returned only unrelated urban/wind-wave drag papers. | The paper's convention statement (e.g. frontal area vs. rotor-disc area vs. wetted area for a multirotor) must be sourced from a standards document or textbook verified independently. **Do not cite a convention authority from this file.** |
| **Voxel-IoU explicitly critiqued as a novelty metric** | **No direct paper found.** The critique is *implied* by `regenwetter2023beyond` (row 84) and by the set-matching fidelity/diversity metrics (rows 64–65), but no paper argues "voxel IoU is a bad novelty metric" as such. | We may say "IoU-threshold novelty is a statistical-similarity proxy that the design-metrics literature argues does not capture design novelty [row 84]" — we may **not** claim a paper already made that exact critique. |
| **Provenance of the 1-NNA / COV / MMD / JSD protocol** | **Not verified.** Neither `1707.02392` nor `1906.12320` states these acronyms in its abstract. | Do not write "the metric suite was introduced by [X]" until checked against the method sections of rows 64–65. |
| **Levina–Bickel MLE (NeurIPS 2004)** | **Not verified as such.** Title search returned only `1904.06151` (GeoMLE), which is a *polynomial correction to* the standard MLE estimator and is now included as row 7b. The 2004 original itself was not retrieved. | Cite Levina–Bickel only after verifying against the NeurIPS 2004 proceedings; cite GeoMLE via row 7b for the correction result. Both are absent from `verified_refs.bib` except GeoMLE. |
| **DPW (Drag Prediction Workshop) canonical reference** | **Not verified.** My NASA-CRM query surfaced CRM *simulation* papers (rows 79–80) but no DPW organisers' report. | Cite CRM via rows 79–80 (verified) or verify DPW separately. |
| **"Latent truncation of a whitened basis before latent diffusion", with an interior optimum in r** | **No hits.** `abs:"truncated" AND abs:"latent" AND abs:"diffusion" AND abs:"principal"` → **0**; `all:"PCA" AND all:"latent" AND all:"diffusion" AND all:"truncation"` → **0**; `abs:"whiten" AND abs:"3D shape"` → **0**; `abs:"PCA" AND abs:"latent" AND abs:"3D shape generation"` → **0**. | This is the empirical basis for our novelty claim. Absence of arXiv hits is **not** proof of absence — see `NOVELTY_VERDICT.md` §4 for the confidence calibration. |

---

## 13. One-line summary of the competitive landscape

The **mechanism** (latent spectrum / decoder sensitivity governs whether sampling works) is
already published, in image and video domains, by `jeong2026rbldc` / `liu2025spectralbiasing`
/ `li2026varianceexp`. The **measurement** (ID recovered from a generative model matches true
DOF) is already published by `rogel2026intrinsicgeom` / `stanczuk2022dimension` /
`achilli2024losingdim`. The **truncated-latent-basis generative model** is already published
by `mounayer2025vrrae`. What is *not* published is the conjunction: a **voxel-occupancy
engineering-geometry** VAE where reconstruction and generation are separated by a measured
latent-spectrum statistic, with a **matched-sampler ablation** isolating the prior, and a
**matched-budget learned-vs-procedural** comparison. See `NOVELTY_VERDICT.md`.