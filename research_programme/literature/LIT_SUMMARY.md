# LIT SUMMARY — ten facts, three threats, five load-bearing citations

**Scope:** 135 verified references (`verified_refs.bib`, 133 arXiv + 2 Crossref, all read back
from API responses); 103 papers in `PRIOR_ART_MATRIX.md`. Nothing inferred from titles.

---

## The 10 facts this paper must cite

1. **Reconstruction quality does not predict generation quality; latent geometry does.**
   `2606.03578` ("better reconstruction quality … does not necessarily translate into better
   generation quality", VIV the best predictor); `2605.07915` (latent-manifold properties "more
   consistent with downstream generation quality than reconstruction fidelity"); `2603.21085`
   (perturbation robustness governs quality). **Our Claim 3 is this proposition.**

2. **Dimensional collapse is a described phenomenology matching ours.** `2410.08727`: models
   "experience a smooth collapse where their capacity to vary across independent directions
   diminishes … leading to near point-wise replication", measured via the score field. Our
   near-constant, near-duplicate outputs are their observation under a different driver
   (prior/decoder mismatch, not data scarcity).

3. **The per-direction spectral criterion for latent death is published four times.**
   `2510.01621` (collapse when decoder variance exceeds the largest data-covariance
   eigenvalue); `2605.22691` (a coordinate's importance "is given by the corresponding PCA
   eigenvalue"); `2608.10599` (β as spectral cutoff); `2610.11257` (reactivation when decoder
   variance falls below the residual spectral upper edge). Γ merely *aggregates* an already-owned
   per-direction criterion.

4. **Whitening equalises SNR across directions despite unequal decoder sensitivity.**
   `2611.13955` states this verbatim, then solves the optimal allocation exactly (unique
   optimum, power law in sensitivity, Jacobian estimates). **Closest published statement of our
   mechanism**; our `gain_i = σ_i‖J v_i‖` is a heuristic cousin.

5. **Biased (low-rank) latent spectra beat uniform ones.** `2512.05394`: a "channel-wise
   eigenspectrum dominated by a few modes" is one of two properties "essential for diffusion
   training" (3× faster convergence, +10% reward). Whitening makes a spectrum uniform, so the
   qualitative half of our prediction is published.

6. **Truncating a latent basis before generation is a method with code.** `2505.09458` (VRRAE:
   truncated SVD latent + KL; "better generators than VAEs", "reduces the possibility of
   posterior collapse"; `github.com/JadM133/RRAEs`), plus `2405.13980` (rank bottleneck) and
   `2509.08515` (same method, engineering thermal design).

7. **Intrinsic dimension is recoverable from a trained model and controls diffusion theory.**
   `2212.12611` (ID from the score's normal bundle); `2606.26408` (recovered ID matches
   *analytical* DOF on UR5/Franka — the only ground-truth validation found); `2605.30153`,
   `2603.20645`, `2410.09046` (complexity scales with ID, not ambient dimension).

8. **Participation ratio is biased at small sample size; ID estimators may not track true ID.**
   `2509.26560` shows it "is highly biased with small sample sizes" and gives a bias-corrected
   estimator; `2604.20276` argues common estimators "are not tracking the true underlying ID".
   **Γ uses it on 2,313 samples — a measurement hazard, not a caveat.**

9. **The prior/aggregate-posterior gap is named and well studied.** `2311.07693`
   ("pockets/holes in the latent distribution … and/or posterior collapse"); `2306.02565`
   ("holes in the prior"); `1905.13452` (proves the *necessity* of learning the prior);
   `1705.07120` (VampPrior); `1903.05789` (two-stage, ex-post density estimation).

10. **Statistical-similarity metrics do not measure design novelty; feasibility-by-construction
    is taken.** `10.1016/j.cad.2023.103609` ("classic" metrics "seldom translate well to design
    problems") legitimises our IoU critique; `2605.20303` already uses "valid-by-construction"
    for airfoil latent diffusion. Also: AircraftVerse (`2306.05562`, NeurIPS 2023, DOI
    10.52202/075280-1928) ships **STEP/STL/point clouds, not voxels** — our 96³ grids are our
    own rasterisation, so "matched data" means matched *provenance*. Its licence is
    **inconsistent**: arXiv abstract says CC BY-SA, Zenodo 6525446 says CC BY 4.0.

---

## The 3 strongest threats to our novelty

**1 — the mechanism is published in our own words.** `2611.13955` already asserts that after
whitening diffusion corrupts every direction at equal SNR "despite unequal decoder
sensitivities", and derives the optimal allocation from decoder sensitivity. Our
"gain below decoder resolution" criterion reads as the same idea with less theory.
*Mitigation:* cite it as the basis; claim only the 3D instantiation and truncation curve.

**2 — Claim 3 is the accepted 2026 position in tokenizer design.** `2606.03578`, `2605.07915`
and `2603.21085` already state it; framing Γ as a discovery reads as unaware of the field.
*Mitigation:* reposition Γ as descriptive, and lead with the **oracle-Gaussian control**, which
no verified paper runs.

**3 — the recipe exists with code, and a competing paper prescribes the opposite.**
`2505.09458` truncates the latent basis and reports better generation plus less collapse, while
`2603.21085` argues latents are *too compact* and **expands** variance. Our "whitening is
harmful" story contradicts a CVPR 2026 paper unless stated narrowly: variance in **low-gain**
directions is wasted, in **high-gain** directions necessary.
*Mitigation:* phrase the hypothesis per-direction from the outset.

---

## The 5 citations that most strengthen the argument

1. **`2611.13955` (RB-LDC)** — the mechanism, formalised. Citing it turns our weakest point into
   evidence we work on a recognised problem, and supplies the reason to expect an interior
   optimum in r.
2. **`2410.08727` (Losing dimensions)** — dimensional collapse with near-point-wise replication,
   measured from the score field. Makes our symptom legible as a known phenomenon, not a bug.
3. **`2606.03578` (VIV)** — strongest evidence that a latent statistic beats reconstruction
   error; noting VIV is unavailable for binary occupancy justifies proposing Γ.
4. **`2509.26560`** (bias-corrected participation ratio) — methodological cover: reporting the
   corrected estimator pre-empts the likeliest statistical objection.
5. **`2505.09458` (VRRAE)** — closest prior art on truncation. Naming how our ablation differs
   (whitened basis in a diffusion sampler, measured interior optimum in r, binary voxel
   geometry) makes the contribution honest and locatable.

---

**Verdict.** Not a novel mechanism — a novel *setting and controlled decomposition*. Lead with
the matched-sampler oracle control, keep truncation as supporting evidence, and prepare for the
negative result.