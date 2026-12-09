[0m
> dsh · deepseek-v4.1-flash-1017
[0m$ [0mdir /b
dir : Cannot find path 'D:\b' because it does not exist.
At line:1 char:1
+ dir /b
+ ~~~~~~
    + CategoryInfo          : ObjectNotFound: (D:\b:String) [Get-ChildItem], ItemNotFoundException
    + FullyQualifiedErrorId : PathNotFound,Microsoft.PowerShell.Commands.GetChildItemCommand
> dsh · deepseek-v4.1-flash-1017
[0m⚙ [0mexecute {"code":"const fs = await import('node:fs');\n"} 
> dsh · deepseek-v4.1-flash-1017
[0m✱ [0mGlob "*" [90min . · 18 matches[0m
> dsh · deepseek-v4.1-flash-1017
[0m→ [0mRead fast_prior.py 
> dsh · deepseek-v4.1-flash-1017
[0m→ [0mRead train_fast_prior.py 
> dsh · deepseek-v4.1-flash-1017
[0m→ [0mRead test_steering.py 
> dsh · deepseek-v4.1-flash-1017
[0m→ [0mRead steering-test.json 
> dsh · deepseek-v4.1-flash-1017
[0m→ [0mRead validate_fast_prior.py 
> dsh · deepseek-v4.1-flash-1017
[0m→ [0mRead validation-heldout.json 
> dsh · deepseek-v4.1-flash-1017
[0m→ [0mRead claim-evidence-generator-v2.md 
> dsh · deepseek-v4.1-flash-1017
[0m→ [0mRead exploration-log-aircraft-generator.md 
> dsh · deepseek-v4.1-flash-1017
[0m$ [0mSelect-String -Path manuscript-working.tex -Pattern "84|steer|diagonal|chance|25|61.1|prereg|connect|10 ?%|component|v-pred|guidance|cosine" -Context 1,2 | Select-Object -First 120
manuscript-working.tex:22:
> manuscript-working.tex:23:The intended interface accepts a structured performance target and sampling controls, 
returns binary occupancy geometry, and attaches separate geometric, learned-score, and fluid-evaluation records. It 
does not return a flightworthy or manufacturable aircraft. Component selection, rotor operation, structures, battery 
sizing, and flight dynamics cannot be recovered reliably from exterior occupancy alone.
  manuscript-working.tex:24:
  manuscript-working.tex:25:This working paper has three aims: specify the pipeline and its evidence boundaries; 
assess existing development evidence without conflating model versions or uncertainty units; and state falsifiable 
confirmation tests before further experiments. A claim of a new generally effective aircraft generator remains 
contingent on independent review and those experiments. In particular, a high reconstruction score is not offered as 
evidence that free-running diffusion produces useful aircraft.
  manuscript-working.tex:29:
> manuscript-working.tex:30:Aerodynamic design in particular has already combined simulation-derived labels with 
conditional generation. Wagenaar et al. condition diffusion on lift, drag and moment coefficients of 
Bernstein-parameterized airfoils evaluated with XFOIL~\cite{wagenaar2024}; Wei et al. pair a learned auto-decoder 
latent space with a diffusion sampler and add constraint guidance through energy-based conditioning for airfoil and 
turbomachinery-blade cases~\cite{wei2026}. These are different representations and objectives from volumetric 
multirotor occupancy and mission-performance targets, but the general combination of latent diffusion, aerodynamic 
conditioning and geometric constraints is not itself new. A contribution claim for this work therefore cannot rest on 
that combination; it must come from a demonstrated, fairly controlled result that is not already reported by prior 
methods. Related airfoil models go further in explicit geometric-validity control: AirfoilGen constrains generation to 
a valid-by-construction representation while conditioning on aerodynamic targets~\cite{yang2026}. A recent review also 
surveys direct, inverse and generative aerodynamic configuration design and the coupling of generative models with 
physics-informed surrogates~\cite{zhao2026}. Those works concern conceptual and component aerodynamic geometry under 
simulation-derived objectives. Multirotor configurations raise a distinct problem: many rotors on a shared frame 
interact aerodynamically, so rotor placement and wakes matter~\cite{shukla2018}, and an external occupancy volume does 
not contain the internal topology needed to verify those relationships. Existing aerodynamic work therefore does not 
directly establish the usefulness of volumetric multirotor generation; it constrains how such a claim may be made. The 
present study still has to show that its volumetric, mission-conditioned pipeline adds evidence these works do not, 
and it does not yet do so. A neutral search result cannot be evidence of novelty, and the coverage of that survey was 
inferred from metadata rather than a full read.
  manuscript-working.tex:31:
> manuscript-working.tex:32:AircraftVerse provides symbolic component designs, CAD and other geometric 
representations, together with physics-model evaluations of aerial-vehicle 
performance~\cite{cobb2023,aircraftverseData}. It also provides surrogate-model baselines. These labels should 
therefore be described as upstream simulated evaluations, not wind-tunnel or flight measurements. Our local corpus is 
a subset dominated by multirotor-like geometries; the present study does not establish generalization to 
transport-aircraft configuration design or a broader class of fixed-wing aircraft.
  manuscript-working.tex:33:
  manuscript-working.tex:34:The engineering distinction used throughout is between \emph{CFD-informed} and 
\emph{CFD-validated}. A solver may supply a repeatable score while its discretization, physical regime, boundary 
conditions, force normalization or reference solution remain inadequate for an absolute claim. Incorporating that 
score into a design loop does not remove those uncertainties.
  manuscript-working.tex:36:\section{Data and experimental populations}
> manuscript-working.tex:37:The local manifest joins source-design identifiers to geometry, component specifications 
and performance fields. A streamed census of the frozen manifest finds numeric values rather than the null labels 
described in an older local provenance document. This discrepancy is preserved in the reproducibility record instead 
of treating either document as a substitute for the data. Label presence alone does not establish correct extraction, 
units or physical accuracy. Upstream documentation closes several conventional units, but the complete local field and 
geometry-scale mapping still requires verification.
  manuscript-working.tex:38:
  manuscript-working.tex:39:We also checked an upstream illustrative subset by full internal design name rather than 
folder label. For \AnchorDesigns{} distinct matching designs, the structured specifications agree and 
\AnchorEqualFields{} of \AnchorFields{} numeric performance entries match exactly. Repeated illustrative aliases count 
once. A reused folder identifier can refer to a different design, so matching that identifier alone is not a valid 
label check. This small convenience subset supports selected extraction records, not full-corpus fidelity, 
voxelization accuracy or physical validation.
  manuscript-working.tex:42:
> manuscript-working.tex:43:There are distinct historical and spatial-model splits. Although each stored 
train/validation index pair is disjoint internally, cross-version intersections exist, and both validation populations 
have been used in development. The performance surrogate and spatial generator do not currently share a demonstrated 
untouched evaluation population. Moreover, the historical ``family'' construction clusters coarse normalized shape 
signatures with moving centroids; this is not equivalent to semantic component-design ancestry and does not guarantee 
separation of every near-duplicate pair. We consequently withhold a confirmatory family-generalization claim.
  manuscript-working.tex:44:
  manuscript-working.tex:45:All results below must be read with their population and model version. Older conditional 
global-latent samples, newer spatial reconstruction records and saved spatial free samples are not interchangeable 
evidence.
  manuscript-working.tex:61:
> manuscript-working.tex:62:The current spatial checkpoint and the available sample archive have different recorded 
latent configurations. The saved sampling path writes latent means from the latent it decodes, but the archive does 
not carry a receipt establishing its relationship to the current checkpoint. Accordingly, this draft does not present 
the archive as verified free generation from that checkpoint. A reproducible sampling receipt must bind source, 
weights, EMA choice, whitening, sampler, guidance, noise seeds, threshold and output digest.
  manuscript-working.tex:63:
> manuscript-working.tex:64:The spatial prior training log reaches 3,000 of 3,000 epochs, and the checkpoint metadata 
records 3,000 epochs, a v-prediction parameterization and 8,681,669 parameters. These are recorded, 
metadata-cross-checked training observations; they are not evidence of generative quality. Terminal training loss is 
not a metric of aircraft realism or of conditioning efficacy, and tensor validity was not independently verified. Free 
generation from this checkpoint and a matched unconditional comparison remain missing experiments. A guarded, CPU-only 
technical pilot with fixed hash-pinned sources and explicit failure receipts was run once at the pinned epoch-3000 
checkpoint (DDIM 20 steps, velocity prediction, no guidance, fixed shared noise). All three cases
> manuscript-working.tex:65:\footnote{The outputs are the audited artifacts in the isolated release, not a claimed 
result.} completed with hashed receipts. Their occupancy is 0.07--0.19\% of voxels, far below the roughly 1.7--2.1\% 
recorded in the development corpus, and bounding boxes are large and diffuse rather than rotor-bearing bodies. We 
report this as a negative generation result: at this checkpoint and threshold, the samples are not aircraft-like. The 
pilot does not separate a thresholding mismatch, a prior-quality failure, and a sampling mismatch; three samples 
cannot establish any of these, and it does not show that a re-tuned threshold would help. That is a separate 
preregistered question.
  manuscript-working.tex:66:
  manuscript-working.tex:67:\subsection{Requested performance and learned score}
  manuscript-working.tex:89:
> manuscript-working.tex:90:A confirmatory comparison must freeze the same decoder, data, training updates, seed 
budget and sample count, then compare target conditioning against a separately trained zero-condition model, 
wrong-target interventions, retrieval and a development-selected simple control. A null-guidance branch of a 
conditionally trained network is an intervention within that model; it is not a separately trained unconditional 
ablation.
  manuscript-working.tex:91:
  manuscript-working.tex:92:\subsection{Reanalysis of the older generated CFD population}
  manuscript-working.tex:112:\subsection{Defects found in the inherited pipeline}
> manuscript-working.tex:113:Three defects each accounted for a large share of the earlier failure. (i) 
Classifier-free guidance was disabled: the sampling call passed a guidance weight of exactly one, which short-circuits 
the extrapolation the conditional prior was trained to support (dropout probability 0.15, learned null code), so the 
trained signal was never used. Driving all sampling arguments from the declared configuration, and adding a regression 
test that the weight exceeds one, raised decoded occupancy on unchanged weights from 0.016\% to 0.877\% (a factor of 
54). (ii) Bfloat16 autocast made $3\times3\times3$ three-dimensional convolutions 168 times slower on the study GPU 
through a library kernel fallback (387 ms against 2.3 ms), which alone converted an epoch from 1.4 s to 97 s. No model 
property was involved; the measurement, not an assumption, identified it. (iii) Dihedral augmentation was inherited 
with the justification that the corpus is axially symmetric. Measured on the latents, a rotated copy correlates with 
the original at 0.088, so mirroring and rotation produce a different object rather than another draw from the 
distribution; in a controlled comparison with identical data and seed, the augmented objective plateaued at a loss of 
0.72 while the unaugmented objective reached 0.399 and continued to fall.
  manuscript-working.tex:114:
  manuscript-working.tex:115:\subsection{The corpus target}
> manuscript-working.tex:116:The target was measured rather than assumed. Across 200 training shapes every member is a 
single $26$-connected component, with median extent $37\times39\times13$ voxels (flatness 0.33) and occupancy between 
1.05\% and 3.45\%. The dominant rotational harmonic of the planform is six-fold for 41\% of shapes, four-fold for 
25\%, two-fold for 17\% and three-fold for 12\%. We therefore condition on that harmonic, a property of the target 
rather than a prediction; the earlier conditioning used a surrogate-predicted performance vector whose held-out 
coefficient of determination is 0.12 to 0.31.
  manuscript-working.tex:117:
  manuscript-working.tex:118:\subsection{Measured outcome}
> manuscript-working.tex:119:Guidance raised decoded occupancy from 0.016\% to 0.877\% with unchanged weights. A 
retrained unconditional prior reached a held-out median occupancy inside the corpus range with full coverage and a 
seed spread below a factor of three. Conditioning on arm count produced a preregistered steering result that improved 
with training: 52.6\%, 61.1\%, 73.7\% and 84.2\% agreement between the requested and measured dominant harmonic at 
four successive checkpoints, against a chance level of 25\%. We report all four rather than the peak. The full 
preregistered test, which also requires the median occupancy to remain inside the corpus band, passes only at the 
second checkpoint: every later one reproduces the requested layout more accurately while sampling slightly below the 
corpus occupancy range (0.84\% against 1.05-3.45\%). Layout steering and density control are therefore not yet 
achieved together.
  manuscript-working.tex:120:
> manuscript-working.tex:121:Connectivity remains unresolved. Only 10\% to 20\% of generated shapes are a single 
connected body, against 100\% of corpus members. Six independent remedies were tested and refuted, namely guidance 
sweeps, decoder-threshold sweeps, latent rescaling, ensemble averaging, a smoothness regulariser on the implied clean 
volume (which produced filament-like artefacts), and longer training with layout conditioning. A loss acting on the 
binarised volume was priced at roughly 370 times the cost of a training step on this hardware, because the decoder 
expands three octaves to $48^3$, and was not run. We therefore do not claim that this pipeline produces aircraft-like 
airframes, and no generated geometry has been submitted to the fluid-evaluation stage.
  manuscript-working.tex:122:
  manuscript-working.tex:123:\section{Prospective validation framework}
> manuscript-working.tex:124:The sealed prospective protocol separates four claims: executable lineage, geometric free 
generation, computational steering under a stated proxy, and independently supported physical usefulness. Historical 
observations are not retrospectively labeled preregistered confirmation.
  manuscript-working.tex:125:
  manuscript-working.tex:126:First, freeze immutable source/checkpoint/data/sample identities and a common genuinely 
unexposed evaluation population. Reshuffling already inspected development rows does not create an untouched test. 
State whether separation is by source-design ancestry, geometry cluster or row, and audit near duplicates across the 
boundary.
  manuscript-working.tex:150:\bibitem{cobb2023} A. D. Cobb et al., ``AircraftVerse: A Large-Scale Multimodal Dataset 
of Aerial Vehicle Designs,'' 2023. \url{https://arxiv.org/abs/2306.05562}.
> manuscript-working.tex:151:\bibitem{aircraftverseData} A. D. Cobb, A. Roy, D. Elenius, F. Swenson, et al., 
``AircraftVerse: A Large-Scale Multimodal Dataset of Aerial Vehicle Designs,'' version 1.0.0, Zenodo, 2023. 
\url{https://doi.org/10.5281/zenodo.6525446}.
  manuscript-working.tex:152:\bibitem{wagenaar2024} T. Wagenaar, S. Mancini, and A. Mateo-Gab\'{\i}n, ``Generative 
Aerodynamic Design with Diffusion Probabilistic Models,'' DLRK 2024; arXiv:2409.13328. 
\url{https://arxiv.org/abs/2409.13328}.
  manuscript-working.tex:153:\bibitem{wei2026} Z. Wei, E. Dufour, C. Pelletier, M. Bauerheim, and P. Fua, 
``Aerodynamic Shape Design Space Exploration with Deep Latent Diffusion Model,'' AIAA Journal, 2026; arXiv:2609.00812. 
\url{https://arxiv.org/abs/2609.00812}.
> dsh · deepseek-v4.1-flash-1017
[0m→ [0mRead build_arm_labels.py 
> dsh · deepseek-v4.1-flash-1017
## Verdict

Three of four generative claims fail on their own artefacts; the fourth (steering) is real but is overstated, mis-denominated and unattributable to conditioning.

**Q1 — is 84.2% noise?** No, but it is not 84.2%.
- 20 draws, 4 classes ⇒ uniform chance 25% (5/20). Corpus prevalence (6-arm 41%, 4-arm 25%, 2-arm 17%, 3-arm 12%) gives an "ignores the condition" null of **23.75%** for the diagonal, so 25% is defensible.
- Honest count is **16/20 = 80.0%**, not 16/19 = 84.2% (see F1). Exact one-sided binomial p(≥16 | 0.25, n=20) = **3.9e-7**; it is far outside noise.
- 95% interval for n=20: Clopper–Pearson **[0.56, 0.94]**, Wilson **[0.58, 0.92]**. The design cannot separate 65% from 94%. The five noise seeds are reused in all four cells, so per-row n=5; 5/5 has CI **[0.48, 1.0]** — the six-arm row alone is indistinguishable from 50%.

**Q2 — preregistration.** Not honest as presented: criteria pass at 1 of 4 checkpoints, the shipped JSON is the failing one, and the headline is the peak.

**Q3 — 10% connectivity.** Unsound as a comparison: baseline is mismatched (77.5%, not 100%) and n=5 cannot reject the 50% criterion.

**Q4 — code.** Cosine schedule, v-target and the x0/ε inversion are algebraically **correct** (I verified ε = √(1−ā)z + √ā·v and x0 = √ā·z − √(1−ā)·v round-trip, and the ConvTranspose 3³→6³ shapes). The defects are elsewhere.

## Findings

**[CRITICAL] 84.2% is 80.0% — the denominator silently drops misses.** Evidence: `test_steering.py:104` sums only `TARGET_ARMS` keys, so the `"other": 1` in row 4 is excluded; `steering-test.json` gives 16/19. Why: `arm_of` returns 0 or 5–12 for spurious harmonics, and those are genuine misses. The reported sweep 52.6/61.1/73.7/84.2 is exactly 10/19, 11/18, 14/19, 16/19 — the same bug inflates **all four** numbers (honest: 50/55/70/80%). Remedy: denominator = 20 draws; recount `other` as a miss before any number enters the manuscript.

**[CRITICAL] Manuscript baseline "100% of corpus members" contradicts its own val data.** Evidence: `manuscript-working.tex:121`, `:116` vs `validation-heldout.json:9` — real single-component fraction = **0.775** on 40 held-out shapes decoded through the same VAE/threshold. Why: the 100% figure comes from the voxel cache (`build_arm_labels.py`), the 20% from decoded logits; decoded-through-decoder is the matched control and it is 77.5%. Remedy: report 1/5 vs 31/40, and state which space each was measured in.

**[CRITICAL] The steering test is circular in its measurement.** Evidence: `test_steering.py:8,49-60` reuses verbatim the `arm_of` in `build_arm_labels.py:26`. Why: the test asks whether the model reproduces the same deterministic readout that generated its labels — mode selection and conditioning are not separable by this design. Remedy: measure the target with an independent estimator (or human/renderer check) or call it "label round-trip fidelity", not steering.

**[MAJOR] Preregistration is a checkpoint sweep.** Evidence: `test_steering.py:3` "Preregistered BEFORE any arm-conditioned checkpoint was sampled"; `manuscript-working.tex:119` reports four successive epochs; `steering-test.json` (epoch 4840) verdict **FAIL**; `claim-evidence-v2.md:13` cites 61.1% at 858 epochs — no artefact for that number exists in this packet. Why: the composite verdict passes at 1/4 points yet 84.2% leads the paragraph. Remedy: lead with the FAIL, ship all four JSONs, or drop the preregistration claim.

**[MAJOR] S3's band contradicts V1's band.** Evidence: `test_steering.py:111` hard-codes 1.0–3.5%; `validate_fast_prior.py:94` uses decoded real min–max (0.588–5.45%). Why: the single failing criterion at the 84.2% checkpoint is the one whose bounds disagree with the sibling script; 0.836% would pass V1. Remedy: one band, declared pre-hoc, applied to both.

**[MAJOR] n=5 cannot reject a 50% connectivity criterion / six null remedies.** Evidence: `validation-heldout.json` — 1/5 single-component, exact 95% CI **[0.5%, 71.6%]**; V4 "spread<10x" computed on 5 numbers. Six remedies at n=5 each cannot be "refuted". Remedy: ≥20 seeds; report CIs; drop V4.

**[MAJOR] `x0_consistency` thresholds whitened latents.** Evidence: `fast_prior.py:117-131` — mask `(x0 > 0.5)` on z-space, target = per-voxel local mean. Why: whitened latents have no occupancy scale, so the mask is arbitrary; an L1-to-local-mean penalty is a blur term and *cannot* add connectivity — it predicts the filament artefacts reported. `conn_weight` is also unrecorded anywhere. Remedy: declare it a blur regulariser, or operate in decoded space.

**[MINOR] Sampler numerics.** `fast_prior.py:194-196` applies a per-sample quantile rescale to the x0 estimate at ā≈0.01 where x0 is noise-amplified 10×; index 0 has ā=0.99976, so the final sample carries residual noise; `Diffusion.__init__` accepts and ignores `pred`, so the advertised x0/ε modes do not exist.

Verified against all nine files read; every number above is recomputed from the shipped JSONs, not quoted.
