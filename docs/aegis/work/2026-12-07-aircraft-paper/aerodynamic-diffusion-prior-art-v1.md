# Aerodynamic conditional diffusion: primary-source comparison v1

## Scope and evidence status

Lead literature readback for the civilian generative-aircraft paper, not an independent novelty review or exhaustive systematic search. Search results were discovery pointers only; claims below come from fetched primary arXiv pages. Full-paper numerical results have not been reproduced. No inference about absence of other prior work is licensed by this short search.

## Closest primary sources inspected

### Wagenaar, Mancini and Mateo-Gabin (2024)

[Generative Aerodynamic Design with Diffusion Probabilistic Models, arXiv2409.13328v1](https://arxiv.org/abs/2409.13328v1); inspected the [HTML manuscript](https://arxiv.org/html/2409.13328v1), particularly sections2.1–2.4. The fetched HTML was truncated later in the text; do not claim a complete results/conclusion read.

- Section2.1 conditions the denoising model on lift, drag and moment coefficients, rather than claiming only unconditional geometry generation.
- Section2.2 uses Bernstein polynomial shape coefficients with explicit geometric structure. It explicitly discusses learned latent diffusion but says an additional learned latent space is not used in this study.
- Section2.3 describes XFOIL-derived aerodynamic labels and filtering of invalid/geometrically problematic examples. Their reported experimental operating point is part of their study, not a benchmark result obtained by us.
- Section2.4 separates training/validation/testing and standardizes geometry parameters/features using training statistics.
- Abstract reports diverse candidates with the same requested conditions and emphasizes dependence on the training distribution and constraints not included in conditioning. These are author-reported findings, not independently confirmed performance here.

**Implication:** diffusion conditioned on aerodynamic targets, simulation-derived labels, and generating multiple candidate shapes for a request are already prior art. Our manuscript cannot claim any of these broad ideas as novel. Their smooth2D section representation and operating-point coefficients differ from our3D multirotor-like occupancy and mission-performance surrogate targets; that difference alone is not evidence of a scientific contribution or superiority. Fair comparison must state representation, target semantics, evaluation instrument and geometric validity, rather than compare unlike scalar scores.

### Wei, Dufour, Pelletier, Bauerheim and Fua (2026)

[Aerodynamic Shape Design Space Exploration with Deep Latent Diffusion Model, arXiv2609.00812v1](https://arxiv.org/abs/2609.00812v1). Inspected primary abstract/metadata only. ArXiv identifies it as a postprint of an AIAA Journal article with related DOI [10.2514/1.J066320](https://doi.org/10.2514/1.J066320); the publisher record was not separately inspected.

- The authors describe DiffGeo as a learned latent shape representation plus diffusion sampling for aerodynamic design.
- The abstract describes airfoil generation comparisons with GAN/VAE baselines, surrogate-based optimization, a3D turbomachinery-blade extension, and energy-based conditioning for constraints.
- Claimed improvements and low-data advantages are author reports; no table values are imported or treated as established by our readback. Do not infer volumetric aircraft generation, identical latent architecture or multirotor mission validation from the abstract.

**Implication:** learned latent diffusion, aerodynamic design-space exploration, controllability and incorporation of engineering constraints are not unoccupied novelty territory. The current paper needs a narrower falsifiable contribution with evidence, not a 'first latent diffusion for aerodynamic design' statement. Full-method/results comparison remains pending.

### DiffGeo methodology readback (2026-12-08)

Fetched HTML section2/3 text from the same primary URL (122,469 extracted characters). Verified from body text, not abstract alone: DiffGeo's latent representation is a **Latent Space Model** — a multi-layer-perceptron auto-decoder that maps a latent code plus a template mesh to vertex displacements; the design surface geometry is the object. Its diffusion network, LSDM, is itself an **MLP** trained with a standard noise-matching loss. Conditional variants (CLSDM) add **energy-based guidance during sampling** so constraints can be imposed without retraining the generator, and their baseline comparisons include energy-based guidance vs conditional GAN and a variational auto-decoder baseline. Case studies are2D airfoils and turbomachinery blades.

Consequence for the wording in our paper: we state only what this text supports — learned auto-decoder latent space, diffusion sampler, energy-based constraint guidance — and avoid claiming DiffGeo uses a fixed dense convolutional3D occupancy latent. Its MLP/template-mesh form is different from this work's convolutional voxel latent. Author-reported "order of magnitude less data" and baseline gains remain author claims; none are imported as our results or as independently reproduced numbers.

### Broader search and metadata checks (round 23)

Discovery search pointed to [AirfoilGen](https://arxiv.org/abs/2605.20303) and to a 2026 survey. Primary arXiv metadata for AirfoilGen: Yang/Tang/Du/Zou, 19 May 2026, abstract states a "valid-by-construction" latent diffusion over a "circle sweeping representation" conditioned on aerodynamic performance. Only the abstract/metadata were read. The survey's title, author list and publication metadata as returned by Crossref and journal/year were confirmed through the [Crossref record](https://api.crossref.org/works/10.1007/s11831-026-10534-6); its content was NOT read, and the Springer page returned no usable metadata. Searches also surfaced Airfoil-DDPM, Airfoil Diffusion, and an ICAS diffusion geometry sampler; those were not fetched to their primary pages, so this file does not summarize their methods or cite numerical claims from them. Scope remains airfoil/component and conceptual aerodynamic surfaces; no 3D volumetric multirotor mission-conditioned diffusion was found in these results, and a search miss is not evidence of absence.

### Domain-specific competition boundary (round 24)

Airframe aerodynamic models such as Shukla and Komerath, [Multirotor Drone Aerodynamic Interaction Investigation](https://doi.org/10.3390/drones2040043), Drones 2(4)43, 2018 (title, authors and DOI confirmed from the MDPI page's `citation_*` metadata; body not read) establish a different kind of obstacle: rotor-rotor and rotor-frame aerodynamic interaction is a recognised multirotor-specific problem, and external occupancy does not encode the internal motor, arm and wiring topology needed to reason about it. Our manuscript now says exactly this and keeps the claim that no volumetric multirotor evidence has yet been added. It does not claim the two literatures are incompatible, and it does not claim that a visual airframe silhouette implies an aerodynamically competitive design.

## Comparison with our actual current evidence

| Dimension | Prior work basis inspected | Our defensible current standing |
|---|---|---|
| Conditional aerodynamic shape generation |2024 primary methodology;2026 abstract | Implemented pipeline, but attributable epoch3000 output still pending; no advantage established |
| Learned latent diffusion for aerodynamic design |2026 primary abstract | Spatial autoencoder/prior implementation and reported reconstruction are not architectural novelty |
| Target semantics |2024 operating-point coefficients;2026 abstract describes constraints/task-informed design | Five simulation-derived mission/performance fields predicted from occupancy; surrogate response is not independent physical benefit |
| Geometry |2024 smooth parameterized airfoil sections;2026 abstract includes3D blades |3D multirotor-like voxel occupancy; representation distinction is descriptive, not a result |
| Validation | Prior authors report generation/constraint/performance studies; not reproduced here | Current sample lineage, common untouched evaluation, matched controls and physical reference remain unresolved |
| Possible contribution | No broad first-method claim available from this search | A reproducible, falsifiable evaluation of this specific civilian pipeline is a candidate, not yet an established novel result |

## Manuscript action before next build

The actual working manuscript already denies novelty from occupancy adaptation alone. Add these verified aerodynamic-domain sources to its related-work discussion in the next source/PDF revision and make the representation/target/evaluator distinctions explicit. Do not insert author-reported percentage improvements, claim the review is comprehensive, or present the new runner's three examples as comparative validation. Keep the original generative-pipeline subject; do not pivot to topology or measurement blindness to manufacture novelty.

## Next literature checks

Read DiffGeo's full methodology/results and investigate directly comparable conditional3D aircraft generation. Verify any citations and artifact accessibility from their original publisher/arXiv pages. A neutral search miss is not proof of novelty; unresolved coverage must remain stated as such.
