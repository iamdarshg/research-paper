# Research Programme — GOAL

## Objective (verbatim from mandate, abbreviated)
Complete, improve, experimentally validate and finalise the aircraft generative-design
research paper in iamdarshg/research-paper within 24h, pursuing the strongest genuinely
novel scientific contribution, with independent verification. No fabrication.

## Deadline
Start: 2026-11-28T02:05:23+05:30 (turn 1). Hard stop: 2026-11-29T02:05+05:30.

## Physical compute
- 1x RTX 4060 Laptop, 8188 MiB VRAM, torch 2.9.1+cu130, python 3.12.2
- Windows 11, 16 logical cores / 23.2 GB RAM (per prior measurements)
- Repo: D:\CodeProjects\research-paper @ main 6eaa290

## Verified starting facts (evidence: research_programme/recon/)
- Corpus = 2313 voxel files, 96^3 float32, **binary {0,1}**, mean occupancy 1.3% (0.14%-4.9%)
- Corpus provenance = **AircraftVerse = MULTIROTOR UAVs** (hub + radial arms + rotor discs),
  NOT fixed-wing aircraft. Manifest lists Tube/Arm/Propeller/Motor/Battery components.
- Existing paper claims: gates documented but 0/13 publication-scale evidence; 642 tests.
- Historical C4 arm: 378/576 distinct, 361/576 validity passes, 91.5% pairs IoU<=0.98,
  condition-response 0.195, Spearman 0.36, NASA CRM 0/90, no novelty passes.

## Research direction (selected after T+~2h recon)
Primary: **The Identifiability Gap** — why engineering-geometry generators reconstruct but
do not generate; measured intrinsic dimension vs learned latent dimension, a predictive
collapse diagnostic, and a feasible-by-construction parameter-space alternative evaluated
under matched budgets against latent diffusion / VAE / retrieval / random / procedural.

## Non-negotiables
- No fabricated results or citations. Every claim -> artefact -> script.
- Report negative findings. Do not retro-fit thresholds.
- Preserve existing repo state; work in research_programme/ + a git branch.
