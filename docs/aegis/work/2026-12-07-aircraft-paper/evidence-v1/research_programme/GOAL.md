# Research Programme — GOAL

## Object of the programme (the paper this work exists to finalise)

The user's original paper: **"Toward Generative Design of Aircraft-Like Structures with
Diffusion Models and CFD-Informed Evaluation"** (`paper/main.tex`, October 2026 preprint).

The core idea, which does not change:

- A **latent diffusion pipeline that maps latent samples to aircraft voxel geometry** —
  a variational autoencoder into a continuous latent space, a diffusion model over that
  latent space, and a decoder back to a dense voxel grid.
- **CFD-informed evaluation**: generated geometry is scored by an aerodynamic solver and
  that score is available to the design loop, rather than geometry being judged only by
  distributional similarity to a training set.
- **Conditioning**: the generator is steerable by a structured conditioning vector, so a
  designer asks for a category of aircraft and gets it.

The name of the paper may change. The topic may not. Everything below is subordinate to
this, and any line of work that stops serving it is a deviation to be recorded, not a new
destination.

## What "no fabrication" means in the presence of a stronger result

The programme originally pursued one candidate contribution, **the identifiability gap**.
That line produced a genuine negative result (F1–F4 `NOT ADJUDICABLE`) and then pivoted to
a second, narrower observation about metric blindness. Both are real measurements. Neither
is the paper's subject.

The standing rule is therefore:

1. The paper's topic is the original pipeline, its CFD-informed evaluation path, and its
   conditioning. Work is scored by what it establishes **about those**.
2. A result about a measurement instrument (metric blindness, reconstruction topology) is
   admissible only as evidence **within** that subject — for example, as the reason a
   CFD-informed score is a better training signal than a voxel-accuracy score. It is not
   admissible as a substitute destination.
3. Negative results are reported as primary content **about the subject**. "The pipeline
   reconstructs but does not generate" is on-topic. "Voxel metrics cannot see topology" is
   on-topic only insofar as it motivates the CFD-informed alternative.

## Deadline

Start: 2026-11-28T02:05:23+05:30 (turn 1). Nominal hard stop: 2026-11-29T02:05+05:30.
The deadline has been exceeded; the programme continues under the user's standing
instruction to finish the work rather than abandon it, and reports the overrun openly.

## Physical compute

- 1x RTX 4060 Laptop, 8188 MiB VRAM, torch 2.9.1+cu130, python 3.12.2
- Windows 11, 16 logical cores / 23.2 GB RAM (per prior measurements)
- Repo: D:\CodeProjects\research-paper, branch `research/identifiability-gap`

## Verified starting facts (evidence: research_programme/recon/)

- Corpus = 2313 voxel files, 96^3 float32, **binary {0,1}**, mean occupancy 1.3% (0.14%-4.9%)
- Corpus provenance = **AircraftVerse = MULTIROTOR UAVs** (hub + radial arms + rotor discs),
  NOT fixed-wing aircraft. Manifest lists Tube/Arm/Propeller/Motor/Battery components.
- This is the single most important scope fact in the programme: every claim about
  "aircraft" is a claim about **multirotor UAVs**, and the paper must say so.
- Existing paper claims: gates documented but 0/13 publication-scale evidence; 642 tests.
- Historical C4 arm: 378/576 distinct, 361/576 validity passes, 91.5% pairs IoU<=0.98,
  condition-response 0.195, Spearman 0.36, NASA CRM 0/90, no novelty passes.

## Non-negotiables

- No fabricated results or citations. Every claim -> artefact -> script.
- Report negative findings, including the ones that undercut the pipeline.
- Do not retro-fit thresholds.
- Preserve existing repo state; work in research_programme/ + a git branch.
