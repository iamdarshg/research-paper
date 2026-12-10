# Topological integrity in voxel generative models of engineering geometry

This directory is the reproducibility package for the paper

> **Broken Airframes That Score as Excellent** — topological integrity, and why voxel
> generative models and the metrics we grade them with both miss it.
> `manuscript/main.pdf` — 54 pages, 11 tables, 8 figures.

The superseded titles are recorded here rather than silently dropped, because this is the
second title change and a reader who saw an earlier draft should be able to match it to this
one. The paper was previously circulated as *Toward Generative Design of Aircraft-Like
Structures with Diffusion Models and CFD-Informed Evaluation*, and before that as *Voxel
Generators Fail Topological Integrity, and the Standard Metrics Cannot See It*. The first
promised a CFD evaluation ladder that the CFD-gate section of the paper reports as declared but
unevaluable, and it called a corpus of multirotor airframe shells "aircraft-like structures";
the second named the finding but not the object. All three name the same work.

Everything quantitative in the manuscript is produced by the scripts here and traced to a committed JSON/JSONL artefact. `gd/verify_numbers.py` pins every reported value to those artefacts, and `gd/build_paper.py` **aborts the build** if any of the pinned values is absent or disagrees with its record. The pin count itself is measured by `gd/audit_deliverables.py` rather than restated here, because a number typed into this file goes stale every time a pin is added. The pin set is a **sample, not a census**: the manuscript carries 687 distinct decimal tokens and the pins cover 113 of them (16.4%; 109 of 458, or 23.8%, counting prose alone). What protects the rest is that they are emitted by a generator on every build rather than typed, which the pinned subset is there to keep honest. Do not read the pin count as full coverage.

## Release status

**This branch, `research/identifiability-gap`, is the candidate.** It is ahead of `main` and is
not merged to it; `git rev-list --count origin/main..HEAD` prints how far. (This sentence used to
carry the number itself, which was 121, then 128, then 129, and was wrong every time it was
committed: the commit that writes the number changes it. A count that cannot be stored correctly
should be stated as the command that measures it.) Nothing here has been submitted to a venue,
and no order to publish has been placed.

| What | Where |
|---|---|
| the paper of record (current) | `release_dec07/manuscript-working.tex` → `manuscript-working.pdf`, rebuilt by `python release_dec07/compile_and_verify.py` |
| the supplement (current) | `release_dec07/supplement-working.tex` → `supplement-working.pdf` |
| claim table, evidence index, reviewer ledger, go/no-go | `docs/aegis/work/2026-12-07-aircraft-paper/` |
| the earlier topology paper (superseded 2026-12-07) | `manuscript/main.tex` → `manuscript/main.pdf` - retained as the record of that analysis, not the deliverable |
| the earlier supplement (superseded 2026-12-07) | `manuscript/supplementary.tex` → `manuscript/supplementary.pdf` |
| rebuild the current paper | `python research_programme/release_dec07/compile_and_verify.py` (nine checks; compiles both PDFs and compares them with the manifest) |
| rebuild the earlier topology paper | `python gd/build_paper.py` (aborts if any pinned value disagrees) |
| what shipped, verbatim | `FRESH_CLONE.md` — a log of a real `git clone`, not a claim about one |
| the reviewable candidate, as one document | `RELEASE_CANDIDATE.md` — the hypotheses, their dispositions, the sign-off list; **covers the superseded topology paper**, see its supersession notice |

`main` still carries the older `paper/` draft and the November handoff material. That is a
different document with a different framing and it is **not** an earlier version of this one; do
not read it as the same paper, and do not merge the two.

Open defect reports are issues #53, #54 and #55 on this repository. #53 and #54 are addressed in
the commit series that ends here; #55 is this checklist. Issue #56 carries review.

## Start here (current paper)

The deliverable since 2026-12-07 is the steerable latent-diffusion paper. Read these, not the
topology material further down, unless you are specifically auditing that earlier analysis.

**Submission status: NO-GO.** The generator produces connected, condition-responsive bodies at
corpus density, but not the arrangements real designs take (mean similarity 0.273 against a
0.3946 real-to-real reference, median 0.211, a mixture of near-copies and novel shapes), and the
one fluid evaluation attempted is non-claim-bearing at an effective Reynolds number of 277 with
an unconverged solver. Nothing here is submitted and no order to publish has been placed.

| If you want to | Read |
|---|---|
| the paper | `release_dec07/manuscript-working.pdf` (16 pp) and `release_dec07/supplement-working.pdf` (7 pp) |
| the submission decision and why | `docs/aegis/work/2026-12-07-aircraft-paper/submission-gonogo-v2.md` |
| the claim-by-claim evidence trail for the generator paper (thirteen entries, C1 through C13) | `docs/aegis/work/2026-12-07-aircraft-paper/claim-evidence-generator-v2.md` |
| every record and what it pins | `docs/aegis/work/2026-12-07-aircraft-paper/evidence-index-v1.md` |
| the independent review, its findings and remedies | `docs/aegis/work/2026-12-07-aircraft-paper/reviewer-ledger.md` |
| what a clone can and cannot reproduce | `release_dec07/SCRIPT-INVENTORY.md` |
| rebuild and verify everything (nine checks) | `python research_programme/release_dec07/compile_and_verify.py` |

## Start here (superseded topology paper, before 2026-12-07)

| If you want to | Read |
|---|---|
| the claim-by-claim evidence trail (C1–C29, plus "claims deliberately NOT made") | `CLAIMS_EVIDENCE_MATRIX.md` |
| the pre-registered hypotheses and what became of them, what is theorem vs measurement vs audit, and the author's sign-off list | `RELEASE_CANDIDATE.md` |
| the acceptance classification and its reasoning | `FINAL_ACCEPTANCE.md` |
| the adversarial review that forced most of the corrections | `REVIEWER_FINDINGS_1.md` |
| the mathematics (propositions, proofs, identity results) | `MATH_NOTES.md`, `THEORY.md` |
| prior art and the novelty verdict | `literature/NOVELTY_VERDICT.md`, `literature/PRIOR_ART_MATRIX.md` |
| the decisions log, including retractions | `decisions.md` |
| programme state and the resource envelope | `state.json` |

## Reproduce

```powershell
cd research_programme
python gd/build_paper.py      # regenerate tables + figures + prose sections, verify, compile
python -m pytest tests/ -q    # the collected count is printed by this command, not restated here
python gd/audit_deliverables.py       # every self-described count must match its measurement
python gd/topo_stats.py --selftest   # 29/29
python gd/analyze.py --selftest      # 31/31
```

`build_paper.py` is the whole pipeline: it regenerates `tables/*.tex`, then the figures, then
the two prose sections whose numbers are substituted from artefacts (`gd/sec_res48.py`,
`gd/sec_blind_res.py`), then runs the verifier, then tectonic. Anything it regenerates is
idempotent — running it twice leaves the tree byte-identical.

**What a reader can and cannot regenerate.** Be exact about this, because an earlier version of
this file overstated it.

*Regenerable from the repository alone:* every table, figure and prose substitution that reads a
committed `data/*.json` or `data/*.jsonl` artefact — which is all of them. `python
gd/build_paper.py` rebuilds the manuscript and the supplement and aborts if a pinned value
disagrees. 100 files under `data/` are tracked.

*Not regenerable from the repository alone:* anything that needs a trained checkpoint or the
voxel corpus. `runs/` is gitignored (`.gitignore:4`) and contains **0 tracked files**, and the
per-shape `.npy` arrays are gitignored too (`.gitignore:42`, plus `cache32.npy` at 76 MB and
`cache48.npy` at 256 MB). So a reader **cannot** retrain the VAE, resample a generator, or
recompute `data/stage_a_full.jsonl` from scratch without first obtaining the corpus and
re-running `gd/prepare_corpus.py` and `gd/stage_a.py` at a cost of roughly 60 GPU-hours. What is
committed is the *measurement layer*; the *model layer* is not. Claims that depend on
checkpoints are reproducible from the committed JSON but not re-derivable from raw inputs.

`gd/build_paper.py` resolves the LaTeX engine from `PATH` (`tectonic`, else `pdflatex`), so it
does not assume this host's install path.

**Three kinds of claim, three different kinds of verification.** They are not interchangeable and
the paper does not treat them as such.

| kind | example | checked how | reproducible in a clone? |
|---|---|---|---|
| build and recompute | 155 pinned values; every generated table, figure and prose substitution | re-derived from committed `data/*.json` on every build, and pinned back from the manuscript to the artefact | **yes** |
| committed measurement | `data/populations_s0.npz`, `data/stage_a_full.jsonl`, the connectivity census | the JSON is the measurement; `data/checkpoint_manifest.json` records a SHA-256 per checkpoint | **no** --- needs the untracked weights and corpus |
| unscored instrument audit | the `sonicFoam` ladders, the `checkMesh` and Courant audits | outcomes are recorded; the paper reports them as audits of an instrument, not as verdicts on a design | **no** --- needs OpenFOAM and hours |

`FRESH_CLONE.md` is the log of a clone that was actually made and run: checkout SHA, dependency
versions, pass/skip counts, the exit code of every documented command, and why each
artefact-dependent step skips. It is generated from that log by `gd/fresh_clone_record.py`, so the
SHA and the counts cannot drift from the run they describe. It does not claim byte-identical PDF
output --- LaTeX bytes depend on the distribution, and that was not measured in either direction.

## Layout

```
gd/            analysis, training, measurement and figure scripts (one owner per statistic)
data/          committed measurements the paper cites, as JSON/JSONL (100 files tracked;
               the .npy arrays and the 96³ corpus are not — see above)
tables/        generated LaTeX tables (7)          figs/    generated figures (14 + PDF/PNG)
                                                     of which 5 are in the manuscript; the
                                                     rest are superseded by tables or legacy
manuscript/    main.tex, refs.bib, staged figs/tables, main.pdf, supplementary.pdf
tests/         the review-driven ones are mutation-verified; the count is measured by
               `gd/audit_deliverables.py`, not written down here
runs/          UNTRACKED. 30 run directories, 60 checkpoints (18 at 32³ = 6 widths × 3 seeds;
               12 at 48³ = 6 widths × 2 seeds), each holding vae.pt and diff_white.pt.
               The weights are not committed, so `data/checkpoint_manifest.json` carries a
               SHA-256 and a byte count for each one. That manifest is checked, not asserted:
               `python gd/verify_checkpoints.py` re-hashes all 139,705,884 bytes against it and
               exits non-zero on any mismatch, so a substituted or truncated checkpoint fails
               loudly rather than silently changing what the reported numbers mean.
               It establishes that the manifest matches this disk. It does not establish that
               these weights produced the reported populations — that needs a generation
               re-run, which is the expensive path and is not claimed.
literature/    141 verified bibliography entries and the novelty audit
```

## The six load-bearing results

1. **Proved.** No metric that factors through the confusion-matrix counts can detect a
   topology change: those four counts are inner products of indicator vectors, so they depend
   only on the multiset of voxel labels, while component count is not of that form
   (Proposition 1). This is a statement about the metric family, not about a threshold.
2. **An algebraic identity, and the algebra says it gets worse.** The slit only removes
   voxels, so false positives are zero and `1 - accuracy = FN/N = m/N` holds exactly: the
   ratio is 1.000000000 at 32³ and 1.000000000 at 48³, which is round-off, not agreement. A
   one-voxel slit is a complete topological failure and a `4e-4` accuracy event. The topological signal ÷ accuracy cost *rises* from `2.5e3` to
   `9.7e3` when the grid is refined.
3. **Localised.** A Gaussian oracle drawing from the exact first two latent moments still
   emits fragmented geometry — `0.570 ± 0.067` single-component (mean and
   between-configuration spread) over 432 re-draws across 18 (width, seed) configurations,
   no configuration mean above 0.747, corpus at 1.000. At 48³ the
   corpus stays at 1.000 and every generator *falls* (oracle `0.345 ± 0.069`), so the defect
   is not a discretisation artefact.
4. **Blind by construction.** The descriptor battery that quality-diversity archives index on
   reduces each shape to its largest connected component *before* measuring, so a fragmented
   shape and its repair are the same point: cell collision rate 1.0. Proved by source-level
   ablation, not by seeds — with the reduction removed, all 11 descriptors move. Note that
   the *response rate* to projection is itself definitional (8 of the 9 remedy-suite
   descriptors are pinned by projection), which the paper states rather than banks.
5. **Repairable, and cheaply for a well-scaled latent.** Largest-component projection
   reaches `0.96–1.00` at a volume cost of 0–2% for the oracle but up to 29% in the worst
   cell, and keeps only 71% of voxels for the raw sampler at the largest width, where it
   deletes >20% of the object in 61% of samples.
6. **The two downstream validity gates fail as instruments.** The shipped geometric-validity
   screen rejects `63.7%` of its own reference population; once its seventeen bounds are
   calibrated on the training split and required both to accept the corpus and to separate
   generated samples, exactly **one** check survives — the connected-component count — while
   ten of the other sixteen discriminate in the wrong direction. The external-CFD gate cannot
   be scored: `sonicFoam`'s reference drag falls `0.4366 → 0.3932 → 0.3334 → 0.2642` across
   four grids with a `20.8%` last step, and the `simpleFoam` arm fixes Reynolds by
   construction, so Mach is not a parameter of its problem at all. Neither result is a defect
   of the generator; both are defects of the instruments used to certify it.

## What this paper does not claim

No aerodynamic claim of any kind. No generated geometry was evaluated for performance, and
the paper does not assert that any design is good. Section 7 *does* run `sonicFoam` on this
host, but on one fixed whole-aircraft geometry and not on a generated shape. Two caveats travel with
that ladder because the artefacts record them: the geometry is a **substituted** one — the STL the
shipped summary names was never committed, so the ladder tests the resolution
behaviour of the reference solver rather than reproducing the shipped column — and
`checkMesh` **failed on all four grids** (concave cells from `snappyHexMesh` with
snapping disabled), so it is a resolution study on a mesh the paper says it would not
submit and its magnitudes are an indication, not values. Its finding is negative about
the instrument: the reference moves by 20.8% on the last refinement, four times the
tolerance the gate applies. The corpus is multirotor UAV geometry, not fixed-wing. The observation that local
topology matters is 2019 prior art (`behandish2019topological`) and is cited as such; the
contribution is the instrument findings above. Connectivity alone is **not** a validity gate
— a constant emitter passes it — which is why the paper recommends reporting it jointly with
a novelty statistic. See the "Claims deliberately NOT made" table in
`CLAIMS_EVIDENCE_MATRIX.md` for the full list.




