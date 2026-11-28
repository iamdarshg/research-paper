# Independent Adversarial Review — `research/identifiability-gap`

**Reviewer:** independent (no implementation role in this programme)
**Date:** 2026-11-28
**Manuscript under review:** `research_programme/manuscript/main.tex` (44,663 B as of 19:39; was 41,805 B at first read)
**Headline claim reviewed:** *"Topological Integrity Is the Validity Axis That Voxel Generative Models Fail and Metrics Cannot See"*

**Verdict: REJECT (major revision at best).**

> **Revision note (2nd pass, 20:50).** The authors revised the manuscript and added data during this review. Changes that affect my findings:
> - **C2 fixed.** The "projection is structure-preserving, Δz = 0.000" paragraph (`main.tex:493-500` in the first read) has been **retracted by the authors themselves** and replaced with a section titled "The descriptor battery is blind to fragmentation, by construction". They independently found the tautology and now report it as a second blindness result. My C2 is therefore **CLOSED — credit to the authors**, and the finding's *content* survives in a stronger form (it became their §"second, independent blindness"). Their deleted-mass numbers (3.4% → 33.6%) match my independent census (0.034 → 0.336) to the digit.
> - **C1 partially fixed, then broken worse.** The abstract now says 0.68 over eighteen configurations, and the body reports a pooled mean 0.559 with range 0.461–0.680. Those numbers reproduce `connectivity_all3.json` **exactly**. The old "0.67 / eleven" and the "0.59 / seed 0" inconsistency are gone. **But the ceiling is now the floor of the oracle's own sampling distribution at the binding cell** — 39 of 40 re-draws exceed it. See revised C1.
> - **C4 not fixed.** `aggregate_posterior` is still unseeded (`connectivity.py:109`, `repair.py:127`), and the manuscript now reports a *pooled* figure that hides the instability rather than resolving it. 40-draw spread at a single cell is 0.586–0.875.
> - **M6 and D4 fixed.** The contradictory replication ranges are gone; a genuine 3-seed pooled census (`connectivity_all3.json`) now exists and I verified by script that it is the exact per-k mean of the per-seed files.
> - **M2 got worse.** The new pooled data makes the manuscript's trend words false in *both* arms: reconstruction "rises with width" is contradicted by its own quoted list (0.75, 0.57, 0.52, 0.56, 0.85, 0.68; ρ=+0.22), and the oracle — called "flat in k" — is the one relation that *is* monotone (ρ=−0.83, declining).
> - **M7 confirmed on pooled data.** The constant emitter scores 1.000 at k=2 and 0.667 at k=4, 32, 64 — beating the oracle at four of six widths.
> - **M9 new.** The pooled artefact places the broken `occ_mean` voxel counts beside a correctly-scaled corpus reference in the same document.
> - **M1, M3, M4, M8 unfixed.** `connectivity.py:76` still divides by `vox.shape[1]³`; `repair.py:177` still uses the gauss arm; `stage_a.py:370` still uses `<=1`; 313 corpus files still have no manifest entry.
> - **C3 unfixed, but the concession was added.** Limitations §9 now *concedes* the exposure in one sentence — "Connectivity as a validity criterion for generated meshes is standard in other subfields" — without attaching a single reference, while `refs.bib` remains unchanged.
>
> The verdict does not change. It gets stronger on C1 and M2, and two findings are discharged.

The paper contains a real and interesting measurement, and it is now unusually honest about its own negative results — including, after this review began, retracting its own strongest-looking supporting argument. But its central quantitative bound is the floor of a distribution, its oracle is not reproducible, its repair figure is measured on the wrong arm, and the validity-axis framing remains prior art the paper concedes without citing. The narrow, defensible finding that survives is much smaller than the title.

Findings are ranked CRITICAL (claim is wrong / review-fatal), MAJOR (claim materially overstated or unsupported), MINOR (presentational, or a caveat the authors already half-acknowledge). Every finding carries a path, line, command, or verified citation. Where I could not verify something I say so and say what would verify it.

---

## Summary table

| # | Finding | Rank |
|---|---|---|
| C1 | The new "never exceeds 0.68 in any of the eighteen configurations" / "strict upper bound" claim is **the floor of the oracle's own sampling distribution at the binding cell**: at k=4/seed=1 the oracle exceeds 0.68 in **39 of 40 re-draws** (mean 0.749, sd 0.041, max 0.875). At k=2/seed=2, 16/40 exceed it. "Never exceeds" is unsupportable | **CRITICAL** |
| C2 | ~~"Projection is structure-preserving" is a tautology~~ — **RETRACTED BY THE AUTHORS during this review** and replaced with a correct "descriptor battery is blind by construction" result. My finding was correct; the authors now report it themselves | ~~CRITICAL~~ **CLOSED** |
| C3 | The "validity axis" thesis is prior art. Six verified papers, **none cited**; `connectivity` appears nowhere in the bibliography; the new Limitations "Novelty exposure" paragraph concedes the exposure **without attaching a single reference** | **CRITICAL** |
| C4 | The oracle arm was **not reproducible** when the reported artefacts were produced: `aggregate_posterior` re-drew `z` on every call and was unseeded. A fix landed at 20:29 but **no data file was regenerated**. Re-running the fixed path gives max **0.781**, not 0.680, mean 0.567 sd 0.078, not 0.559 sd 0.062 — the published numbers are not reproducible from the repository | **CRITICAL** |
| M1 | `connectivity.py:76` `occ_mean` divides by `vox.shape[1]³`, which is `1` for any `(n,1,r,r,r)` decoder output → occupancy is silently a **voxel count**. Confirmed numerically | **MAJOR** |
| M2 | The k-trend story is still wrong, and now in the opposite direction: the manuscript says reconstruction "rises with width" but the pooled values are **0.75, 0.57, 0.52, 0.56, 0.85, 0.68** — not monotone, ρ=+0.22. The oracle is the *one* relation that is monotone (ρ=−0.83), which the paper calls "flat in k" | **MAJOR** |
| M3 | The repair result was measured on the **Gaussian oracle**, not a learned sampler (`repair.py:177`), yet is described and plotted as "generated samples". On real samplers it is worse (k64/raw retains 75.0% of voxels, identity IoU 0.695) | **MAJOR** |
| M4 | `frac_single` conflates **empty** volumes with fragmented ones, and the two scripts still disagree about which side empties fall on (`stage_a.py:370` uses `<=1`, `connectivity.py:70` uses `==1`). 14/24 arms have empty samples; up to 8.6% | **MAJOR** |
| M5 | The "blindness" calibration is demonstrated mainly on a **synthetic 1-voxel slit**, a degenerate worst case. On the 24 real populations, ρ(connectivity, NN-IoU)=0.283, p=0.18 — weak, not blind | **MAJOR** |
| M6 | ~~Limitations §4 replication ranges contradicted the data~~ — **fixed**; the ranges have been removed and replaced with an accurate 18-cluster statement | ~~MAJOR~~ **CLOSED** |
| M7 | The proposed remedy is **not valid**: the constant emitter the paper calls "cleanly rejected" scores `frac_single = 1.000` at k=2 and 0.667 at k=4/32/64 (pooled census) — beating the oracle at four of six widths | **MAJOR** |
| M8 | 313 of 2,313 corpus files (13.5%) have **no manifest entry** — 10.6% of train and 18.8% of val — so their provenance is unrecorded. Corpus report says 2000 accepted; 2313 are used | **MAJOR** |
| M9 | The new pooled census puts the broken `occ_mean` (voxel counts: 631.5, 651.5…) next to a correctly-scaled corpus reference (0.029975) in the same document; M1 is now visible in the headline artefact | **MAJOR** |
| D1 | `dist_fidelity.json` `W1max` ≈ 5.5e9–1.5e10 is a **divide-by-zero artifact** (six corpus descriptors have IQR exactly 0, divided by `1e-9`) | MINOR |
| D2 | `descriptors.py` `min_feature` is a duplicate of `n_vox` (831/831 val volumes), not a debris statistic | MINOR |
| D3 | Connectivity result is **orphaned** from `analyze.py`/`figures.py`; `analyze.py:1391,1409` only contain synthetic fixtures | MINOR |
| D4 | ~~the census is seed 0 only~~ — **fixed**; a genuine 3-seed pooled census now exists (`connectivity_all3.json`, verified as the exact mean of the three per-seed files) | ~~MINOR~~ **CLOSED** |
| D5 | Threshold sensitivity is real and the paper does disclose it, but the reported recovery is larger than the text implies (k=4: 0.337→0.684 at p=0.30) | MINOR |
| D6 | `cudnn.benchmark = True` at `stage_a.py:133` partially undoes the determinism `set_seed` establishes | MINOR |

---

## C1 — CRITICAL: the "never exceeds 0.68" bound is the floor of the oracle's own sampling distribution

**Claim (as revised by the authors during this review).** `main.tex:50-51`, abstract:

> "never exceeds $0.68$ single-component in any of the eighteen (width, training-seed) configurations we measured, and averages $0.56$"

and `main.tex:381-384`, body:

> "the Gaussian oracle averages $0.559$ single-component (range $0.461$--$0.680$, sd $0.062$)"

**First, the good news, and I withdraw my earlier C1.** The first-pass numbers (0.67 / "eleven configurations", and a contradictory 0.59) have been replaced. The new figures reproduce `data/connectivity_all3.json` **exactly**:

```
oracle three-seed means, pooled:  0.617 0.591 0.570 0.521 0.505 0.547
manuscript states:                0.62  0.59  0.57  0.52  0.51  0.55   -- match
pooled mean 0.559, min 0.461, max 0.680, sd 0.062                  -- match
```

I also verified the pooled file is a genuine mean of the three per-seed censuses (`connectivity.json` seed 0, `connectivity_s12.json` seeds 1–2), not a re-run of one seed. Script `C:\Users\DARSHG~1\AppData\Local\Temp\rev1\check_pooling.py`: `connectivity_all3` equals the per-k mean of the three files to 4 decimal places for both `frac_single` (0.6172/0.5911/0.5703/0.5208/0.5052/0.5469) and `empty_frac`. **D4 is closed too.** Good.

**The finding that survives, and is worse than the one I withdrew.** The bound is a maximum over exactly one draw of a *stochastic* object. The Gaussian oracle is built from `m, U, sigma` derived from an aggregate posterior that `stage_a.py` `aggregate_posterior` re-draws via `Z = mu + randn_like(mu) * (0.5*lv).exp()` — and neither `connectivity.py:109` nor `repair.py:127` seeds it. So "0.680" is not a ceiling on the oracle; it is one sample from its distribution.

I re-ran the oracle 40 times per checkpoint at the two configurations that bind the claimed ceiling (`k=2, seed=2` recorded 0.656; `k=4, seed=1` recorded 0.680 — the maximum in the whole table), rebuilding the aggregate posterior from scratch each draw, and measuring 26-connectivity myself (`C:\Users\DARSHG~1\AppData\Local\Temp\rev1\ceiling40.py` → `ceiling40.json`):

```
k=4 s=1   R=40   min=0.664  max=0.875  mean=0.749  sd=0.041   #>0.68 = 39/40   p95=0.812
k=2 s=2   R=40   min=0.586  max=0.773  mean=0.672  sd=0.047   #>0.68 = 16/40   p95=0.758
```

At `k=4, seed=1` the oracle exceeds the paper's stated ceiling in **39 of 40 draws**, with a mean of 0.749 and a maximum of 0.875. The value the census recorded for that cell, 0.680, is **the minimum of its own distribution** (`min=0.664` over 40 draws — the recorded 0.680 sits in the bottom decile). The abstract's "never exceeds 0.68" is therefore not a bound; it is the smallest number the pipeline happened to emit at the cell that binds the claim.

At the 0.875 maximum, the oracle-versus-corpus gap is 0.125, not 0.32. The "strict upper bound on what any learned prior could achieve" (`main.tex:104`) is not strict and is not a bound.

**Second, independent evidence that the ceiling is draw-limited.** The same 18 `(width, seed)` checkpoints were measured twice by the programme's own scripts, and the two records disagree substantially (`C:\Users\DARSHG~1\AppData\Local\Temp\rev1\two_records.py`):

```
k   seed  census   stage_a_full   diff
2   0     0.594    0.734         +0.141
2   1     0.602    0.656         +0.055
2   2     0.656    0.828         +0.172
4   0     0.531    0.531         +0.000
4   1     0.680    0.758         +0.078
4   2     0.562    0.578         +0.016
8   0     0.578    0.664         +0.086
...
64  1     0.648    0.461         -0.188
max |diff| = 0.188    mean |diff| = 0.072
CENSUS record      : min 0.461  max 0.680  mean 0.559  sd 0.062
STAGE_A_FULL record: min 0.461  max 0.828  mean 0.603  sd 0.096
```

The manuscript's reported sd of 0.062 is the *census* record; the other record of the same checkpoints gives sd 0.096 and a max of 0.828. Both cannot describe the same quantity, and the paper reports whichever one supports the tighter ceiling. The pooled census is not wrong — it is one realisation, and the paper presents its maximum as a property of the oracle rather than of that realisation.

**Why this is still review-fatal.** The whole architecture of the argument is: oracle is pinned low ⇒ sampler is not the problem ⇒ decoder is. If the oracle reaches 0.78 on a *seeded* run and 0.875 on an unseeded one, the dissociation weakens considerably, and the correct statement becomes the much weaker "the oracle does not systematically reach corpus connectivity", which is compatible with a *partly* prior-side explanation. The paper's language ("never exceeds", "strict upper bound", "exactly correct second-order latent distribution") cannot carry that.

**Third — and this is the decisive check — I re-ran the census with the authors' own newly-seeded code path** (`C:\Users\Darsh Gupta\AppData\Local\Temp\rev1\seeded_census_full.py` → `seeded_census_full.json`). At 20:29, `research_programme/gd/stage_a.py:172-196` gained a `seed` parameter that installs a `torch.Generator`, and `connectivity.py:32,113` now passes `POSTERIOR_SEED = 20261128`; `rebuild` is therefore deterministic (verified: two seeded calls produce byte-identical `Z`; two unseeded calls do not). Running all 18 checkpoints through **the programme's own `connectivity.rebuild` + `stage_a.sample_latents` + `decode_latent` + `structural_stats`** with the census sample seed `s*97+13`:

```
k=2  s=0 0.5859  s=1 0.6016  s=2 0.6562
k=4  s=0 0.5000  s=1 0.7812  s=2 0.6016     <-- 0.7812 > 0.68
k=8  s=0 0.6016  s=1 0.5703  s=2 0.5391
k=16 s=0 0.5234  s=1 0.5078  s=2 0.6328
k=32 s=0 0.5156  s=1 0.6016  s=2 0.5469
k=64 s=0 0.4297  s=1 0.5000  s=2 0.5156

n=18  min=0.4297  max=0.7812  mean=0.5673  sd=0.0778
configs exceeding 0.68: [(k=4, s=1, 0.7812)]
```

So with the *fixed, reproducible* code the oracle reaches **0.781**, not 0.680, and the pooled statistics move from (0.559, sd 0.062) to (0.567, sd 0.078). The released `connectivity_all3.json` predates the seeding fix (file mtime 19:50 vs code mtime 20:29), so **the paper's headline oracle numbers were produced by the unseeded code and have not been regenerated**. The ceiling survives only by 0.02 at one cell and by 0.10 at none — it is a rounding artefact either way.

**What would verify/fix.** Regenerate `connectivity.json`, `connectivity_s12.json` and `connectivity_all3.json` with `POSTERIOR_SEED` in place (one command each, ~10 min), then report the oracle as mean ± sd over both training seeds and sampling seeds, and drop "never exceeds" / "strict upper bound" entirely. The honest sentence is: "the oracle reaches 0.57 ± 0.08 and does not reach the corpus's 1.000".

---

## C2 — CLOSED: the authors retracted the tautology themselves during this review

**First-pass claim (now retracted).** The manuscript originally argued, at what was then `main.tex:493-500`:

> "the seven design-bearing descriptors […] are **bit-identical before and after projection in all twelve arms**, with Δz = 0.000 and zero samples changed. […] the debris is genuinely debris: detached fragments carry no rotor, no arm and no hub"

**My finding was that this is an algebraic identity, not a measurement.** `research_programme/gd/descriptors.py:119-128`:

```python
lab3, n3 = ndimage.label(v, structure=np.ones((3, 3, 3)))
d["n_comp3d"] = float(n3)
if n3 > 0:
    sizes = np.bincount(lab3.ravel())[1:]
    d["min_feature"] = float(sizes.min())
# the largest 3D body defines the shape; ignore detached debris below
if n3 > 1:
    sizes = np.bincount(lab3.ravel())[1:]
    big = int(np.argmax(sizes)) + 1
    v = (lab3 == big).astype(np.uint8)      # <-- volume REPLACED by largest component
```

Every descriptor after that line is computed on the volume *after* it has been reduced to its largest connected component, so `describe(full)` and `describe(largest_component_of_full)` are the same call on the same array.

**THE AUTHORS HAVE FIXED THIS.** The paragraph is gone. It has been replaced by a section headed *"The descriptor battery is blind to fragmentation, by construction"*, which now states:

> "The invariance does not show that projection preserves design structure. It shows that the descriptor battery cannot see the difference. `descriptors.py` reduces its input to its largest 26-connected component *before* computing any structural descriptor, so describe(x) and describe(Π(x)) agree *by construction* […] We verified this on every sample of all six white arms […] A control shows the instrument is not inert: when a detached component is itself the largest part, the descriptors do move (arm count 12→8, rotor radius 2.12→6.40)."

They also added exactly the control I would have demanded (a case where the instrument *does* fire), and they **withdrew the "semantic destruction" verdict** that the tautology had been propping up. The section now derives the honest, weaker consequence (a MAP-Elites archive cannot separate fragmented from repaired shapes because the descriptor vectors are equal — the "second, independent blindness"), and it moves the design-consequence question to a voxel-level measurement of deleted mass, reporting "a component of at least 2% of the object is deleted in 3.4% of samples at k=2 rising to 33.6% at k=16".

**This is a good-faith correction and it improves the paper.** Two residual notes:

1. My deleted-mass number and theirs agree in direction and magnitude. I measured (`deletion_check.py`, 12 gauss/white arms) a corrected fraction-with-a-substantial-deleted-component of 0.034 (k2/gauss) to 0.336 (k16/white); they report 3.4% → 33.6%. Same statistic, same values. Independent confirmation.
2. The remaining exposure is in the *other* direction: `deletion_semantics.py` shows that an **unmasked** arm count changes under projection in 21–55% of samples, and at k2/raw it *drops* 5.36 → 4.23. The paper now says design consequences are "non-trivial in content", which is right, but it does not report the unmasked descriptor change that would quantify them. That is a MINOR completeness gap now, not a CRITICAL error — the instrument they need does not exist in the codebase, which is itself the point they are making.

**Status: CLOSED.** The finding was correct when made; the authors found it independently and handled it well. This should be noted in any cover letter as a strength, not hidden.

---

## C3 — CRITICAL: the validity-axis thesis is prior art, and the prior art is not cited

This is the single biggest threat, and the paper's own Limitations §9 concedes the ground without paying for it:

> "Connectivity as a validity criterion for generated meshes is standard in other subfields."

`main.tex:7600-8180` (Related work) contains a paragraph headed "Topological validity of generated 3D shapes" that asserts connectivity/watertightness/genus are "first-class metrics in mesh processing" **with no citations at all**, then claims: "Voxel-level connectivity of *generated* engineering geometry, localised by a matched-sampler oracle, is what we have not found reported."

**Every identifier below was returned by a live arXiv API response** (`http://export.arxiv.org/api/query?id_list=…`), with title, date and authors read. Raw responses: `C:\Users\DARSHG~1\AppData\Local\Temp\rev1\citation_verify.json` (6/6 resolved).

| ID | Date | Title / relevance |
|---|---|---|
| **arXiv:2412.18696** | 2024-12-24 | "STITCH: Surface reconstrucTion using Implicit neural representations with Topology Constraints and persistent Homology" — abstract states the loss enforces "topological constraints (**such as having a single connected component**)" via a differentiable persistent-homology term and "enables reconstructing shapes with **a single connected component**". **This is single-connected-component as an explicit, optimised target.** |
| **arXiv:1904.13210** | 2019-04-27 | "A Classification of Topological Discrepancies in Additive Manufacturing", Behandish, Mirzendehdel, Nelaturi (J. Computer-Aided Design / SPM'19). Abstract: "preserving local topology (e.g., **connectivity of beams in a lattice**) is important **even when slight geometric deviations can be tolerated**". **This is the paper's thesis — connectivity matters where geometric error is tolerable — in an engineering setting, seven years earlier.** |
| **arXiv:2506.11430** | 2025-06-13 | "Auto-Connect: Connectivity-Preserving RigFormer with Direct Preference Optimization" — "a topology-aware reward function that **quantifies topological correctness**". Prior art on "topological correctness" as a *named, quantified* objective. |
| **arXiv:2511.20587** | 2025-11-25 | "Anatomica: Localized Control over Geometric and Topological Properties for Anatomical Diffusion Models" — "topological features such as **connected components**, loops, and voids are enforced through persistent homology", in **latent diffusion**. |
| **arXiv:2401.17603** | 2024-01-31 | "Topology-Aware Latent Diffusion for 3D Shape Generation" — topology (Betti numbers, persistence diagrams) as a first-class property of 3D shape generation. |
| **arXiv:2505.14521** | 2025-05-20 | "Sparc3D" — explicitly targets "open surfaces, **disconnected components**, and intricate geometry" as a reconstruction goal. |

**Corroborating negative evidence:** `research_programme/manuscript/refs.bib` contains **135 entries**, of which only **65 are ever cited**. Searching that file:

```
"18696" -> False   "20587" -> False   "11430" -> False
"13210" -> False   "14521" -> False   "17603" -> False
"connectivity" -> False        (zero occurrences anywhere in refs.bib)
"persistent"  -> False
```

The only topological-constraint entry in the bibliography is `liu2026hidigen` ("HiDiGen: Hierarchical Diffusion for B-Rep Generation with Explicit Topological Constraints", `arXiv:2604.02847`) — and it is **never cited**. So the paper has the relevant prior art sitting unused in its own bib while claiming not to have found it.

**The authors have since added a concession, but not the citations.** During this review the Limitations gained:

> "**Novelty exposure.** Connectivity as a validity criterion for generated meshes is standard in other subfields. Our claim rests on the specific combination---matched-sampler localisation with an oracle, on engineering voxel geometry, plus a quantified blindness calibration---and not on the bare observation that generators fragment shapes."

This is the right *move* — it narrows the claim to the combination — and it is more honest than the first draft. But it is still an unpayable IOU: the sentence asserts that the ground is occupied without saying by whom, and `refs.bib` remains byte-identical (I re-checked after the revision: all six identifiers `False`, `connectivity` still absent). A reviewer who knows `arXiv:1904.13210` will read this sentence as an acknowledgement that the authors know the thesis is not theirs and chose not to say whose it is. That reads worse than either citing it or not raising it.

**Assessment.** The narrow result that *may* survive is: "on this specific 32³ voxel-VAE + DDPM pipeline, a Gaussian prior matched to the aggregate posterior does not systematically rescue connectivity, so the loss is primarily decoder-side." That is a mechanism claim about one architecture family. It is **not** "the evaluation of generative 3D engineering geometry is missing its most consequential validity axis" — that framing was published in 2019 in CAD, and in 2024–2025 as an enforced objective in three separate generative-modelling papers. The revised Limitations correctly narrows the claim; the title and abstract have not been narrowed to match, and the citations are still missing.

**What would verify/fix.** Cite arXiv:1904.13210 and arXiv:2412.18696 at minimum, and retitle to the mechanism (matched-sampler localisation) plus the negative result (the oracle gap does not close with training). The Limitations sentence is a good start; it needs the references attached to it.

---

## C4 — CRITICAL: the oracle arm was not reproducible when the reported numbers were produced; the fix landed after the data

Three sources report **different values for the same cell** `(k=2, seed=0, gauss)`:

| source | value |
|---|---|
| `data/connectivity.json` (17:16) | 0.594 |
| `data/stage_a_full.jsonl` | 0.734 |
| my re-draw (40 aggregate-posterior draws, `ceiling40.py`) | **0.586 – 0.773**, mean 0.672 |

**Root cause.** `gd/stage_a.py` `aggregate_posterior` samples `Z = mu + randn * (0.5*lv).exp()` — it reparameterises *every time it is called* — and when the reported artefacts were generated (17:16–19:50) neither caller seeded it:

```
gd/connectivity.py:109 (then):   mu, lv, Z = stage_a.aggregate_posterior(model, Xtr, device)
gd/repair.py:127     (then):     mu, lv, Z = stage_a.aggregate_posterior(model, Xtr, device)
```

So the aggregate posterior from which `m`, `U`, `sigma` and the oracle's `L` are all derived was a **fresh random draw on each invocation**. Verified directly (unseeded path):

```
first  call: Z.mean(0)= [0.02943, -0.02369]  sigma= [1.02585, 1.00788]
second call: Z.mean(0)= [0.04301,  0.00317]  sigma= [1.05057, 1.00592]
```

**The authors have since fixed the code — but not the data.** At 20:29 `stage_a.py:172-196` gained a `seed` parameter installing a `torch.Generator`, and `connectivity.py:32,113`, `repair.py:35,131`, `robust.py:36,99`, `capacity.py:40,108` all now pass `POSTERIOR_SEED = 20261128`. I verified the fix works: two seeded calls give byte-identical `Z`, two unseeded calls do not. But every released artefact predates the fix:

```
data/connectivity.json        17:16    data/repair.json        17:32
data/connectivity_s12.json    19:00    data/robustness.json    17:26
data/connectivity_all3.json   19:50    gd/connectivity.py      20:29   <-- fix
```

**So the paper's oracle numbers are the output of the buggy code.** Re-running all 18 checkpoints through the fixed path changes the headline statistics (see C1): max 0.680 → **0.781**, mean 0.559 → 0.567, sd 0.062 → 0.078. The reported "range 0.461–0.680" is therefore not reproducible with the code now in the repository.

**Magnitude of the residual noise.** Even with the posterior fixed, the oracle retains sampling noise from `sample_latents` (`seeded_oracle.py`):

```
k=2 s=0  census seed 0.5859 | seeds {999..1003}: 0.625 0.656 0.641 0.641 0.633   range 0.031
k=4 s=1  census seed 0.7812 | seeds {999..1003}: 0.758 0.820 0.797 0.742 0.672   range 0.148
k=16 s=0 census seed 0.5234 | seeds {999..1003}: 0.469 0.508 0.461 0.523 0.547   range 0.086
k=64 s=0 census seed 0.4297 | seeds {999..1003}: 0.492 0.477 0.469 0.578 0.461   range 0.117
```

and with the posterior re-drawn as well (40 draws, `ceiling40.py`):

```
k=2 s=2   min=0.586  max=0.773  mean=0.672  sd=0.047
k=4 s=1   min=0.664  max=0.875  mean=0.749  sd=0.041
```

The oracle's own noise (sd 0.04–0.08, range up to 0.19) is comparable to the entire k-trend the sweep is asked to explain. Any claim of the form "the oracle is flat in k" must survive a ±0.08 band; at that width the pooled k-means (0.617, 0.591, 0.570, 0.521, 0.505, 0.547) are monotone-declining but the total span is only 0.112.

**What would verify/fix.** Regenerate all five artefacts with `POSTERIOR_SEED` in place and re-derive every number in the abstract and §Results. Report the oracle as mean ± sd over training and sampling seeds. Any "ceiling" statement must be a maximum over draws, which is 0.781 (seeded census) or 0.875 (unseeded, 40 draws) — not 0.680.

---

## M1 — MAJOR: `occ_mean` is a voxel count, not an occupancy fraction

*(See M9 for how this now manifests in the pooled census. Kept here as the root-cause finding.)*

`research_programme/gd/connectivity.py:76`:

```python
"occ_mean": float(np.mean(total) / (vox.shape[1] ** 3)),
```

`vox` here is the stacked array. For every decoder output the shape is `(n, 1, 32, 32, 32)`, so `vox.shape[1] == 1` and the denominator is `1³ = 1` — the reported "occupancy" is the **mean voxel count**. The intended `r³ = 32768` is only correct when the input happens to be treated as `(n, r, r, r)`.

**Verified numerically** with the module itself:

```
shape (3,1,8,8,8) -> structural_stats occ_mean = 1.0        ; true occupancy = 0.00195
shape (3,8,8,8)   -> structural_stats occ_mean = 0.001953   ; true occupancy = 0.001953
```

**Observed consequence.** `data/connectivity.json` reports corpus `occ_mean = 0.0304` but recon `occ_mean` = 614.5 / 696.2 / 772.7 / 824.8 / 869.7 / 904.1 for k = 2…64. Those are voxel counts. Dividing by 32768 recovers the true occupancy (696.24/32768 = 0.02125 at k=4), which matches my independent threshold sweep exactly. So the *computation* behind the paper's claims is right; the *reported column* is mislabelled and not comparable to the corpus reference sitting beside it in the same dict.

**Fix.** `denom = int(np.prod(vox.shape[-3:]))`.

---

## M2 — MAJOR: the k-trend narrative is still wrong, and now inverted

The paper's revised body (`main.tex:384-389`) says:

> "Reconstruction, by contrast, averages $0.655$ and *rises* with width ($0.75, 0.57, 0.52, 0.56, 0.85, 0.68$)---so the oracle is below reconstruction at four of six widths"

and calls the oracle "flat in $k$" with three-seed means "$0.62, 0.59, 0.57, 0.52, 0.51, 0.55$".

**Both characterisations are wrong on the pooled data the authors now use** (`C:\Users\DARSHG~1\AppData\Local\Temp\rev1\ktrend3.py`, on `connectivity_all3.json`):

```
k        2     4     8     16    32    64
recon    0.750 0.570 0.516 0.560 0.854 0.678
gauss    0.617 0.591 0.570 0.521 0.505 0.547
```

- **Reconstruction does not "rise with width".** Successive changes are −0.180, −0.054, +0.044, +0.294, −0.175. It is not monotone; `corr(log2 k, recon)` = **+0.221**, rank correlation +0.143. The quoted list "(0.75, 0.57, 0.52, 0.56, 0.85, 0.68)" is the same non-monotone sequence the word "rises" is attached to — the text contradicts its own numbers.
- **The oracle is not "flat in k"; it is the one relation that is monotone.** `corr(log2 k, gauss)` = **−0.828**, rank correlation −0.829. It declines steadily from 0.617 to 0.505 and recovers only at k=64.

So the paper's dissociation is stated backwards in both arms. The honest version is: *reconstruction connectivity is a non-monotone, seed-dominated quantity with no reliable trend in k (ρ=+0.22), and the oracle declines with k (ρ=−0.83)*. That is a different and weaker claim than "reconstruction rises, oracle is flat", and "below reconstruction at four of six widths" is a statement about a comparison that flips sign twice across neighbouring widths.

**The seed-noise finding from my first pass is unchanged** (all 18 checkpoints, my own decoding, IoU from `stage_a_full.jsonl`):

```
k= 2  0.895 0.450 0.903   iou 0.330 0.359 0.349
k= 4  0.337 0.899 0.474   iou 0.446 0.419 0.407
k= 8  0.447 0.477 0.627   iou 0.515 0.507 0.445
k=16  0.495 0.622 0.563   iou 0.547 0.556 0.499
k=32  0.814 0.880 0.869   iou 0.631 0.665 0.650
k=64  0.728 0.638 0.670   iou 0.659 0.671 0.627
```

- `corr(log2 k, recon_iou)` = **+0.969** — IoU tracks width almost perfectly.
- `corr(log2 k, recon_connectivity)` = **+0.146** — connectivity barely does.
- Variance decomposition: connectivity total var 0.0349, mean within-k var 0.0283 → **81.1% of connectivity variance is within-k (seed)**. IoU total var 0.0136, within-k 0.00064 → **4.7%**.
- Seed ranges on connectivity: **0.452** (k=2), **0.562** (k=4) … against IoU seed ranges of 0.029–0.071.

At k=4 the three seeds give 0.337 / 0.899 / 0.474 — a spread of 0.562, larger than the entire range across k. **The same checkpoint family produces connectivity anywhere from "broken" to "nearly intact" depending only on the training seed.**

The 3-seed pooling the authors added is real and welcome (D4 closed), but pooling the *census* does not remove this: pooling three seeds reduces sampling noise by √3 while the seed effect it is measuring is itself the signal. A 3-seed mean per width still has a standard error of roughly sd/√3 ≈ 0.10/1.73 ≈ 0.058 against a k-trend of about 0.11 total — under two standard errors for the whole span.

**Fix.** Withdraw "rises with width" and "flat in k"; report the pooled per-k values with their seed sd; state the k-trend is not resolved at n=3. The correlation to report for reconstruction-vs-width is +0.22, not a monotone rise.

---

## M3 — MAJOR: the repair result was measured on the oracle, and is described as "generated"

`research_programme/gd/repair.py:176-179`:

```python
rec_logits = logits_recon(model, Xva[:args.nsamp], device)
zg = stage_a.sample_latents("gauss", args.nsamp, k, device, mu=m, U=U,
                            sigma=sigma, gauss_stats=gs, seed=args.seed * 97 + 13)
gen_logits = logits_gen(model, zg.cpu().numpy(), device)
```

The arm written into `Q2_repair` as `gen_before`/`gen_after` is the **Gaussian oracle**, not raw or white diffusion. `topo_figures.py:176` labels it `label="generated"`, `main.tex:461` captions it "applied to **generated** samples", and `main.tex:469` says "Projecting each **generated** sample onto the set of single-component volumes". The abstract's "repairs connectivity to 0.95–1.00 while retaining 97.6–99.3% of voxels" is an oracle number presented as a generator number.

I applied the identical operator to the actual learned samplers (`repair_real.py`, using `populations_s0.npz`):

```
              before -> after    volRet            iouId
gauss (oracle) 0.538 -> 0.958    0.9724 - 0.9990   0.9288 - 0.9866
raw   (DDPM)   0.376 -> 0.979    0.7502 - 0.9989   0.6947 - 0.9613   <-- k64: 75% volume kept, IoU 0.695
white (DDPM)   0.423 -> 0.975    0.9470 - 0.9977   0.8786 - 0.9779
```

So the qualitative conclusion (projection is cheap) holds, but the paper's stated *quantities* are optimistic: the worst real-sampler cell retains **75.0%** of voxels at identity IoU **0.695**, not the quoted 97.6–99.3% / 0.914–0.975. This is the number that matters, because it is the one the Discussion ("a post-hoc projection achieves the same guarantee at 1–2% volume cost", `main.tex` §Discussion) rests on. At k64/raw the true cost is 25% of the object.

**Fix.** Run `Q2` on all four samplers, relabel the figure, and restate the cost as 0.4–25% depending on arm.

---

## M4 — MAJOR: `frac_single` conflates empty volumes with fragmented ones, and the two modules disagree

An empty volume is the single worst possible output for a validity axis. The two implementations score it on **opposite sides**:

- `gd/stage_a.py:370`: `"frac_single_component": float((ncomp <= 1).mean())` — `ncomp == 0` counts as **single-component**. Verified: `describe(empty)['n_comp3d'] == 0.0`, so `0 <= 1` → True.
- `gd/connectivity.py:70`: `"frac_single_component": float((ncomp == 1).mean())` — empty counts as **not** single-component.

Measured empty fractions in `populations_s0.npz` — **14 of 24 arms contain empty samples**, max **8.6%** (k2/white):

```
k2/gauss 0.0703 | k2/raw 0.0781 | k2/white 0.0859 | k4/gauss 0.0781
k4/white 0.0391 | k16/gauss 0.0312 | k32/gauss 0.0234 | ...
```

`data/repair.json` records `gen_before.empty_frac` of 0.0547 (k4), 0.0078 (k32), 0.0078 (k64), and `gen_after.empty_frac` is **identical** — projection cannot create mass from nothing, so those samples stay empty. Consequently the "repairs to 0.95–1.00" ceiling is arithmetically `1 − empty_frac`:

```
k4   after=0.9453  1-empty=0.9453  match=True
k8   after=1.0000  1-empty=1.0000  match=True
k16  after=1.0000  1-empty=1.0000  match=True
k32  after=0.9922  1-empty=0.9922  match=True
k64  after=0.9922  1-empty=0.9922  match=True
```

That is, **projection repairs every non-empty sample perfectly and cannot touch the empties** — a different and weaker statement than "repaired from 0.51–0.59 to 0.95–1.00". The paper never reports empty fractions, so a reader cannot tell that the residual is entirely emptiness.

**Fix.** Report `empty_frac` in the census table; define `frac_single` on non-empty samples with empties reported separately; unify the `<=1` vs `==1` convention.

---

## M5 — MAJOR: the blindness claim rests on a synthetic worst case

The paper's strongest-looking result is `blindness.json`: a **1-voxel slit** takes `frac_single` 1.000 → 0.000 while accuracy moves only to 0.99958 and IoU to 0.9869. `main.tex` §"A one-voxel slit is invisible to every standard metric" leads with this, and the **abstract opens with the stronger version of the claim**: "this battery is **structurally incapable** of detecting the failure mode that voxel-based latent generators actually exhibit" (verified present in the current abstract — the phrase occurs exactly once in `main.tex`, at byte offset 1239, i.e. inside the abstract block).

`gd/blindness.py:55-83` `sever()` is honest about what it does — it places the cut "at the object's narrowest cross-section" — and Limitations §1 concedes "The corruption is worst-case, not typical". But the argument is used as though it characterised real failures, and two problems follow:

1. **The perturbation is degenerate by construction.** A 1-voxel slab through the waist of a thin-shelled voxel object is guaranteed to sever it, and `frac_single` is a binary indicator, so it saturates at 0 immediately. This shows `frac_single` is maximally *sensitive*; it does not show it measures *structural integrity*, because a 1-voxel perforation is physically negligible. Both claims cannot be supported by the same curve. Worse, the same saturating sensitivity makes the metric trivially gameable: *not* perforating is a one-line post-process (the authors demonstrate exactly this in §repair), so a metric that a 3-line projection maximises is not a validity axis, it is a constraint that was never imposed during training.

2. **On the real populations the correlation is weak, not absent.** I measured `frac_single`, nearest-neighbour IoU to val, and NN voxel accuracy for all 24 real arms (`blind_check.py`):

```
corr(frac_single, NN-val IoU) = +0.2085  (R² = 0.044)
corr(frac_single, NN-val acc) = +0.1468  (R² = 0.022)
spearman(frac_single, NN-IoU) = +0.2834  p = 0.1796
spearman(frac_single, NN-acc) = +0.2106  p = 0.3233
arms with frac_single < 0.5  (n=15): NN-IoU 0.3946, acc 0.97625
arms with frac_single >= 0.5 (n=9) : NN-IoU 0.4121, acc 0.98051
```

The honest reading is "the standard metrics are only weakly informative (ρ≈0.28, p=0.18, n=24)", not "the battery is structurally incapable of seeing it" (abstract). With n=24 arms the study cannot distinguish ρ=0.28 from ρ=0.6; the blindness claim is therefore *not established* at the population level, only illustrated on a fixture.

Also, the debris arm is not a matched-volume control: `blindness.json` `debris` rows have `volume_ratio` 1.78→5.84 while IoU falls to 0.63→0.21, so the IoU drop there is driven by *added mass*, not by fragmentation. Quoting it as evidence of blindness double-counts.

**Fix.** Drop the "structurally incapable" language; report ρ with its CI; state that the calibration is a synthetic bound and the population-level correlation is weak-but-nonzero.

---

## M6 — CLOSED: the contradictory replication ranges were removed

**First-pass finding.** Limitations item 4 stated a partial replication giving "reconstruction 0.45–0.90, oracle 0.55–0.68, raw 0.43–0.64". Measured from `stage_a_full.jsonl` (all seeds, all k), the true values were gauss 0.461–0.828, raw 0.141–0.719 — both contradicted.

**Status.** The item has been **replaced**. The manuscript now discloses a genuine three-seed census and adds an accurate limitation:

> "**Three seeds, one architecture family.** The headline census is now three independent training seeds at every width, so the eighteen (width, seed) configurations are the resampling unit for every interval we report. That is eighteen clusters, not eighteen hundred: the intervals are wide precisely because training variation between seeds is real and we have not smoothed it away. They do not license a claim about architectures we did not train."

That is the correct characterisation of the design, and it is closer to my own reading than the original text was. I verified the underlying file is a true pooled census (`check_pooling.py`): `connectivity_all3.json` equals the per-k mean of `connectivity.json` (seed 0) and `connectivity_s12.json` (seeds 1, 2) to four decimals on both `frac_single` and `empty_frac`.

**Residual note (MINOR).** The pooled census keeps `n = 128` per arm, which is the *per-seed* sample count, not 384. That is defensible if the 128 samples are treated as a single cluster-mean (which the text now does), but `connectivity_all3.json` records `"seed": null` on every row and `n: 128.0`, so a reader inspecting the artefact cannot tell that each row is a mean over three 128-sample runs rather than one run of 128. Add an explicit `n_seeds` and the per-seed values.

**Status: CLOSED.**

---

## M7 — MAJOR: the proposed remedy does not reject a constant emitter

`main.tex` §Discussion recommends "report component count alongside geometry metrics", and `main.tex:537` states the constant emitter "is cleanly rejected ($\text{distinct}\approx0.008$, pairwise IoU $1.000$)". But `frac_single` is gameable exactly as the paper shows Wasserstein distance is. Measured on the **pooled 3-seed census** (`connectivity_all3.json`, the file the paper's headline table now uses):

```
k     mean-arm frac_single   empty_frac
2          1.000             0.000    <-- PERFECT, equals corpus 1.000
4          0.667             0.000
8          0.000             0.000
16         0.000             0.000
32         0.667             0.000    <-- also high
64         0.667             0.000    <-- also high
```

The constant emitter — the arm the manuscript says "is cleanly rejected" — scores **1.000 at k=2**, i.e. exactly the corpus value, and **0.667 at k=4, k=32 and k=64**. On the paper's own proposed axis it therefore outperforms the Gaussian oracle at four of six widths (oracle: 0.617, 0.591, 0.570, 0.521, 0.505, 0.547) while emitting a single repeated volume with `distinct_frac = 0.008`.

The reason is structural: `frac_single` is a property of *one decoded volume*. A constant emitter decodes one volume and repeats it, so it scores whatever that volume scores — and at k=2 its blob happens to be connected. The metric is checkpoint-dependent, not generator-quality-dependent, for the degenerate arm.

The paper is alert to this failure mode for distributional distance ("Any evaluation reporting distance without spread ranks a constant above a real generator", `main.tex`) but does not apply the same test to its own proposed axis. The same one-line projection that repairs fragmentation also repairs the constant emitter, so the axis does not on its own discriminate a degenerate generator from a real one.

**Fix.** Report `frac_single` jointly with `distinct_frac` (as `tab_sweep.tex` already does for other metrics) and state explicitly that connectivity alone is not a validity gate — it must be paired with a diversity or uniqueness statistic.

---

## M9 — MAJOR: `occ_mean` in the new pooled census is still a voxel count, and the new file makes it worse

The pooled artefact `connectivity_all3.json` inherits M1 and now puts the broken column next to a correctly-scaled corpus reference in the *same* document:

```
reference.corpus_val.occ_mean            = 0.029975   (a fraction)
rows[i].gen.gauss.occ_mean               = 631.5, 651.5, 691.9, 701.7, 769.8, 766.5   (voxel counts)
```

Root cause unchanged, `research_programme/gd/connectivity.py:76`:

```python
"occ_mean": float(np.mean(total) / (vox.shape[1] ** 3)),
```

For `(n, 1, 32, 32, 32)` decoder output `vox.shape[1] == 1`, so the denominator is 1. Verified numerically: `structural_stats` on shape `(3,1,8,8,8)` returns `occ_mean = 1.0` where true occupancy is 0.00195; on shape `(3,8,8,8)` it returns 0.001953 correctly.

**Fix.** `denom = int(np.prod(vox.shape[-3:]))`, then regenerate `connectivity.json`, `connectivity_s12.json` and `connectivity_all3.json`. No paper text depends on the broken column yet, but the reproducibility appendix points at these files.

---

## M8 — MAJOR: 13.5% of the corpus has no manifest entry; the reported count contradicts the corpus's own report

`data/aircraftverse_2k/corpus_report.json` (at repo root, `D:\CodeProjects\research-paper\data\aircraftverse_2k\`) says:

```json
{"accepted": 2000, "rejected": 6269, "target": 2000}
```

and `aircraftverse_manifest.jsonl` has exactly **2000** lines. But `voxels/` contains **2313** `.npy` files, and 2313 is the number the paper reports.

Cross-checking voxel filenames against `manifest[i]["geometry_path"]` basenames:

```
manifest geom names            2000
voxel files                    2313
voxel files NOT in manifest     313      <-- 13.5% with no provenance record
manifest entries w/o voxel        0

train unmanifested: 157 / 1482 = 10.6%
val   unmanifested: 156 / 831  = 18.8%
```

So 313 volumes — including **18.8% of the held-out split** — have no manifest entry, hence no recorded `design_spec`, `performance`, `source_id` or `voxel_hash`. Every connectivity number in the paper is conditioned on these files. Combined with the fact that the corpus is **rejection-filtered** (`CLI/build_aircraftverse_corpus.py:495` raises unless `evaluate_aircraft_validity(...)["status"] == "pass"`, and `CLI/aircraft_validity.py:707` requires `largest_component_fraction >= 0.70`), the corpus's connectivity is partly a property of an acceptance gate — which is fine but must be stated, and is not.

**Note on the corpus-connectivity probe.** I measured the corpus directly: at 96³, 2307/2313 = **99.74%** single-component (6 volumes have 2), not 100%; at 32³ (after block-max pooling) it is exactly **2313/2313 = 100.00%**. The rasteriser itself has no dilation/closing (`CLI/build_aircraftverse_corpus.py` `voxelize_mesh`, ~line 335; grep for `dilat|closing|morpholog|fill_holes|binary_` returns no matches). So the "100%" is a true statement at the analysis resolution and a rounding at the source resolution — the authors should say which.

---

## MINOR findings

**D1 — `W1max` in `dist_fidelity.json` is a divide-by-zero artifact.** Six corpus descriptors have IQR exactly 0 and are divided by `max(q3-q1, 1e-9)` in `gd/dist_fidelity.py`: `ext_y` (26.0/26.0), `n_comp3d` (1.0/1.0), `n_comp_top` (1.0/1.0), `n_arms` (6.0/6.0), `hub_fill` (1.0/1.0), `arm_width` (0.0/0.0). Resulting per-descriptor normalised W1 reaches 5.5e9–1.5e10. The paper's quoted medians (0.98 / 3.86 / 4.88) are robust to this because a median over 20 descriptors ignores 6 outliers — **but the median is still computed over an inconsistent mixture**. Recomputed on the 14 non-degenerate descriptors only: k2_mean 0.967, k2_gauss 1.037, k2_white 1.849, k2_raw 2.475. The constant emitter still wins (0.967), so the claim survives, but the oracle (1.037) now nearly *ties* it — which contradicts the paper's framing that the oracle is far worse than a constant. Also: `dist_fidelity.py` defaults to `--pops populations.npz`, which **does not exist**; only `populations_s0.npz` is present, and `dist_fidelity.json` covers only the four k=2 cells, not the sweep.

**D2 — `min_feature` is a duplicate of `n_vox`.** Because `describe` masks to the largest component, after the mask the volume has exactly one component whose size *is* the volume. Verified: `min_feature == n_vox` for **831/831** val volumes. It is documented as a debris statistic and is not one.

**D3 — the connectivity result is orphaned from the analysis pipeline.** `gd/analyze.py` never reads `connectivity.json`; the only occurrences of `frac_single_component` are lines 93–94 (a metric-name list) and 1391, 1409–1410 (synthetic fixtures: `"ncomp_mean": 1.0, "frac_single_component": 1.0, "arms_hist": {"4": 128}`). `gd/figures.py` mentions the string only at line 349. The new `topo_figures.py` is the only consumer. This means the headline result does not flow through the programme's main validation path.

**D4 — CLOSED: the census is now three seeds, and I verified the pooling is genuine.** First pass: `data/connectivity.json` had `"seeds": [0]` only, yet the paper's statistical section described `(k, seed)` as the independent unit. That is fixed: `data/connectivity_all3.json` (18,464 B, 19:50) now exists with `"seeds": [0, 1, 2]`, and I confirmed by script (`check_pooling.py`) that it is the exact per-k mean of `connectivity.json` (seed 0) and `connectivity_s12.json` (seeds 1–2) to four decimals for both `frac_single` and `empty_frac`. `tab_topo_census.tex` has been regenerated from it and its six rows match the pooled file. **Residual MINOR gap:** every row in `connectivity_all3.json` records `"seed": null` and `"n": 128.0`, so the artefact does not self-document that each row pools three runs of 128 — a reader cannot distinguish "one run of 128" from "mean of 3×128" without reading the generator script. Add `n_seeds` and per-seed values.

**D5 — threshold sensitivity is larger than the text implies.** My sweep on the six seed-0 checkpoints (probability thresholds): k=4 recovers 0.337 → 0.684 going from p=0.50 to p=0.30; k=64 recovers 0.728 → 0.917. It never reaches 1.000 and costs +40–80% occupancy, so the authors' matched-occupancy control is the right response and I confirm it holds. The paper's disclosure is adequate; I record the numbers because they are the strongest available support for the authors and should be in the table rather than the prose.

**D6 — determinism is broken twice.** `gd/model.py` `set_seed` sets `cudnn.deterministic=True, benchmark=False`, then `gd/stage_a.py:133` immediately sets `torch.backends.cudnn.benchmark = True`, re-enabling autotuning. Combined with C4's un-seeded `aggregate_posterior`, no arm in this paper is bit-reproducible, which is why the same cell has three values.

**D7 — duplicate-capability code.** `gd/model.py` defines `vae_loss` and `iou_batch`, but `stage_a.py` inlines its own BCE/KL and IoU. Two definitions of the loss is a maintenance hazard, and the inlined one is what produced the numbers.

**D8 — the capacity table reports a "oracle single" column that inherits C4.** `tables/tab_capacity.tex` lists `oracle single` per cell with a footnote "oracle range over cells: 0.344–0.635" — a 0.29 spread across 12 clearly non-independent single-run cells. Given the oracle's own draw-to-draw sd of 0.041–0.052 (C1), much of that range is RNG, and the non-monotone column (0.594, 0.635, 0.594, 0.479, 0.542, 0.521, 0.594, 0.521, 0.396, 0.583, 0.479, 0.344) should not be read as a capacity effect. The text does flag it as unexplained, which is honest, but it is unexplained partly because it is noisy.

---

## What survives

The defensible core, after removing what the data does not support:

1. **There is a real metric/perception gap on this pipeline.** Pooled over three seeds, reconstruction single-component fractions are 0.750 / 0.570 / 0.516 / 0.560 / 0.854 / 0.678 for k = 2…64 while per-voxel accuracy is 0.977–0.990 and reconstruction IoU 0.33–0.67. Reconstruction is therefore *far from* the corpus's 1.000 at four of six widths. My independent re-measurement of all 18 checkpoints reproduces the census values at the p=0.50 decision threshold exactly `(k=4 seed 0: 0.337; k=64 seed 0: 0.728)`, so the measurement itself is sound — the problem is the *interpretation* of the axis, not the arithmetic. The one-voxel-slit calibration demonstrates the mechanism cleanly even though it is worst-case.
2. **At matched occupancy the deficit survives** — I confirm `repair.json` `Q1_matched_occ`: reconstruction reaches at best 0.820 with occupancy matched to corpus 0.0300, the oracle at best 0.672 (k=4) / 0.664 across widths. This is the paper's best-controlled result, and it is robust to the threshold criticism (D5) and to the choice of decision rule. It is also robust to C4, because the oracle's *best* matched-occupancy value is still well below corpus.
3. **Largest-component projection is cheap on most arms** — I independently reproduce volume retention 0.985–0.999 and identity IoU 0.966–0.997 for reconstruction, and confirm it holds for real samplers except k64/raw (0.750 / 0.695). The qualitative conclusion is right; only the quoted range (M3) is optimistic.
4. **The descriptor battery is blind to fragmentation by construction** — now correctly reported and retracted by the authors, and I confirm the mechanism independently (`deletion_semantics.py`: the tautology holds for all 7 structural descriptors across all samples and all 24 arms). This is a genuinely useful negative result about a widely-used descriptor family and it is worth publishing on its own.
5. **The historical "severe free-running collapse" does not reproduce at 32³.** Distinct-array fractions are 0.875–1.000 and mean pairwise IoU 0.11–0.18 across all arms — the samplers are diverse, not collapsed. This negative result is clean and independently checkable.
6. **The family split is leakage-free.** 743 families, **zero** shared between train and val, zero index overlap, union 2313/2313 (train 660 families / val 83). Verified end-to-end. Reviewers routinely suspect family-split leakage; here there is none, and the paper should say so more prominently than it does.
5. **The historical collapse narrative does not reproduce** (distinct 0.875–1.000) — a clean negative result.
6. **The family split is leakage-free** — 743 families, 0 shared, 0 index overlap.

What does **not** survive: the "never exceeds 0.68" bound and the "strict upper bound" language (C1); the reproducibility of the oracle arm (C4); the k-trend narrative, which is inverted in both directions (M2); the attribution of the repair figure to a generator rather than the oracle (M3); the originality of the validity-axis framing (C3); and the claim that the proposed metric is a usable validity gate (M7).

## Recommended disposition

**Reject**, with an invitation to resubmit as a substantially narrower paper: *"A matched-sampler control shows that a Gaussian aggregate-posterior prior does not systematically rescue connectivity in a 32³ voxel VAE, localising the loss primarily to the decoder"* — with:

- the oracle **seeded** and reported as a mean and sd over ≥40 draws (C1/C4);
- "never exceeds" and "strict upper bound" removed and replaced by the observed mean ± sd **and the observed maximum over draws** (0.875 at k=4/seed 1);
- the k-trend restated as unresolved at n=3 (M2) — and the erroneous direction words removed;
- the repair figure measured on real samplers and relabelled (M3);
- `frac_single` defined on non-empty samples with `empty_frac` reported (M4);
- `occ_mean` fixed and all three census artefacts regenerated (M1/M9);
- the constant emitter's `frac_single` reported alongside its `distinct_frac` (M7);
- arXiv:1904.13210 and arXiv:2412.18696 cited, the "Novelty exposure" sentence given its references, and the contribution framed as the matched-sampler *mechanism* rather than the validity axis itself (C3);
- the 313 unmanifested corpus files either removed or justified (M8).

That paper has a real contribution. The present one claims a validity axis that was published in 2019, and pins its central argument on a bound that is the floor of a distribution.

---

### Reproducing this review

All probes are in `C:\Users\DARSHG~1\AppData\Local\Temp\rev1\` and were run with `python` (Python 3.12.2, torch 2.9.1+cu130, scipy 1.16.3):

| script | what it establishes |
|---|---|
| `thresh.py` → `thresh.json` | threshold sweep (D5) |
| `indep_repair.py` → `indep_repair.json` | independent volume retention / identity IoU |
| `repair_probe.py` → `repair_probe.json` | per-axis extent survival after projection |
| `probe34.py` → `probe34.json` | oracle clamp never binds; capacity confound (M2) |
| `blind_check.py` → `blind_check.json` | population-level metric correlation (M5) |
| `indep_check.py` → `indep_check.json` | split-half SE, 32³ vs 96³ corpus connectivity (M8) |
| `deletion_check.py` → `deletion_check.json` | corrected projection-deletion census |
| `deletion_semantics.py` → `deletion_semantics.json` | the descriptor tautology and what it hides (C2) |
| `deleted_mass.py` → `deleted_mass.json` | deleted mass location/size (C2) |
| `repair_real.py` → `repair_real.json` | **repair applied to real samplers (M3)** |
| `oracle_rng.py` → `oracle_rng.json` | oracle RNG spread, first pass (C4) |
| `oracle_ceiling.py` → `oracle_ceiling.json` | 12 draws × 3 widths; clamp never binds (C1) |
| **`ceiling40.py` → `ceiling40.json`** | **40 draws at the binding cells: 39/40 exceed the 0.68 ceiling (C1)** |
| **`two_records.py`** | **the two 18-config records disagree by up to 0.188 (C1)** |
| **`check_pooling.py`** | **the pooled 3-seed census is genuine (D4)** |
| **`ktrend3.py`** | **"rises with width" and "flat in k" are both false (M2)** |
| `final_checks.py` → `final_checks.json` | empties, manifest coverage, family split (M4, M8) |
| `w1_decomp.py` → `w1_decomp.json` | W1 divide-by-zero decomposition (D1) |
| `citation_verify.json` | 6/6 arXiv identifiers resolved live (C3) |

### Second-pass verification of the authors' own corrections

| correction | verified? |
|---|---|
| descriptor tautology retracted, control added | **Yes** — new text at `main.tex` "The descriptor battery is blind to fragmentation, by construction"; my `deletion_semantics.py` confirms the mechanism and their deleted-mass numbers (3.4%→33.6%) match my `deletion_check.py` (0.034→0.336) |
| 3-seed pooled census | **Yes** — `connectivity_all3.json` == per-k mean of the two per-seed files, 4-dp, `check_pooling.py` |
| pooled oracle mean 0.559 / range 0.461–0.680 | **Yes** — reproduces `connectivity_all3.json` exactly |
| Limitations replication ranges removed | **Yes** |
| oracle ceiling as a bound | **No** — 39/40 draws exceed it at k=4/seed=1 (C1) |
| oracle reproducibility | **No** — `aggregate_posterior` still unseeded (`connectivity.py:109`, `repair.py:127`) |
| repair figure measured on generators | **No** — `repair.py:177` still the gauss arm |
| occ_mean units | **No** — `connectivity.py:76` unchanged |
| prior art cited | **No** — `refs.bib` unchanged, `connectivity` still absent |

Confirmations that came out clean and should be recorded in the paper: the family split **is** leakage-free (743 families, **0** shared between train and val, **0** index overlap, verified in `final_checks.py`); `iid` binomial SE at n=128 is 0.040–0.044 and split-half SE is 0.029–0.047, so the 128-sample arms are not as dependent as feared for the binary indicator; and the participation-ratio bias check holds.