# Round 5 — ten-voice review, consolidated

Ten reviewers with distinct expert personas read `manuscript/main.tex` independently and
returned a structured verdict each. Their raw outputs are in `reviews/round5/A1…A10.review.{json,md}`.
This document folds them into one table, records what I re-measured myself before believing it,
and assigns a disposition to every finding.

**Round outcome: 10 dispatched, 10 returned, 0 missing. Unanimous `major-revision`.**
66 findings in total: **14 critical, 38 major, 14 minor.**

## The reviewers

| id | persona | the question that persona exists to ask |
|----|---------|------------------------------------------|
| A1 | rotorcraft engineer, 30 years industry | does this look like what we build, and would I act differently after reading it |
| A2 | fixed-wing conceptual-design lead | does the title borrow credibility my domain has not earned |
| A3 | generative-modelling researcher | is the "matched" comparison actually matched |
| A4 | applied topologist | is "connected" defined, and does the proposition need assumptions it never states |
| A5 | reproducibility auditor | can I change a load-bearing sentence and still get a green build |
| A6 | programme auditor | does the paper honour the plan it was commissioned under |
| A7 | journal editor | is this a pleasure or a slog |
| A8 | devil's advocate | is a careful negative result a contribution or a complaint |
| A9 | statistician | does the interval's unit match the sentence's claim |
| A10 | referee two, generalist | after one reading, can I state the claim and is it supported |

## The four findings that change the paper

### R5-1 (critical, A6) — the commissioned objective is invisible

`GOAL.md:24-28` commissions *The Identifiability Gap*: measured intrinsic dimension against
learned latent dimension, a predictive collapse diagnostic, and a feasible-by-construction
parameter-space alternative under matched budgets against latent diffusion / VAE / retrieval /
random / procedural. The manuscript contains zero occurrences of "retrieval", "procedural
baseline", "parameter-space", "grammar", "pivot" or "planned". The pivot is recorded in
`decisions.md` D16 — a well-reasoned decision — but nothing in the paper tells a reader a plan
existed or that the objective moved.

**Re-measured before believing.** A6 also claims the paper's "we did not run that comparison"
(`main.tex:2117`) is contradicted by shipped data. Verified: `data/stage_b.jsonl` holds three
grammar records at `dim: 49`, n = 128 each:

| seed | distinct_frac | occ_mean | ncomp_mean | frac_single |
|---|---|---|---|---|
| 0 | 1.000 | 0.05969 | 1.094 | **0.984375** |
| 1 | 1.000 | 0.05521 | 1.219 | **0.968750** |
| 2 | 1.000 | 0.05793 | 1.219 | **0.953125** |

So the feasible-by-construction arm *was* built and sampled, and its connectivity beats the
VAE's own reconstruction. **But it is not occupancy-matched**: 0.055–0.060 against a corpus
0.0130 is a factor of **4.3×**. That is exactly the confound §6.3's matched-occupancy control
exists to neutralise, so the grammar numbers cannot be quoted as a like-for-like win without a
matched-occupancy variant. Both statements go in the paper: the arm exists, and its occupancy
is unmatched.

### R5-2 (critical, A10; major, A4) — "no rescaling of accuracy recovers it" is false as written

`main.tex:1009-1010` says accuracy and connectivity "are not differently *calibrated*; they are
differently *shaped*, and no rescaling of accuracy recovers the missing sensitivity."

**Re-derived independently** from the paper's own Table 4 row (N = 32,768, occupancy 0.02998,
so |B| = 982.38 voxels, m = 1, FP = 0):

| quantity | value | loss | loss / accuracy-loss |
|---|---|---|---|
| accuracy | 0.99996948 | 3.05e-05 | 1.0 |
| IoU | 0.99898207 | 1.02e-03 | **33.36** |
| recall | 0.99898207 | 1.02e-03 | 33.36 |
| Dice | 0.99949078 | 5.09e-04 | 16.7 |
| precision | 1.00000000 | **0** | **0** |
| specificity | 1.00000000 | **0** | **0** |

With FP = 0, IoU = 1 − m/|B| = 1 − (m/N)/occupancy, so **IoU is exactly the rescaling of
accuracy by 1/occupancy** — 33.36× here, and A10's arithmetic reproduces the paper's own
0.99960 and 0.9870. The sentence is wrong.

**But A10's conclusion is also incomplete.** The ratio is *constant* in m (verified at
m = 1, 0.1, 0.01, 0.001 — 33.4 throughout), so IoU still goes to zero as the defect shrinks; it
never acquires O(1) sensitivity. And precision and specificity are *exactly* 1 at every
magnitude — zero sensitivity, not merely small. The correct statement is therefore sharper than
either the paper's or A10's:

> The family splits in two. Every volume-normalised member — accuracy, IoU, Dice, recall —
> loses sensitivity as O(m/N); IoU and recall are 1/occupancy times more sensitive than
> accuracy, which is a rescaling, not a change of shape. The two members normalised by
> predicted-positive mass — precision and specificity — are **exactly invariant to deletion at
> any magnitude**, and a pure deletion is the failure mode this paper measures. Arrangement
> invariance (Proposition 1) is a separate and stronger statement: it holds at *equal* counts,
> where every member of the family is blind to whether the body is whole.

### R5-3 (critical, A9) — the matched-occupancy interval is too narrow, and a stronger test already exists

`main.tex:826-835` argues matching moved the quantity because [0.347, 0.375] does not overlap
[0.430, 0.497]. That interval is a percentile bootstrap over **five clusters** whose own
split-half sd (0.04304) exceeds their spread (0.0187). The paired per-width test on the same
five widths gives **+0.0906, 95% CI [0.0552, 0.1260], t(4) = 7.11, 5 of 5** — stronger *and*
already computed in `data/topo_stats.json`. Adopt the paired test; retire the non-overlap
argument.

### R5-4 (critical ×4, A2/A6/A7/A8) — the title and the paper disagree

The title says "Aircraft-Like Structures … CFD-Informed Evaluation". The corpus is 2,313
multirotor UAVs; "aircraft-like" appears at exactly three lines (`26`, `75`, `1249`), the third
pejoratively; "CFD-Informed" appears at exactly one line (`27`), and the CFD gate is the paper's
own declared-unevaluable instrument. `README.md:7-9` records that the author is holding both
titles pending a decision. **This is the author's decision, and I am not taking it silently** —
see `reviews/round5/TITLE_DECISION.md`.

## Every other finding, deduplicated

| id | sev | finding | disposition |
|---|---|---|---|
| A1-1 | critical | the unit measured is a one-voxel skin; concession never reaches any claim | accept — add thickness column + filled-cavity census |
| A1-2 | major | `arm_width` in `gd/descriptors.py:154-158` is area/length, not a thickness; zero for 55.3% of corpus | accept — rename, or replace with distance-transform median |
| A1-3 | major | deleted-part identification promised to a test that does not exist | accept — part-labelled repair cost, or drop the promise |
| A1-4 | major | validity screen is a fixed-wing morphometric battery; not said | accept — name the anatomy, per-check pass rates |
| A1-5 | major | 32³ vs 48³ changes corruption, population *and* slab thickness at once | accept — hold two of three fixed, or weaken the claim |
| A1-6 | minor | proposition near-trivial; abstract claims more severity than it licenses | accept — demote to remark, promote calibration |
| A1-7 | minor | "cheaply repairable" is a mean over an operator that sometimes deletes 80% | accept — report retention quantiles + empty rate together |
| A2-1 | critical | title promises aircraft-like; corpus is multirotor; mismatch in passing only | escalate to author (R5-4) |
| A2-2 | major | "CFD-Informed" retracted by the body's own gate section | escalate to author (R5-4) |
| A2-3 | major | validity screen is fixed-wing morphology; mechanical cause of the 36.3% | accept — same fix as A1-4 |
| A2-4 | major | the 149 winged airframes could speak to the title but are dismissed in a clause | accept — report headline stats on the 149 subset |
| A2-5 | minor | no physical scale anywhere; three manifest medians would settle it | **accept, cheap** — 5.335 kg / 26.0 m/s / 108.3 s |
| A2-6 | minor | Limitations conflates surface thinness (exercised) with planform aspect (untested) | accept — split the sentence |
| A3-1 | critical | "matched" is not budget-matched: raw arm retrained inline at 3000 iters, white loaded from a 6000-iter checkpoint; no `diff_raw.pt` exists | **verified** — state both budgets or equalise |
| A3-2 | critical | Gaussian oracle never tested for Gaussianity; may be a straw man | accept — add Gaussianity battery, or soften to "a Gaussian matched to two moments" |
| A3-3 | major | reconstruction is a deterministic posterior-mean decode; every sampler draws z | accept — state it; add reparameterised-decode arm |
| A3-4 | major | oracle gets 24 draws/cell and cluster intervals; learned arms get none | accept — equalise budget or publish SEs |
| A3-5 | major | 48³ mixes two ± conventions in one sentence | accept — same fix as A9-2 |
| A3-6 | major | 48³ "replication" changes seeds, split and budget at once | accept — weaken to "at 48³ the ordering does not hold" |
| A3-7 | minor | `gain` instrument defined in §4.2 and never used | accept — use it or delete §4.2 |
| A4-1 | critical | measures β₀ but abstract says "singly connected" (β₁ = 0) | accept — say "connected", or compute Euler characteristic |
| A4-2 | major | 6-connectivity figure quoted at pooled resolution where its own lemma makes it an upper bound | accept — qualify |
| A4-3 | major | slit blindness is asymmetric across the six members; 2.5e3 ratio is a denominator | accept — R5-2 rewrite covers this |
| A4-4 | major | Proposition 1 silently fixes the adjacency convention | accept — add the clause |
| A4-5 | minor | adjacency stated at two captions, absent from every table that reports a count | accept — one sentence in §4.3 + caption tags |
| A4-6 | minor | third qualification states its point twice | accept — delete the duplicate |
| A5-1 | critical | pins constrain the document, not the sentence | **verified** (see A5-2 below) |
| A5-2 | critical | `{}` thousands separator defeats the adjacency guard; every `2{,}313` satisfies the pin for `313` | **verified** — fix both verifiers |
| A5-3 | major | G7 confession sentence pinned by two pins that cannot fire; `0.25` has 6 legal occurrences | accept — joint needle |
| A5-4 | major | one pin is a typed literal (`432`) so patching the artefact leaves the build green | accept — derive from artefact |
| A5-5 | minor | 135 pins vs 103 covered tokens unexplained; reader computes 135/657 | accept — one clause |
| A6-1 | critical | commissioned objective invisible | accept (R5-1) |
| A6-2 | critical | F1–F4 collapsed into one word; F4 was `NOT_INTERPRETABLE`, a different category | **verified** against `RELEASE_CANDIDATE.md:28` — three-way statement |
| A6-3 | major | "we did not run that comparison" contradicted by `stage_b.jsonl` | accept (R5-1), with the occupancy caveat |
| A6-4 | major | four of five baseline arms and the conditioning axis absent, no deviation entry | accept — state which were built |
| A6-5 | major | paper of record carries the abandoned title | escalate (R5-4) |
| A6-6 | minor | "135 of them are pinned" invites 135 as denominator | accept — same as A5-5 |
| A7-1 | critical | abstract is a 400-word coefficient dump | **accept — highest creative value** |
| A7-2 | critical | title vs delivered content | escalate (R5-4) |
| A7-3 | major | never tells the reader what fragmentation *costs* | **accept — the engineering-consequence paragraph** |
| A7-4 | major | "three of the four contributions" while five are listed (`main.tex:65`) | **verified** — fix to five |
| A7-5 | major | three sections have no orienting prose; Results is 42% of body | accept — three paragraphs |
| A7-6 | major | twelve passages narrate the paper's own draft history | accept — correction log table |
| A7-7 | major | Limitations runs new experiments and repeats Results | accept — move measurement out |
| A8-1 | major | the thesis correlation — count metrics vs connectivity — is never measured | accept — Spearman/Kendall over the 18 cells |
| A8-2 | major | width effect read off a spread its own decomposition says is interaction | accept — quote the decomposition there |
| A8-3 | major | capacity caption asserts what the body retracts; first sentence repeated | accept |
| A8-4 | major | gate audit is criterion-(ii)-only; winner is the property under test | accept — weaken |
| A8-5 | major | conditioning half never exercised and the dataset section says it cannot be | accept — same as A6-4 |
| A8-6 | major | title | escalate (R5-4) |
| A9-1 | critical | matched-occupancy interval 39% too narrow | accept (R5-3) |
| A9-2 | critical | one ± carries three sd conventions; 48³ has no interval | accept — one object, unit named |
| A9-3 | major | 57/2.2/55 decomposition has no error term; ~5 points are binomial noise | accept — print 43.4/1.7/54.9 or say so |
| A9-4 | major | screen's two artefacts disagree on n (64 vs 128) and on one arm's rate | accept — re-run at one n |
| A9-5 | major | discrimination table's corpus column is in-sample on the 600 shapes its bounds were fitted to | accept — measure on X[va] |
| A9-6 | major | large multiplicity surface; only five rank correlations covered | accept — bound the selection surface |
| A10-1 | critical | IoU 33× more sensitive; "no rescaling" false | accept (R5-2) |
| A10-2 | major | Contribution 1's conditioning vector never specified, never used | accept — same as A6-4/A8-5 |
| A10-3 | major | Table 1 contradicts its own caption and body (five saturated vs eleven) | accept — recount from manifest |
| A10-4 | major | every generator number uses the most forgiving structuring element | accept — 6-connectivity column |
| A10-5 | major | abstract attributes CFD unevaluability to a ladder that Limitations says yields no values | accept — move support to the 27–38% self-disagreement |
| A10-6 | minor | Figure 4 caption gives two values for the same accuracy loss (6e-4 vs 4.2e-4) | accept — one value, population named |
| A10-7 | minor | abstract is one unbroken paragraph | accept — same as A7-1 |

## What I measured myself, and where I disagree with a reviewer

1. **A10's algebra reproduces exactly** (33.3556 = 1/occupancy) — but its conclusion that IoU
   "recovers" the sensitivity is wrong: the ratio is constant in m, so IoU still → 0. See R5-2.
2. **A5's pin tally does not reproduce.** A5 reports 49 single-occurrence guards and 28 with
   five or more. Counting literal needle occurrences in `main.tex` against the live
   `gd/verify_numbers.py::build_checks()`, I get **92** needles occurring at most once, **32**
   at 2–4 times, and **11** at five or more. The five worst are `'6'` (299 occurrences),
   `'$1.000$'` (41), `'24'` (26), `'313'` (20), `'1.3'` (8) and `'432'` (6). A5's larger
   decoration count probably counts *decimal tokens inside* a needle rather than the needle
   itself; both measures are defensible and they are measuring different things. A5's
   substantive point — that a pin whose needle is `'6'` cannot guard a sentence — is confirmed
   by both.
3. **A6's grammar records are real** (table in R5-1) but not occupancy-matched, which A6 did
   not notice and which changes how they may be quoted.
4. **`diff_raw.pt` does not exist** anywhere under `runs/`; only `diff_white.pt` and `vae.pt`.
   `gd/connectivity.py:184-189` retrains the raw arm inline at `--diff_iters` default **3000**,
   while `diff_white.pt` was produced by `gd/stage_a.py` at default **6000**. A3's budget
   finding is confirmed and worse than A3 knew: the two learned arms differ by 2× in training
   iterations *and* the census artefact (`data/connectivity.json`) records only `res`, `nsamp`,
   `reference` and `rows` — it does not record the iteration count it ran at.
5. **A7's two contradictions are real**: `main.tex:65` says four contributions while five are
   enumerated, and `main.tex:508-513` concedes that `frac_single` describes a rasterised skin.

## Disposition summary

- **Accept and fix now**: 52 findings (manuscript edits, verifier fixes, one new §).
- **Escalate to the author**: 4 findings, all the same question (the title) — R5-4.
- **Accept as a weakening rather than a fix**: 6 findings where the honest move is to narrow the
  claim, not to run more experiments (A1-5, A3-6, A8-4, A9-6, A10-4 in part, A4-2).
- **Deferred with a stated reason**: 4 findings that need compute this box cannot currently
  supply under the 2 GiB memory floor (C6-connectivity census at 96³, Gaussianity battery,
  part-labelled repair, conditional sampling sweep). Each is named in Limitations.
