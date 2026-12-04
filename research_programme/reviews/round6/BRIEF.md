# Round-6 verification brief — shared facts

You are reviewing **round 6**, not round 5. Round 5 produced 66 findings
(14 critical, 38 major, 14 minor) across ten reviewer personas. The authors
have since made changes. Your job is **not** to re-review the paper from
scratch. Your job is to decide, for the specific findings assigned to you,
whether each one is now **CLOSED**, **PARTIAL**, or **OPEN**, with evidence
you can point at.

## The rule that matters

A finding is CLOSED only if you can quote the text that closes it, or run
the check that closes it, and the result holds. "The authors say they fixed
it" is not evidence. "The paragraph now reads <quote> and here is why that
resolves the objection" is evidence.

If a fix has introduced a **new** problem, that is a finding and it is more
valuable than a rubber stamp. Report it.

## Where things are

Repo root: `D:\CodeProjects\research-paper`
Programme dir: `research_programme\`

| what | path |
|---|---|
| the manuscript | `research_programme\manuscript\main.tex` (CRLF, ~2,490 lines) |
| the compiled PDF | `research_programme\manuscript\main.pdf` (53 pages) |
| round-5 findings, all 66 with dispositions | `research_programme\reviews\round5\FINDINGS_ROUND5.md` |
| round-5 per-persona detail | `research_programme\reviews\round5\A1..A10.review.md` |
| the commissioned objective | `research_programme\GOAL.md` |
| decision log | `research_programme\decisions.md` |
| claim→evidence matrix | `research_programme\CLAIMS_EVIDENCE_MATRIX.md` |
| release state | `research_programme\FINAL_ACCEPTANCE.md` |
| number verifier (135 pins, 24 predicates) | `research_programme\gd\verify_numbers.py` |
| presence verifier | `research_programme\gd\verify_numbers_strict.py` |
| build (runs both verifiers, aborts on failure) | `research_programme\gd\build_paper.py` |
| deliverable audit | `research_programme\gd\audit_deliverables.py` |
| data artefacts | `research_programme\data\*.json` |

Run the verifiers yourself, from `research_programme\`:

```
& "C:\Program Files\Python312\python.exe" gd\verify_numbers.py
& "C:\Program Files\Python312\python.exe" gd\verify_numbers_strict.py
```

Both should print `OK …`. If either prints `FAIL`, that is a CLOSED→OPEN
regression and you should say so loudly. Set `$env:PYTHONIOENCODING='utf-8'`
first, or non-ASCII in output will crash the console on this host.

## What changed since round 5 (verify these claims, do not trust them)

1. **Retitled.** Now *Broken Airframes That Score as Excellent / Topological
   integrity, and why voxel generative models and the metrics we grade them
   with both miss it*. The old title promised a CFD ladder the paper itself
   calls unevaluable, and called a multirotor corpus "aircraft-like
   structures".
2. **New scope subsection** (`\label{sec:scope}`) stating the commissioned
   objective, that the programme pivoted away from it, where the record of
   that decision lives (`GOAL.md`, `decisions.md` D16), and disclosing the
   parametric-grammar arm with its occupancy confound.
3. **New physical-scale subsection** (`\label{sec:physical}`) giving the
   corpus's real engineering numbers (mass median 5.331 kg, speed 26 m/s,
   hover 108 s).
4. **Blindness paragraph rewritten.** The paper no longer claims "no
   rescaling of accuracy recovers the missing sensitivity" — that was
   falsified, because IoU *is* such a rescaling. It now splits the battery
   into members that are volume-normalised rescaling of accuracy (still
   O(m/N), still vanishing, amplification 1/occupancy) and members that are
   **exactly invariant** to deletion at any magnitude (precision,
   specificity). Verify the arithmetic yourself.
5. **Matched-occupancy claim rebuilt.** It no longer rests on two dependent
   intervals not overlapping. It now reports the paired per-width
   difference +0.114, 95% CI [0.075, 0.153], t(4)=8.09, 5/5 positive, from
   `data/matched_paired.json`, and explicitly says the split-half noise
   (0.043) exceeds the between-cluster spread (0.019) so the old bootstrap
   was too narrow.
6. **Contribution miscount fixed** — the paper said "three of the four
   contributions" against an enumerate of five.
7. **F1–F4 falsifier status** now stated three ways instead of "all not
   adjudicable": F1–F3 not adjudicable, F4 `NOT_INTERPRETABLE` (exact ties
   at the metric bound), and the reason reading a tie as support would be a
   fabricated negative.
8. **New headline table** (`Table~\ref{tab:headline}`) collecting the
   numbers a reader needs before the detail.
9. **Three orienting paragraphs** added so sections say what they are for.

## Known open items — do not rediscover these as if they were new

Listing them saves your time; it does not excuse you from judging them.

- The **title** was changed unilaterally by the authors and the user has not
  ratified it. Say whether you think it is right, but do not treat "author
  decided" as "settled".
- **A7's structural items remain**: the repair material is still a very long
  Results subsection (the editor wanted it demoted to Discussion), and
  Limitations item 1 still runs a fresh 831-shape experiment inside a
  limitations list.
- **The dozen draft-history asides** were measured (10 anchors, ~103 words of
  aside, across 9 paragraphs) and the authors concluded most of them carry
  retraction or mechanism and should stay. Judge that conclusion.
- **The pin set is a sample.** 135 pins over 666 distinct decimal tokens
  (103 covered, 15.5%). `verify_numbers_strict.py` cannot catch a *drifted
  duplicate* — a value occurring five times stays "present" when one copy
  changes. `verify_numbers.py` catches it via occurrence counts. This was
  reproduced experimentally.
- Four compute-bound probes are deferred under a 2 GiB free-RAM floor: a
  6-connectivity census at 96³, a Gaussianity battery, part-labelled repair,
  and a conditional sampling sweep.

## Output contract

Write exactly two files, and nothing else in the repo:

- `research_programme\reviews\round6\<ID>.review.json`
- `research_programme\reviews\round6\<ID>.review.md`

JSON shape:

```json
{
  "id": "B1",
  "persona": "…",
  "verdict": "accept | minor-revision | major-revision | reject",
  "findings": [
    {
      "finding_id": "R5-2",
      "status": "CLOSED | PARTIAL | OPEN | REGRESSED",
      "evidence": "quoted text or command output that decides it",
      "where": "main.tex:1003",
      "note": "…"
    }
  ],
  "new_findings": [
    {"severity": "critical|major|minor", "title": "…", "evidence": "…", "where": "…", "fix": "…"}
  ],
  "readability": {
    "score_1_to_5": 3,
    "for_aerospace_engineer": "what works and what does not, concretely",
    "single_biggest_barrier": "…"
  },
  "one_sentence_verdict": "…"
}
```

Then read the JSON back once to prove it parses, and print your verdict line.

**Do not edit `main.tex`, any file under `gd\`, or any data file.** You are a
reviewer. If you believe a number is wrong, report it; do not fix it.
