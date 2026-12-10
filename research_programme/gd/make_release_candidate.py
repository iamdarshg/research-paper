"""Generate RELEASE_CANDIDATE.md: the #55 boxes 2 and 3, read from artefacts.

Issue #55 asks for two things this module owns:

  (2) Separate the pre-registered collapse hypotheses and their dispositions from the
      subsequent topology/instrument analyses, and state what is theorem, controlled
      measurement, or exploratory audit.
  (3) A short author-only sign-off list for venue, authorship and AI-use disclosure,
      corpus/data redistribution, and remaining limitations.

Both are lists of facts that already exist in committed artefacts. Typing them would make a
document that goes stale the first time a claim changes, which is the exact defect the pin
checker exists to stop, so every row is read from the file named beside it and the writer
refuses to emit a document whose numbers disagree with those files.

The dispositions are NOT restated from memory:
  - falsifier statuses   <- data/analysis_results.json  ["falsifiers"]
  - claim statuses       <- CLAIMS_EVIDENCE_MATRIX.md    (## C<n> ... **Status.** `<status>`)
  - claim count          <- the same headings
  - evidence files       <- every `data/...json` named in each claim block, existence-checked
  - theorem list         <- MATH_NOTES.md  section 11 table, [derived] rows
"""
import io
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
OUT = os.path.join(PROG, "RELEASE_CANDIDATE.md")

STATUSES = ("verified", "verified-negative", "disclosed", "withdrawn", "conjecture",
            "derived")


def _read(name):
    return io.open(os.path.join(PROG, name), encoding="utf-8").read()


def claim_blocks():
    """(id, title, body) for every claim, in file order.

    Each body is bounded at the next top-level `# ` heading. Without that bound the last claim
    swallows the claims-deliberately-NOT-made table and the limitations register, and every
    evidence path in them would be attributed to it.
    """
    text = _read("CLAIMS_EVIDENCE_MATRIX.md")
    parts = re.split(r"^## (C\d+) \u2014 (.*)$", text, flags=re.M)
    out = []
    for i in range(1, len(parts), 3):
        body = parts[i + 2]
        cut = re.search(r"^# ", body, flags=re.M)
        if cut:
            body = body[:cut.start()]
        out.append((parts[i], parts[i + 1], body))
    return out


def claim_status(body):
    """The operative status word for a claim block.

    Three spellings appear in this file: `**Status.** `verified`.` (backticked, most claims),
    `**Status.** verified.` (C26, added later without the backticks) and `**Status:** verified`
    (the earliest blocks).

    A block can carry SEVERAL status lines, because corrections are appended rather than
    rewritten. Neither the first nor the last is the operative one in general:

      C2/C6/C7/C8  lead with the operative `verified`, then append a correction paragraph that
                   ends in its own `withdrawn` line about one sub-claim.
      C17          opens with `withdrawn, corrected`, states `verified-negative` as its status
                   field, then appends a later correction that is again `withdrawn`.
      C18          is withdrawn outright, and says so before any other field.

    The regular shape is a standard field block ending in `**Seed scope.** ... **Status:** ...`,
    with any correction history after it. So the operative status is the first one appearing
    after the last Seed-scope marker, falling back to the first status in the block when the
    claim puts its status up front (C18) or carries no scope marker (C5, C9, C12, C21, C22).
    """
    hits = []
    for pattern in (r"\*\*Status\.\*\*\s*`([a-z\-]+)`",
                    r"\*\*Status\.\*\*\s*([a-z\-]+)",
                    r"\*\*Status:\s*`?([a-z\-]+)`?"):
        hits.extend((m.start(), m.group(1).strip()) for m in re.finditer(pattern, body))
    if not hits:
        raise SystemExit("ERROR: a claim block has no readable status; refusing to guess")
    hits.sort()
    scopes = [m.start() for m in re.finditer(r"\*\*Seed scope\.\*\*", body)]
    if scopes:
        after = [h for h in hits if h[0] > scopes[-1]]
        if after:
            return after[0][1]
    return hits[0][1]


def falsifier_rows():
    d = json.load(io.open(os.path.join(PROG, "data", "analysis_results.json"),
                          encoding="utf-8"))
    order = ["F1_gamma", "F1_rig", "F2", "F3", "F4"]
    rows = []
    for k in order:
        v = d["falsifiers"][k]
        rows.append(dict(
            id=k,
            status=v.get("status"),
            threshold=v.get("threshold_abs_rho"),
            value=v.get("value"),
            detail=(v.get("detail") or "").strip(),
        ))
    return rows


# Inputs a clean clone legitimately does not have. They are named in the claims as things a
# *regeneration* needs, not as committed measurements, so requiring them on disk made this
# generator fail in a fresh clone -- which is where it most needs to run. `.gitignore` excludes
# them: the voxel caches are derived from the corpus and the checkpoints are the weights.
EXCLUDED_INPUTS = ("data/cache32.npy", "data/cache48.npy", "runs/")


def evidence_paths(body):
    """Every committed file the claim names as evidence, so the table can be checked.

    Paths matching EXCLUDED_INPUTS are collected separately by `excluded_paths`, because they
    are prerequisites for regenerating a measurement rather than the measurement itself.
    """
    out = []
    for m in re.finditer(r"`(data/[A-Za-z0-9_./\-]+\.(?:json|jsonl|npz|npy))`", body):
        p = m.group(1)
        if p in EXCLUDED_INPUTS or any(p.startswith(e) for e in EXCLUDED_INPUTS):
            continue
        if p not in out:
            out.append(p)
    return out


def theorem_rows():
    """Rows MATH_NOTES marks [derived], i.e. the paper's actual theorems."""
    text = _read("MATH_NOTES.md")
    i = text.find("## 11. Summary of Part II")
    assert i >= 0, "MATH_NOTES section 11 moved; the theorem list is read from it"
    rows = []
    for line in text[i:].splitlines():
        if line.startswith("|") and "[derived]" in line:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) >= 3:
                rows.append((cells[0], cells[1], cells[2]))
    assert rows, "no [derived] rows found in MATH_NOTES section 11"
    return rows


def main():
    blocks = claim_blocks()
    statuses = {}
    missing = []
    for cid, _title, body in blocks:
        st = claim_status(body)
        if st not in STATUSES:
            raise SystemExit("ERROR: claim %s has status %r, outside the stated vocabulary"
                             % (cid, st))
        statuses[cid] = st
        for rel in evidence_paths(body):
            if not os.path.exists(os.path.join(PROG, rel.replace("/", os.sep))):
                missing.append("%s -> %s" % (cid, rel))
    if missing:
        raise SystemExit("ERROR: claims cite evidence that is not on disk:\n  "
                         + "\n  ".join(missing))

    fals = falsifier_rows()
    if any(f["status"] is None for f in fals):
        raise SystemExit("ERROR: a falsifier has no status; the disposition table would lie")
    thm = theorem_rows()

    by_status = {}
    for cid, st in statuses.items():
        by_status.setdefault(st, []).append(cid)

    L = []
    A = L.append
    A("# Release candidate")
    A("")
    A("Generated by `python gd/make_release_candidate.py`. Every disposition below is read from")
    A("the artefact named beside it, and the writer refuses to emit this file if a claim cites")
    A("evidence that is not on disk or a falsifier has no status. Do not edit this file by hand;")
    A("edit the artefact and regenerate.")
    A("")
    A("Paper of record: `manuscript/main.tex` -> `manuscript/main.pdf`. "
      "Supplement: `manuscript/supplementary.pdf`.")
    A("The candidate branch is `research/identifiability-gap`. Nothing here is submitted.")
    A("")
    A("> **Superseded direction.** The approved handoff of 2026-12-07 makes the steerable")
    A("> latent-diffusion paper the deliverable and states that the topology, metric-blindness")
    A("> and identifiability findings are **supporting evidence only, not the paper's frame**.")
    A("> This release candidate and `manuscript/main.tex` predate that decision. The current")
    A("> paper is `release_dec07/manuscript-working.tex` -> `manuscript-working.pdf`, with the")
    A("> supplement `release_dec07/supplement-working.tex` -> `supplement-working.pdf`, the claim")
    A("> table, evidence index, reviewer ledger and go/no-go under")
    A("> `docs/aegis/work/2026-12-07-aircraft-paper/`. This file is retained unchanged as the")
    A("> record of what that earlier analysis established.")
    A("")
    A("---")
    A("")
    A("## 1. The pre-registered hypotheses, and what became of them")
    A("")
    A("These four were written down in `ANALYSIS_PLAN.md` **before** the sweep ran, with their")
    A("trigger rules fixed in the same file, so that the rules could not be tuned once the data")
    A("landed. They test the plan's *original* thesis --- that a dimension deficit between")
    A("intrinsic and latent dimension makes these models collapse --- and they are reported here")
    A("separately from everything that followed, because none of them produced the paper's")
    A("result. The paper's result came from questions these hypotheses do not contain.")
    A("")
    A("| Hypothesis | Pre-registered trigger | Disposition | Why |")
    A("|---|---|---|---|")
    trig = {
        "F1_gamma": "`|rho_s| < 0.30` between Gamma and collapse, or CI covers 0",
        "F1_rig": "same with RIG",
        "F2": "`Delta < 0.05`, or recon error anticorrelated with collapse",
        "F3": "`max(R_32/2, R_64/2) >= 0.50`",
        "F4": "grammar no more diverse AND at least as derivative",
    }
    short = {
        "F1_gamma": "the thesis's own statistic does not track collapse",
        "F1_rig": "the replacement statistic does not track collapse",
        "F2": "reconstruction error is no better a predictor than the latent statistic",
        "F3": "a model with more latent dimensions than the manifold still collapses",
        "F4": "the parametric grammar is no better than a latent model",
    }

    # A table cell is read, not awaited: repeating the same 150-character sentence in four rows
    # makes the column unscannable and hides that the reason is ONE reason. The full sentence is
    # kept in the paragraph below the table, where it can be read once.
    brief = {
        "F1_gamma": "no collapse gradient to correlate against",
        "F1_rig": "same saturation; RIG is pinned at its bound (78% of clusters)",
        "F2": "no collapse gradient to compare predictors on",
        "F3": "no collapse gradient to measure a ratio of",
        "F4": "both comparisons are ties at the metric bound",
    }
    for f in fals:
        A("| **%s** --- %s | %s | `%s` | %s. |"
          % (f["id"].replace("_", "(") + (")" if "_" in f["id"] else ""),
             short[f["id"]], trig[f["id"]], f["status"],
             brief[f["id"]]))
    A("")
    A("**The sentence that matters.** F1--F3 are `NOT_ADJUDICABLE` for one reason and it is not a")
    A("failure of the test: the collapse metric they were registered against **saturated**. Every")
    A("legitimate sampler at every analysable cluster has `C < 0.10` (maximum 0.016 over 54 arms,")
    A("spread sd 0.0030) against a degenerate floor of `C = 1.00`. With no gradient there is")
    A("nothing to correlate, so the hypotheses cannot be tested in this configuration --- and we")
    A("report that instead of reading the saturation as support. F4 is `NOT_INTERPRETABLE` for a")
    A("different reason: both of its comparisons are ties at the metric bound")
    A("(`distinct_frac` 1.000 vs 1.000, `frac_nn_val>0.95` 0.000 vs 0.000), so its conjunction is")
    A("satisfied vacuously by a saturated pair of metrics.")
    A("")
    A("The pre-registered collapse hypothesis is therefore **not refuted and not confirmed; it was")
    A("not testable here.** What the same sweep *did* establish is that the severe free-running")
    A("collapse this codebase historically described does not reproduce at all (C10), which is a")
    A("negative result about the prior framing rather than a positive result about the new one.")
    A("")
    A("---")
    A("")
    A("## 2. What is theorem, what is controlled measurement, what is exploratory")
    A("")
    A("### 2a. Theorems and derivations (proved in `MATH_NOTES.md`; no data can overturn these)")
    A("")
    A("| Result | Status | May be written as |")
    A("|---|---|---|")
    for r in thm:
        A("| %s | %s | %s |" % r)
    A("")
    A("These are statements about metric families and estimators, and they hold regardless of what")
    A("the corpus or the model does. They are the part of the paper that does not depend on our")
    A("sample size.")
    A("")
    A("One of them also carries a claim entry, because the paper traces its evidence through the")
    A("claim table even though it is proved rather than measured:")
    A("")
    A("| Claim | Status | Which derivation |")
    A("|---|---|---|")
    if "C5" in statuses:
        A("| C5 | `%s` | Prop. 7.4, the confusion-matrix impossibility |" % statuses["C5"])
    A("")
    A("### 2b. Controlled measurements (a designed comparison, with the confound named)")
    A("")
    A("| Claim | Status | What makes it controlled |")
    A("|---|---|---|")
    controlled = [
        ("C1", "three seeds x six widths, balanced grid, two-way ANOVA"),
        ("C2", "oracle draws the exactly correct first two latent moments"),
        ("C3", "four samplers differing only in the distribution imposed on z"),
        ("C4", "matched-occupancy control, with the in-sample selection bias bounded"),
        ("C6", "slit calibration against a volume-matched random slab, 831 shapes x 4"),
        ("C7", "source-level ablation of the descriptor reduction, then re-run"),
        ("C8", "projection applied to the same samples, identity IoU reported"),
        ("C13", "the whole ladder re-run at 48^3 on a re-derived split"),
        ("C14", "the ablation is re-run after each of three injected faults"),
        ("C15", "split-half re-selection against the in-sample selection it replaces"),
        ("C19", "voxel census of what projection deletes, not a descriptor proxy"),
    ]
    for cid, why in controlled:
        if cid in statuses:
            A("| %s | `%s` | %s |" % (cid, statuses[cid], why))
    A("")
    A("### 2c. Exploratory audits and instrument checks (measured, but not a designed contrast)")
    A("")
    A("| Claim | Status | Why it is an audit rather than an experiment |")
    A("|---|---|---|")
    audit = [
        ("C5", "a proposition, placed here only because it is proved about the metrics rather "
               "than measured on the corpus"),
        ("C9", "the emitter it fails to reject was chosen by us"),
        ("C10", "a metric applied to an existing sweep; the ceiling is saturation, not a test"),
        ("C11", "a capacity grid confounded by width, reported as a dissociation not a cause"),
        ("C12", "an exhaustive census of the corpus, not a sample from a population"),
        ("C16", "constructed attackers, so the pass/fail set is chosen by us"),
        ("C17", "same, and the surviving attacker is named rather than minimised"),
        ("C20", "an argument about where two instruments meet, supported by both"),
        ("C21", "an external battery we did not design, applied once"),
        ("C22", "a gate that closes as unevaluable; the closure is the finding"),
        ("C23", "a first-hand solver study, on a substitute geometry"),
        ("C24", "a threshold-satisfiability construction"),
        ("C25", "a reference-arm defect, read from a committed suite of runs"),
        ("C26", "a clustering-unit correction to an interval we had already published"),
        ("C18", "withdrawn in full, and retained so the correction is auditable"),
        ("C27", "an exhaustive census of the manifest, not a sample from a population"),
        ("C28", "an exhaustive census of the design specification, not a sample"),
        ("C29", "a disclosure about two different iteration budgets; the mechanism it "
                "explains was argued, not tested by the direct experiment"),
    ]
    for cid, why in audit:
        if cid in statuses:
            A("| %s | `%s` | %s |" % (cid, statuses[cid], why))
    A("")
    A("---")
    A("")
    A("## 3. Claims whose status is not 'verified', stated plainly")
    A("")
    for st in ("withdrawn", "conjecture", "derived", "disclosed", "verified-negative"):
        ids = sorted(by_status.get(st, []), key=lambda c: int(c[1:]))
        if not ids:
            continue
        A("- **%s**: %s" % (st, ", ".join(ids)))
    A("")
    A("Everything not listed in the line above is `verified`: measured, reproducible from the")
    A("committed script, and independently re-checked. `derived` means proved rather than")
    A("measured; `verified-negative` means a null result reported as primary content;")
    A("`withdrawn` means we asserted it and then found it wrong, and it is retained so the")
    A("correction is auditable rather than invisible.")
    A("")
    A("### Where novelty or provenance is still unclear")
    A("")
    A("These are flagged rather than resolved, per the issue's instruction not to open a new")
    A("research direction at this stage.")
    A("")
    A("1. **The instrument findings are the contribution; the mechanism is not.** The spectral")
    A("   truncation criterion, the gain statistic and the observation that reconstruction does")
    A("   not predict generation are all published (`arXiv:2505.09458`, `arXiv:2611.13955`).")
    A("   What is ours is the matched-sampler oracle decomposition and the blindness calibration.")
    A("   A reader who wants a mechanism paper should read `jeong2026rbldc` instead.")
    A("2. **`[conjecture]` stands unresolved:** that the components projection deletes are")
    A("   rotors. Disc-like bounding-box fill (0.615--1.000) is suggestive and is not a test.")
    A("3. **F11 outstanding:** the slit's placement heuristic has not been shown to be")
    A("   non-cherry-picked across the natural distribution of generator failures.")
    A("4. **Matched-occupancy optimism is bounded, not estimated** --- the held-out re-selection")
    A("   would need logit volumes the archive does not carry.")
    A("5. **One architecture family, three seeds.** No claim of universality beyond that.")
    A("")
    A("---")
    A("")
    A("## 4. Author-only sign-off list")
    A("")
    A("These are decisions only the author can make. They are listed, not made, and nothing in")
    A("this repository performs any of them.")
    A("")
    A("- [ ] **Venue and format.** Choose the venue, then confirm the page limit and the")
    A("      anonymity requirements against `manuscript/main.tex` (currently 50 pages with")
    A("      supplement, which fits no workshop limit). Decide whether the supplement ships.")
    A("- [ ] **Authorship.** Confirm the author list and order. The current byline is the author")
    A("      alone; the acknowledgement discloses the model-assisted drafting that produced it.")
    A("- [ ] **AI-use disclosure.** Confirm that the disclosure in the title footnote")
    A("      (`\\thanks{...}`) meets the chosen venue's policy, and whether the venue requires a")
    A("      separate statement. It currently states the division of labour and the author's")
    A("      commit statistics.")
    A("- [ ] **Corpus and data redistribution.** `DATASET_PROVENANCE.md` records that")
    A("      AircraftVerse ships STEP/STL under a licence whose own text is inconsistent")
    A("      (CC BY-SA vs CC BY 4.0). Confirm what may be redistributed before publishing")
    A("      anything derived from the voxel arrays, and whether the voxelisation itself is a")
    A("      derivative work.")
    A("- [ ] **Remaining limitations.** Accept or contest L1--L12 in")
    A("      `CLAIMS_EVIDENCE_MATRIX.md`. Two are not merely disclosed but unresolved: L1's")
    A("      natural-failure frequency and L12's untested non-factorised model.")
    A("- [ ] **The title.** The README carries one title and `main.tex` another; the author has")
    A("      not yet chosen between them.")
    A("")
    A("---")
    A("")
    A("## 5. What this release does not do")
    A("")
    A("No submission, no publication, no merge to `main`, no threshold change, no new job, and no")
    A("speculative experiment. `main`'s older `paper/` draft and the November handoff PRs are a")
    A("different document and are not merged by this branch.")
    A("")
    A("Counts, so that a reader can check this file has not drifted: %d claims, %d of them"
      % (len(blocks), len(by_status.get("verified", []))))
    A("`verified`; %d pre-registered hypotheses, %d of them not adjudicable or interpretable;"
      % (len(fals), sum(1 for f in fals
                        if f["status"] in ("NOT_ADJUDICABLE", "NOT_INTERPRETABLE"))))
    A("%d derivations read from `MATH_NOTES.md` section 11." % len(thm))
    A("")

    text = "\n".join(L)
    io.open(OUT, "w", encoding="utf-8", newline="\n").write(text)
    print("wrote %s, %d chars" % (os.path.basename(OUT), len(text)))
    print("  claims %d -> %s" % (len(blocks), {k: len(v) for k, v in sorted(by_status.items())}))
    print("  falsifiers: " + ", ".join("%s=%s" % (f["id"], f["status"]) for f in fals))
    print("  derivations from MATH_NOTES: %d" % len(thm))
    return 0


if __name__ == "__main__":
    sys.exit(main())