# Aircraft diffusion paper — isolated release workspace

This is the December 7 working release package for **Toward Generative Design of Aircraft-Like Structures with Diffusion Models and CFD-Informed Evaluation**. It is not submitted or publication-ready. The current work establishes what the existing pipeline records support; it does not turn reconstruction, a learned score, or coarse-grid Cd into validated mission-conditioned aircraft design.

## Current working PDFs

- [Manuscript working draft](<build-working-attempt5/manuscript-working.pdf>): 7 pages.
- [Reproducibility supplement working draft](<build-working-attempt5/supplement-working.pdf>): 4 pages.
- [Working build receipt](<working-build-receipt-v3.json>): source, test, generated-table and PDF hashes; scoped checks only.

Both compiled successfully from cached TeX resources after one missing-font acquisition. The cover/table pages were visually inspected and generated values checked in extracted PDF text. Nonfatal Fontconfig/internal box warnings remain in build logs. These are reviewable working drafts, not the final deliverables or evidence that the scientific gates passed.

## What can be reproduced now

[The standard-library analyzer](<evidence_audit.py>) checks frozen copied input hashes, reads small integer split arrays without NumPy, groups CFD solver repeats by geometry/grid, preserves failed cases, recomputes coefficient and reference-area diagnostics, and generates [the CFD table](<generated/run002/cfd_table.tex>) from [the analysis record](<generated/run002/analysis.json>). It runs without Torch, GPU access, training, CFD, tensor loading or third-party Python dependencies.

[Tests](<tests/test_evidence_audit.py>) cover deterministic-repeat denominators, normalization sign reversal, mixed-grid refusal, null/error handling, nonfinite/duplicate/unknown-source rejection, missing-area preservation, split parsing, content mutation, snapshot path confinement, metadata-only archive inspection, and the user-facing release command including refusal to overwrite existing output.

## Reproduce from the isolated worktree root

Python 3.12 was used. First verify the immutable snapshot identities against these recorded digests, not just against a freshly edited manifest:

```powershell
$base = '.\docs\aegis\work\2026-12-07-aircraft-paper'
$expected = @{
  'evidence-v2' = 'b8a5ba2e5f091b9f3d31a0a169d17d82698862ee1ea86e365bc0016c2674ae52'
  'evidence-addendum-v1' = '22179355d3861ba312c9d49b0ab617ebb4fac3c4075ccfc244f70d2366009046'
}
foreach ($name in $expected.Keys) {
  $path = Join-Path $base "$name\manifest.json"
  if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expected[$name]) {
    throw "Frozen manifest identity changed: $name"
  }
}
& 'C:\Program Files\Python312\python.exe' -m unittest discover -s research_programme/release_dec07/tests -p 'test_evidence_audit.py' -v
& 'C:\Program Files\Python312\python.exe' research_programme/release_dec07/evidence_audit.py --output-dir research_programme/release_dec07/generated/reproduction-new
```

Choose a new output directory for every execution. The analyzer refuses to overwrite one. The first command checks manifest identity; the analyzer checks the copied file content addressed by those manifests. This is provenance/integrity checking, not a cryptographic signature or proof of scientific validity. A portable copy of the snapshot must preserve or explicitly rebase its recorded snapshot paths and create a new documented manifest version; do not silently modify the original manifest.

Recorded result for run002: 54 copied files verified; 72 geometry/grid groups from 216 CFD case rows; 180 spatial-validation indices in old training and 664 old-validation indices in spatial training. Each generated arm/regime has four unique geometries and twelve deterministic solver rows. The table uses the former denominator. Generated Cd-times-area is in lattice-cell area units, not newtons; physical units/scales remain unresolved.

## Metadata inspection boundary

The module also exposes `inspect_npz_headers(path)` and `inspect_checkpoint_literals(path)` for bounded metadata inspection. The latter uses pickle opcode parsing, never `pickle.load`/`torch.load`; it returns literal observations, not a reconstructed checkpoint object or validated tensor shapes. It intentionally excludes ambiguous nested singular `epoch` history keys. Header inspection does not validate array payload integrity. Verify the expected external artifact digest before attributing any metadata to a checkpoint or sample population.

External weights and large arrays were not copied into the package. Their inventory and hashes are in [the initial manifest](<../../docs/aegis/work/2026-12-07-aircraft-paper/evidence-v2/manifest.json>). Three large arrays have metadata only; those contents are not pinned. A sharing-locked log is explicitly unavailable. The attempted packed-corpus path was missing; this does not imply absence at all other paths. Never run or modify source inside the frozen evidence directories.

## Selected upstream identity anchors

[The current anchor analysis](<generated/upstream-anchor-v2/anchor-analysis.json>) matches six distinct full internal design identities to pinned upstream examples: complete structured specifications agree, with96/96numeric fields exact. Seven illustrative-folder matches include a duplicate alias; the analyzer counts it only once. A shared short folder label alone can identify different designs and must not be used to allege label corruption. This selected convenience subset does not validate the entire corpus, voxelization or physical models.

[Capture receipts and small public JSON inputs](<../../docs/aegis/work/2026-12-07-aircraft-paper/upstream-anchor-v2/README.md>) retain the pinned upstream commit, URLs, byte limits and SHA256. The tested APIs `summarize_upstream_anchors(local_rows, upstream_examples)` and `render_anchor_macros(summary)` produce the analysis and source-derived LaTeX counts. Current scoped suite:22tests passing after observed red/green cycles. The original CFD arithmetic is unchanged in [run004](<generated/run004/analysis.json>); its output bytes match earlier runs. [Current analysis source bytes](<code-snapshots/source-v2/manifest.json>) are archived for provenance.

## Scientific and review state

- [Working claim–evidence table](<CLAIMS_EVIDENCE.md>): current claim dispositions with source/status/population limits, including selected upstream anchors.
- [Current submission decision](<SUBMISSION_GO_NO_GO.md>): NO-GO; explicit scientific, provenance and independent-review gaps.
- [Lead reconciliation](<../../docs/aegis/work/2026-12-07-aircraft-paper/scientific-reconciliation.md>): checkpoint/sample mismatch, split exposure, older conditional controls, CFD normalization and reference limits, and current numeric-label provenance.
- [Prospective confirmation protocol](<../../docs/aegis/work/2026-12-07-aircraft-paper/confirmation-protocol-v1.md>): sealed before this session's new confirmation experiments; those experiments have not run.
- [Independent reviewer ledger](<../../docs/aegis/work/2026-12-07-aircraft-paper/reviewer-ledger.md>): ten prepared lanes, zero dispatched/reviewed because the required Surplus route is unavailable. No fallback is used.

Current spatial samples cannot be assigned to the current checkpoint through the recorded latent dimensions. Existing CFD belongs to the older global-vector conditional population. No common untouched test population or trustworthy canonical aerodynamic reference has yet been established. Simulated AircraftVerse labels must not be called flight measurements. No validation result follows merely from passing these analysis tests.

The full scientific/model/solver suites, independent model review, scientific evidence closure, final manuscript/supplement acceptance, complete rendered-page inspection and final submission go/no-go remain outstanding. No repository push, paper submission, publication or dataset upload is authorized. Local source and data-license conflicts remain disclosed rather than silently resolved.
