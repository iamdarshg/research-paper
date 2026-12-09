# Initial evidence bundle — not a paper-release certificate

## Baseline acquisition

`pin-evidence.ps1` inventory is bounded to 80 entries, 96 MiB per hashed file and 256 MiB total hash input; copies are limited to 2 MiB per file. No Torch import, model unpickling, inference, training or CFD occurs. It captures source HEAD/status and hashes, refuses existing output, detects metadata changes during acquisition and explicitly distinguishes copied, hash-only, metadata-only, missing and unavailable-busy inputs.

First real attempt failed on a sharing-locked live log and left partial evidence-v1. It is not treated as complete evidence. User then required failing-test-first implementation discipline. The failure was diagnosed at file acquisition, not by restarting the writer or altering the live tree.

## Red / green record

Command (isolated worktree):

```powershell
& '.\docs\aegis\work\2026-12-07-aircraft-paper\test-pin-evidence.ps1'
```

Observed RED before repair: exit 1, `FAIL: snapshot must finish and mark a sharing-locked source unavailable: The process cannot access the file ...\live\agents.md' because it is being used by another process.` The test holds an exclusive handle to its own fixture; it does not lock a live research file.

Repair: snapshotter catches only `System.IO.IOException` with Win32 code 32 or 33. It records `unavailable-busy`, clears hash/copied claims, leaves the source writer untouched and continues. Other I/O errors remain fatal. New real capture goes to evidence-v2 rather than overwriting partial v1.

Observed GREEN after repair: `PASS: locked-file classification, accessible-copy hash, no-overwrite, source preservation (4 checks)`.

Subsequent real command:

```powershell
& '.\docs\aegis\work\2026-12-07-aircraft-paper\pin-evidence.ps1'
```

Observed: 52 records, 42 copies, zero unstable, one missing, 231,349,964 total hashed bytes. Manifest SHA256: `b8a5ba2e5f091b9f3d31a0a169d17d82698862ee1ea86e365bc0016c2674ae52`. Busy/metadata-only/missing entries are not validated evidence. Checkpoint content hashes identify bytes but do not establish architecture validity or training provenance.

## Lightweight independent reconciliation

Ran Python 3.12 with `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, 10-second foreground bound, NumPy only (no Torch). Read the four pinned split arrays and small JSON result records; wrote `baseline-reconciliation.json`.

Reproduction of the index-intersection calculation:

```python
from pathlib import Path
import numpy as np
p = Path('docs/aegis/work/2026-12-07-aircraft-paper/evidence-v2/research_programme/data')
s = {k: set(np.load(p / (k + '.npy')).tolist()) for k in
     ('split_train', 'split_val', 'split_train_48', 'split_val_48')}
print({k: len(v) for k, v in s.items()})
print(len(s['split_val_48'] & s['split_train']))  # observed 180
print(len(s['split_val'] & s['split_train_48']))  # observed 664
print(len(s['split_train_48'] & s['split_val_48']))  # observed 0
print(len(s['split_train'] & s['split_val']))  # observed 0
```

The sizes observed were 1,482/831 and 1,966/347. These calculations assume a common corpus ordering; that ordering still needs independent lineage verification across caches/checkpoints. They prove index-set relationships, not physical duplicate or measured-label counts.

Recorded VAE best validation IoU and parameter count were extracted from raw JSON, not independently regenerated. Diffusion completion history and CFD case count are historical record reads, not fresh training or solver evidence.

## Coverage boundary

Verified so far: approved-scope readback, isolated/live HEAD distinction, immutable copied input capture, sharing-lock behavior, current route rejection, resource admission status, split-index arithmetic. Unverified: checkpoint metadata/source pairing, sample lineage, family leakage beyond index sets, untouched evaluation data, genuine conditioned generation, physical units and canonical CFD validation, figure consistency, current scientific suite, manuscript compilation and ten reviewer verdicts.

Final initial-slice check: all 42 copied inputs independently rehashed against the v2 manifest, zero mismatches; manifest hash unchanged. Isolated tracked diff remained empty (only this session's untracked docs/aegis additions). Live HEAD remained 5b5e8be781fdd9aa1bd87c91ca398315cbbe0bc8. Resource guard later reported 5.18 GiB free; vmmemWSL working set 1,335,033,856 bytes. The changing process/resource picture is not permission to start competing compute. Goal readback confirmed active and armed. No task-owned background job exists to collect.

## Goal round 1 verification extension

Read-only ZIP/pickletools/npy-header audit (no unpickling or tensor loading) wrote lineage-metadata-audit.json and confirmed all four external checkpoint/sample digests still match initial pins. NumPy/JSON-only analysis wrote manifest-label-census.json and cfd-independent-unit-audit.json. Numeric case grouping, identical solver-repeat checks, per-regime medians and Cd*area diagnostics were recomputed from raw records, not copied from their favorable aggregate conclusions. No solver was run.

Frozen CFD/provenance addendum:12files; manifest SHA25622179355d3861ba312c9d49b0ab617ebb4fac3c4075ccfc244f70d2366009046. Prospective protocol SHA25613ecfeaf5a5876abb0e2f025d232824b1eca2ddf5102211f85802998afd71f02, with separate seal JSON; no new confirmation experiment has run. Scientific-reconciliation.md and research_programme/release_dec07/CLAIMS_EVIDENCE.md document the resulting permissible/unsupported claims.

Final round command checked54pinnedcopies,28localreportlinks,sixgeometry-count assertions,fourexternalpinassertions and protocolhash; all passed. Snapshot test command rerun afterward returned PASS: locked-file classification, accessible-copy hash, no-overwrite, source preservation (4 checks). No maintained implementation changed in this round. Research/model/CFD full suites, physical validation, manuscript compilation and independent review remain unrun.

Primary external facts fetched successfully: AircraftVerse https://arxiv.org/abs/2306.05562 and https://zenodo.org/records/6525446; units/examples via https://raw.githubusercontent.com/SRI-CSL/AircraftVerse/main/README.md; ordinary latent diffusion prior art https://arxiv.org/abs/2112.10752. Two web-search batches yielded no results and an attempted AircraftVerse HTMLv2 was404; primary abstract points to v1. Do not infer lack of related work from the search misses or claim a full-text novelty review.

## Goal round 2: tested reproducibility code and working PDFs

Maintained analyzer and synthetic tests now live under research_programme/release_dec07/. Red/green timeline:13missingimplementationfailures ->13pass; missingcommandassertionfail ->14pass; threeunsafeaggregationassertionsfail ->17pass; output-inside-frozen-evidenceassertionfail ->17pass. Final scoped17tests pass after the final implementation edit. Snapshotter4checks also pass. Generated run002/run003 analysis bytes identical, SHA25606fc3675229a7bf33db7ec19276167ea1ee1db2bd5594528d64632602373a448. Independent prior arithmetic comparison matched20CFD/split values. Sourcefile hash3d11967441da2bc67ee7a5b7e447109d79b2d7a6d17a1ea6bffc767225f71956, testhash9a8667ec555217034125b3aa33d57379af2588d1db6bba51a8bd696713ac96cd.

Working original-topic manuscript and supplement compiled successfully with Tectonic. Initial offline missing-font failure retained. A bounded serial resource-fetch retry succeeded; final offline cached rebuild succeeded with60secondsperownedchild caps. Job IDs pwsh-0739ebf6a58844e8(failed),pwsh-c699fc1e6a794f24(success),pwsh-089d96cfa9364b76(success) all collected. Only public TeX resources were fetched; no manuscript upload or model/solver run.

Current working-build-receipt-v1.json records manuscript7pages74742bytes SHA25675c116ac1867439c382b78dac2ff177ace46ef14d5bee790333bbcd5265ee02f and supplement4pages51665bytes SHA256bcaa23c0a6355cbd386428383452ca3a359c1414e39b6ab4662e7a291148c7fa. PDFtext checks verified4/4uniquegeometrydenominator,+57.00normalizedendpointreversal,not-readylanguage and no unresolved??references. Maincover/table and supplementcover/table rendered and inspected; not fullpagecensus. NonfatalFontconfig/internalboxwarnings retained. These are working drafts with explicit scientific no-go and unrun independent review, not completed research deliverables.

No completion or submission-readiness claim follows from this bundle.
