# Runner re-review v2 — adjudication and remediation status

Route: OpenCode `surplus/deepseek-v4.1-flash-1017`, guarded child, completed in 144 s at 112 MB peak. Session `ses_aircraft_runner_review_v2`; final text at [review-results.md](<review-results.md>). The reviewer received five source files (59,004 bytes, hashed) plus provenanced runtime context. Verified independently rather than accepted wholesale: every Critical was checked against the code by `Select-String`.

| # | Severity | Claim | Verified in code? | Status |
|---|---|---|---|---|
| 1 | Critical | Sampler args and `>0` threshold hardcoded; `protocol_config()` gates but does not drive the run | **Confirmed**: `net.sample(...,n_steps=20,t_start=None,a_floor=0.01)` is literal; `>0` literal | OPEN — the run used those values, which equal the config, so the artifact is consistent with the config but not *bound* by it |
| 2 | Critical | `inference-inputs.json` timesteps are a local reimplementation | **Confirmed**: `(net.ab>=0.01).nonzero()` | OPEN — the receipt's timestep list cannot certify the sampler's own schedule |
| 3 | Critical | No `sys.path` scrub; leak check only covers `gd%` names | **Confirmed**: no `sys.path` edit; `cpu_environment` copies `os.environ` | OPEN — the frozen import hardcodes the absolute path and the file is `exec_module`'d from `FROZEN`, so an inherited `PYTHONPATH` would not relocate it. But an inherited module under another name is undetected, and the record over-claims "strips the whole subtree". Wording must be corrected |
| 4 | Important | Size+mtime stability, no content hash in child | Confirmed by inspection | OPEN |
| 5 | Important | Pre-`try` failures emit no terminal receipt | **Refuted as stated**: the quoted region is assignment-only (`pin_sources`, `read_whitening`, `admission`, `create_output`) and truthfully runs before `try`. Failures in it still reach module level with no receipt, so the concern is real and narrower: add an outer guard | OPEN (narrowed) |
| 6 | Important | Weights read from live tree, no archive copy | **Confirmed** | OPEN — the amendment and readme must say weights are hash-pinned live, not archived |
| 7 | Important | Runner source unpinned in manifest | **Confirmed** | OPEN |
| 8 | Important | Case digests not reconciled; orphan `.npy` admitted | **Confirmed** | OPEN |
| 9 | Important | `protocol_config` still says 1.5 GiB | **Confirmed**: `'memory_bytes': 1536*1024**2` | OPEN — and this is what the run's `preflight.json` recorded. Must be corrected and disclosed |
| 10 | Important | `*1024` fallback and free-vs-total confusion | **Confirmed**: `total_memory_size()*1024` | OPEN |
| 11 | Important | "4 GiB cap" is a 25 ms RSS sample | **Confirmed by design**; already labelled fire-then-measure | CLOSED as disclosure; add receipt label |
| 12 | Minor | `record_case` counts vs coerced array | Minor | OPEN |
| 13 | Minor | Exclusive writes non-atomic | Confirmed | OPEN |
| 14 | Minor | Refusal sidecars in code dir | Confirmed | OPEN — accepted trade-off for refusal evidence; should be documented |
| 15 | Minor | Vacuous test, pinned host total | **Confirmed**: `assertEqual(called,[])` | OPEN |

## What this changes about the paper

The reviewer's blocking sentence is correct for a strict reading: the three samples can currently be certified only as produced by this runner and its recorded configuration, not as a protocol-*bound* result with an independently verified sampler schedule. The manuscript's negative result can still stand as an observation, but the word "sealed" overstates the artifact. The manuscript and amendment must say "run once under the recorded settings; sampler schedule receipt is a reference reimplementation".

## Proposed next slice

Apply findings 1, 2, 5, 9, 10, 15 (engineering, testable in scoped suite), then 3, 4, 6, 7, 8. Do not re-run the pilot until the protocol binding (1) and schedule capture (2) are fixed, because a second run is only meaningful once the receipt actually proves what ran.

## Counts

- From lines matching `**\d+\.` in the review text: 15 findings — 3 Critical, 9 Important, 3 Minor. Exact section attribution must be re-derived if the ledger is cited.