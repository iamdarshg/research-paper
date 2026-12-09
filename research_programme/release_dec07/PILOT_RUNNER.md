# Epoch-3000 exploratory sampling pilot

**Not scientific confirmation and not yet model-executed.** Protocol: [v2](<../../docs/aegis/work/2026-12-07-aircraft-paper/pilot-protocol-v2.md>). Contract: [approved runner spec](<../../docs/aegis/work/2026-12-07-aircraft-paper/pilot-runner-spec.md>).

## Code and tests

- [pilot_runner.py](<pilot_runner.py>): fixed-source preflight, capped whitening reads, guarded parent/child execution, strict EMA including floating buffers, three fixed cases, incremental failure records and fixed-selection voxel projections.
- [pilot_safety.py](<pilot_safety.py>): CPU environment, hash and output guards, Windows RSS probe, owned-child timeout/RSS/output watchdog.
- [runner tests](<tests/test_pilot_runner.py>) and [safety tests](<tests/test_pilot_safety.py>) use small synthetic inputs and dummy processes; they do not import Torch or demonstrate model compatibility.

Run the scoped suite from the isolated repository root:

```powershell
& 'C:\Program Files\Python312\python.exe' -B -m unittest discover -s research_programme/release_dec07/tests -v
```

Observed42tests passed, including22existing evidence-analysis regressions. [Preflight receipt](<../../docs/aegis/work/2026-12-07-aircraft-paper/pilot-preflight-validation-v1.json>) records implementation hashes and actual source/whitening checks. Normalize statistics are finite,96channels, shape1x96x1x1x1 and positive sd; this does not validate their training-data derivation.

## Execution — only after admission and review

Use a managed background shell job, never an unbounded inline model run:

```powershell
& 'C:\Program Files\Python312\python.exe' -B research_programme/release_dec07/pilot_runner.py --run
```

The parent reruns the global resource gate and checks native Windows available memory before launch. At least4GiB and heavy-job admission are required. No model imports occur in the parent. The child is limited by a120second,1536MiB sampled-working-set watchdog with25ms checks, one CPU thread, no visible CUDA devices and a10MiB output-size monitor. This is sampled enforcement, not an OS-level allocation reservation; transient allocations between checks are not bounded by that monitor. The child contract forbids subprocess spawning; it is a known scientific backend, not an arbitrary-program sandbox.

Only one exclusive `pilot_epoch3000_v2` output directory is supported; if it already exists, stop and inspect it. There is no automatic retry after timeout/OOM and no output-directory override. Every completion claim must read `terminal.json`, case statuses, child stderr and output hashes, not just a parent exit code. Source mutation invalidates the result. A parent failure outside the guarded-child lifecycle can leave a partial directory; do not delete/reuse it to force a clean run.

The model backend has not been runtime validated. One advisory code review was completed on the approved OpenCode route; its critical findings on the watchdog race, false projection panels and missing terminal receipt have been fixed with regressions. Residual gaps: vmmemWSL/top-worker admission evidence, an unverified timestep receipt, and no real Torch attempt yet. See [remediation](<../../docs/aegis/work/2026-12-07-aircraft-paper/runner-review-v1/remediation-v1.json>). The tests cover only their named control paths. Projection sheets show voxel axes, not verified physical orientation, and include failed/unavailable outputs. No claim of aircraft usefulness, steering efficacy, dimensional drag, airworthiness or submission readiness follows from a successful pilot.
