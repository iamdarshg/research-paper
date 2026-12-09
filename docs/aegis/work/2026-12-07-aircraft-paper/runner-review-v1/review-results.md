## Review: pilot runner (parent/guard + CPU child), packet-only

### Critical

**C1 — Watchdog output-budget check can abort the run and leave no terminal receipt.**
`pilot_safety.run_owned`, loop body: `sum(p.stat().st_size for p in log_dir.iterdir() if p.is_file()) > output_bytes`. `Path.is_file()` swallows `OSError`; the following `p.stat()` does not. `log_dir` is `OUT`, and the child writes `cases.json` three times through `write_json(exclusive=False)` → `os.replace`, which unlinks `cases.json.tmp` mid-directory while the watchdog enumerates. A `FileNotFoundError` there is not caught (only `working_set_bytes` is wrapped in `except OSError`), so it escapes `run_owned`, the child is killed in `finally`, `parent_main` raises, and neither `outputs.json` nor `terminal.json` is written. Probability is low (a few µs window vs. 25 ms polling), consequence is loss of the single bounded attempt *and* the acceptance-required exit receipt. Minimum remedy: wrap the size sum in `try/except OSError` and skip vanished entries.

**C2 — Projection sheet can render a case whose receipt says null.**
`pilot_runner.child_main`, `sample()` sets `projections[regime] = ...` **before** `require_stable_sources(...)` and before `p.open('xb')` / hashing, and `execute_cases` converts any later exception into `{'status':'null', ...}`. `write_projection_sheet` branches only on `if regime not in projections`, so the rendered grid appears with no "no completed output" note.
*Valid-case counterexample:* decoder output finite, whitening undo correct, then `require_stable_sources` detects an mtime change on `diff_s0.pt` → `dash` row is `null` with reason `ValueError: source changed after preflight hash`, no `dash.npy` on disk, yet `projections.svg` draws a full dash occupancy panel and `outputs.json` has no entry for it. That is exactly the "no silent success / every completed case" rule inverted. Remedy: populate `projections` only after the `.npy` is written and hashed, or pass `{k:v for k,v in projections.items() if records[k]['status']=='complete'}`.

### Important

**I1 — Import isolation is recorded, not enforced.** `child_main` records `sorted(sys.modules)` in `inference-inputs.json` (after `spec.loader.exec_module`), satisfying "record transitive imports", but there is no assertion that `model.__file__` resolves to `SOURCES['model'][0]`, no guard against a second `gd` package resolving from `LIVE`/cwd, and the six-file lock does not cover any sibling module `ldm.py` may import. Protocol §Source lock 3 requires *prevention*. Remedy: assert resolved `__file__` equality and reject any `gd*` entry in `sys.modules` whose path is not under `FROZEN`.

**I2 — Mutable-source window between stat check and each load.** `require_stable_sources(pre['sources'])` runs once near the top of `child_main`; `torch.load(prior)`, `torch.load(vae)` and `targets` read happen later, after whitening read and model exec. A same-size/mtime-preserving replacement inside that window is caught only by the parent's post-run `pin_sources()`, i.e. *after* samples exist. Remedy: re-stat the specific file immediately before its own load/read.

**I3 — Terminal-receipt invariant is only best-effort.** In `parent_main`, `json.loads(cases.json)`, `free_memory()` (`free_memory_after`), and the manifest block are unguarded. Any raise skips `terminal.json`. Same class as C1. Remedy: wrap the whole post-`create_output` body in `try/except BaseException` with a single `finally` that always emits `terminal.json` with a failure status.

**I4 — `ck['ema']` presence is unverified and may burn the attempt.** The packet states the trainer's `state_dict` *returns* the shadow. If `diff_s0.pt` therefore carries EMA weights in `sd` and has no `ema` key, `merge_ema` → `validate_ema` refuses with `EMA parameter key mismatch`. That refusal is correct per protocol (no raw-weight fallback), but it converts the one allowed attempt into a null. Remedy: a read-only key/shape inspection of the checkpoint before launch; do not relax the refusal.

**I5 — Timestep receipt is a reimplementation, not the sampler's own schedule.** `ok=(net.ab>=0.01).nonzero(); hi=... 499`; `int(round((19-k)*hi/19))`. Python `round` is banker's rounding and the `499` fallback is a guess; the frozen DDIM may select differently. The receipt can therefore misreport the "actual selected timestep sequence". Remedy: derive the receipt from the same helper the sampler uses, or fail if it cannot.

**I6 — Admission evidence is narrower than the protocol and I/O is double-counted.** `admission()` + `free_memory()` cover only gate JSON and available physical bytes; no top working sets and no `vmmemWSL` before/after as the protocol requires. Separately, `parent_main` calls `pin_sources()` twice (pre-launch, post-run) plus an unused `mu,sd=read_whitening(...)` in the parent — roughly a second full streaming hash of ~342 MiB `latents.npz` plus checkpoint bytes, against a stated 1 GiB total source-I/O envelope. Remedy: stat-only post-run verification, and either drop the unused parent whitening read or justify it as a named preflight step.

### Minor

- `outputs.json` is built from `files` enumerated *before* `outputs.json` and `terminal.json` exist, so the "final manifest" omits both.
- `run_owned` `finally` can itself raise `TimeoutExpired`; `torch.set_num_interop_threads(1)` raises if interop work already started.
- EMA dtype not checked; `load_state_dict` would silently cast a non-float32 shadow.
- `combine_result` never confirms listed `output` files exist or match their recorded `sha256`.
- `test_preflight_is_required_before_case_execution` asserts on a `called` list nothing appends to — vacuous.
- Untested seams: the `launch.json` ident/2 s handshake, `merge_ema`'s real `descriptor` glue, and the whole `child_main` `sample()` closure (whitening undo, `.npy` write, hash). Those are precisely what the first model attempt depends on; the stdlib watchdog tests themselves are genuinely good.

### Decision

**NO-GO** for the single bounded attempt as attached. Gates to convert to GO, all cheap and all protective of the one attempt: (1) guard the watchdog size sum (C1); (2) gate `projections` on persisted+hashed output (C2); (3) always emit `terminal.json` (I3); (4) read-only `ema`-key inspection of `diff_s0.pt` before launch (I4). I1/I2/I5 should be fixed or explicitly accepted as residual risk in the receipt.

**Residual uncertainty:** I cannot verify the frozen `ldm.py`/sampler internals (`sample`, `ab`, `dec`), the `SOURCES` hash constants, `gate.ps1` output shape, checkpoint contents, or actual Torch RSS against the 1536 MiB cap. No real model load or sampling has occurred, so the CPU-path ABI, import-graph, and memory behaviour are unproven at runtime. This is advisory scope review only, not whole-paper acceptance.