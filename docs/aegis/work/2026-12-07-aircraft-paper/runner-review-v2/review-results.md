## Findings

**1. The frozen protocol config is not the config that runs — sampler arguments and the binarization threshold are independent literals**
Severity: **Critical**
`research_programme\release_dec07\pilot_runner.py`
```python
 generator=torch.Generator(device='cpu').manual_seed(17)
 z=net.sample(1,c,device='cpu',w=1.0,generator=generator,sampler='ddim',s_max=6.0,n_steps=20,t_start=None,a_floor=0.01)
 ...
 vox=(logits[0,0]>0).to(torch.uint8).numpy()
```
`protocol_config()` supplies `seed/n/n_steps/w/s_max/t_start/a_floor/threshold`, and `require_preflight` gates on `d['config']!=safety.protocol_config()` — but nothing reads those keys; the executed values are hardcoded here (and `n=1` is the literal `1`, `threshold=0.0` is the literal `>0`). Editing `protocol_config()` changes the receipt and not the run, so the preflight gate attests parameters that were never used.
Remedy: derive every `net.sample(...)` argument and the `> threshold` comparison from `safety.protocol_config()`, and assert the passed tuple back into `inference-inputs.json` after the call.

**2. `inference-inputs.json` timesteps are a guess, not the sampler's schedule**
Severity: **Critical**
`pilot_runner.py`
```python
 # Reproduce the exact selected timestep construction in the frozen sampler for the receipt.
 ok=(net.ab>=0.01).nonzero();hi=int(ok[-1].item()) if len(ok) else 499
 steps=list(dict.fromkeys(int(round((19-k)*hi/19)) for k in range(20)))
 if steps[-1]!=0:steps.append(0)
```
This is a locally reimplemented schedule that ignores `s_max=6.0`, `a_floor=0.01`, `t_start=None` and `n_steps` semantics, and nothing compares it to what `net.sample` actually iterated. It can silently certify a schedule the frozen code never used, and the `499` branch is an invented fallback. The receipt is therefore an assertion about somebody's memory of `ldm.py`.
Remedy: capture the real schedule — wrap/echo the frozen sampler's timestep iterator (or have the frozen module expose it) and record the observed list; refuse to write the receipt if nothing was observed.

**3. There is no `sys.path` scrub at all, and the leak check only inspects `gd`-prefixed modules**
Severity: **Critical**
`pilot_runner.py`
```python
 spec=importlib.util.spec_from_file_location('_frozen_aircraft_ldm',SOURCES['model'][0])
 ...
 leaked=[k for k in sys.modules if (k=='gd' or k.startswith('gd.')) and not Path(getattr(sys.modules[k],'__file__','') or 'null').resolve().is_relative_to(FROZEN)]
```
The packet lists "strips the whole `research-programme` subtree from `sys.path`" as a production change; no `sys.path` manipulation exists in either file, and `safety.cpu_environment()` copies `os.environ` verbatim, so an inherited `PYTHONPATH` pointing at `D:/CodeProjects/research-paper` reaches the child intact. The only detection is a `sys.modules` scan for names beginning `gd`, so a live module imported under any other name (`research_programme.*`, a bare `ldm`, a re-export) passes unnoticed; `sys.path` is never recorded, and `imported_modules` is recorded but never asserted against anything.
Remedy: build the child environment from a whitelist (drop `PYTHONPATH`/`PYTHONHOME`), set `sys.path` explicitly before the import, record `sys.path` in `inference-inputs.json`, and fail on any loaded module whose `__file__` resolves outside `{FROZEN, stdlib, site-packages}`.

**4. Source "stability" is size+mtime only, and the child never hashes the bytes it parses**
Severity: **Important**
`pilot_runner.py`
```python
def require_stable_sources(pins):
    for item in pins.values():
        st=Path(item['path']).stat()
        if (st.st_size,st.st_mtime_ns)!=(item['bytes'],item['mtime_ns']):
```
The model file, both checkpoints, `latents.npz` and `targets.json` are parsed by path in the child; the preflight `sha256` is never recomputed against the bytes actually consumed, and a same-size rewrite with `os.utime` restoring the timestamp is accepted. `Path(model.__file__).resolve()==...` proves path identity, not content. The only content check is the parent's before/after hash, which is not the read that produced the samples.
Remedy: in the child, open each source once, hash the buffer in memory, compare to the pinned digest, then parse from that buffer (or from the same handle) — and state the revised I/O budget honestly instead of claiming stat equality is equivalent.

**5. Parent failure paths before the `try` emit no terminal receipt at all**
Severity: **Important**
`pilot_runner.py`
```python
    admitted={'gate':draft['gate'],'free_bytes':draft['free_bytes']}
    sources=pin_sources();mu,sd=read_whitening(SOURCES['normalization'][0])
    admitted=admission()
    safety.create_output(OUT,HERE,LIVE)
    result={'status':'parent_error',...}
    try:
```
`admission_draft()` (top of function, `check=True` on `pwsh`), `pin_sources`, `read_whitening` on the live `latents.npz`, the second `admission()`, and `create_output` all execute outside the `try/finally`; any of them raising reaches the module-level handler, which writes `child-error.json` only when `--child`, so a parent run leaves nothing behind. This directly contradicts the claimed "terminal receipt is emitted on all parent exceptions".
Remedy: move `result` initialisation and the `try` above the first post-refusal statement, so everything after the queued-receipt branch is inside `try/finally`.

**6. Checkpoints and normalization are read from the mutable live tree, with no archived copy**
Severity: **Important**
`pilot_runner.py`
```python
    'prior': (LIVE/'runs_ldm/diff_s0.pt', '7c4ada...'),
    'vae': (LIVE/'runs_ldm/vae.pt', 'cd81db...'),
    'normalization': (LIVE/'runs_ldm/latents.npz', 'e056cf...'),
```
Only code (`gd/ldm.py`) and `regime_targets.json` come from `evidence-v2/research_programme`. The three inputs that determine the geometry are pinned to a live working directory by a hash recorded at preflight, and no byte copy is retained in the evidence tree. If the training run rewrites `runs_ldm/vae.pt`, the pilot is no longer reproducible and the "frozen inputs" statement is unsupportable for the two files that matter most.
Remedy: copy the three live inputs into `evidence-v2/.../inputs/` at pin time and load from the frozen copies (or state explicitly, in the protocol and the paper, that weights are live-pinned by hash with no archive).

**7. The runner's own source is unpinned and absent from the manifest**
Severity: **Important**
`pilot_runner.py`
```python
        files=[p for p in OUT.iterdir() if p.is_file()]
```
`SOURCES` pins the protocol markdown and the model but not `pilot_runner.py` or `pilot_safety.py`; `outputs.json` hashes only files inside `OUT`. `inference-inputs.json` records `torch`, `numpy` and `python` versions but no runner digest, so the artifacts cannot be bound to the code under review. The claim "this runner produced this result" rests on file layout.
Remedy: add `sha256` of `pilot_runner.py` and `pilot_safety.py` (and the test file digests) to `preflight.json` and to `inference-inputs.json`.

**8. Case digests in the terminal receipt are never reconciled with the files on disk, and orphan `.npy` files are silently admitted**
Severity: **Important**
`pilot_runner.py`
```python
def combine_result(child, cases):
    result=dict(child)
    result['cases']=safety.finish_cases(cases, child['status'])
```
The parent's manifest hashes every file, and `terminal.json` repeats the child's self-reported `sha256`/`shape`/`occupied_count`, but no comparison is made. Because `record_case` writes the `.npy` and `execute_cases` writes `cases.json` afterwards, a watchdog kill in between leaves an `.npy` that belongs to no case and appears in the manifest unlabelled — a reviewer can read it as a completed sample while `terminal.json` says `null`. An all-zero `vox` also records `status: complete`, indistinguishable from a dead decoder.
Remedy: after `execute_cases`, assert each `cases[r]['sha256']` equals the manifest entry for `r+'.npy'`, mark any `.npy` without a matching complete case as an orphan, and give `occupied_count == 0` its own status.

**9. The frozen config still records a 1.5 GiB budget while the code enforces 4 GiB**
Severity: **Important**
`pilot_safety.py`
```python
            'timeout_s': 120, 'memory_bytes': 1536 * 1024**2}
```
`preflight.json` and `inference-inputs.json` embed this dict; the enforced watchdog is `PILOT_MEMORY_BYTES=4*GIB`. Nothing reads `config['memory_bytes']`. The receipt therefore states a budget the run did not honor — the exact unit-error remnant the remediation claims to have cleared, surviving as a decorative field that gates admission via the config-equality check.
Remedy: delete `memory_bytes` from `protocol_config()` or set it to `4*1024**2*1024` and derive `PILOT_MEMORY_BYTES` from it; likewise stop duplicating `timeout_s=120` as a literal.

**10. Memory accounting is inconsistent and partly dead: a bytes value is multiplied by 1024, and free bytes are treated as total**
Severity: **Important**
`pilot_runner.py`
```python
def configured_total_memory_bytes():
    total=getattr(free_memory,'last_total',0)
    if total<=0:total=total_memory_size()*1024
    return total_memory_bytes(total)
```
`total_memory_size()` already returns bytes (`kb*1024`), so the fallback yields a total 1024× too large. `validate_admission(gate, free_bytes)` defaults to `memory_thresholds(free_bytes)`, feeding *available* RAM into a function documented as taking *total*. `user_budget_bytes` is produced and never used anywhere except the test, and `validate_admission`'s `launch_threshold_bytes < pilot_memory_bytes` branch is unreachable because `launch = max(...)`. The enforced cap is simply the constant, so all of this arithmetic is unverified decoration.
Remedy: remove the `*1024`, take total as an explicit parameter (never free), delete `user_budget_bytes`/`user_budget_usable_bytes` or use them, and drop the unreachable invariant.

**11. The "4 GiB child cap" is a 25 ms sample of resident working set, not a cap**
Severity: **Important**
`pilot_safety.py`
```python
            try:
                rss = working_set_bytes(child.pid)
            ...
            if rss > memory_bytes:
                status = 'memory_limit'
```
`WorkingSetSize` excludes trimmed/standby and says nothing about committed memory or address-space reservation, and the 25 ms polling can miss a transient spike. `terminal.json` reports `pilot_memory_bytes` and `peak_observed_rss`, so a reader can check the distinction — but the protocol and packet language ("4 GiB child RSS watchdog", "cap") overstates it as an allocation bound.
Remedy: label it "sampled resident set, 25 ms, best effort" in the receipt and the protocol, and use peak committed bytes (`PagefileUsage`) if a memory bound is what is being claimed.

**12. `record_case` describes the in-memory array while hashing the coerced bytes, and does not fsync**
Severity: **Minor**
`pilot_runner.py`
```python
    with p.open('xb') as f:
        np.save(f,np.ascontiguousarray(vox,dtype=np.uint8),allow_pickle=False)
    data=p.read_bytes()
    return {...'shape':list(vox.shape),'dtype':'uint8','occupied_count':int(vox.sum()),'occupancy':float(vox.mean())}
```
`shape`/`occupied_count`/`occupancy` come from `vox`, but what is written is `vox` after `uint8` coercion — a non-uint8 input with values outside 0–255 would wrap in the file while the counts describe the original. There is also no `os.fsync`, so a power loss leaves a truncated `.npy` whose recorded digest never existed on disk.
Remedy: compute the persisted array once (`arr=np.ascontiguousarray(vox,dtype=np.uint8)`), save `arr`, derive the counts from `arr`, and fsync the handle before closing.

**13. "Atomic" receipts are non-atomic in exclusive mode, and the child races the parent on `launch.json`**
Severity: **Minor**
`pilot_runner.py`
```python
    if exclusive:
        with path.open('x', encoding='utf-8') as f: f.write(text)
```
`write_json` is documented as writing "atomic task-owned receipt updates", but only the non-exclusive branch does tmp+`os.replace`. The child polls `while not launch.exists()` — existence can precede the flush — then immediately `json.loads(launch.read_text())`, so a partial read is possible; the same applies to `preflight.json`, `inference-inputs.json`, `outputs.json` and `terminal.json`. Separately, a stale `cases.json.tmp` left by a hard kill makes every later `open('x')` fail.
Remedy: write exclusive artifacts to a temp name with `O_EXCL`, fsync, then `os.replace`; and have the child retry the parse for the remainder of its deadline instead of trusting existence.

**14. Admission-refusal history is written into the code directory and the first observation is destroyed**
Severity: **Minor**
`pilot_runner.py`
```python
        observed=HERE/'pilot_admission-observed.json'
        write_json(observed,draft,exclusive=not observed.exists())
```
These two sidecars live beside `pilot_runner.py`, outside `OUT`, outside the manifest, outside the output-size and file-count limits, and outside `create_output`'s live/release guards — a refusal mutates the release directory. `exclusive=not observed.exists()` overwrites each attempt, so only `attempts` survives; the note says so, but that means the refusal sequence is unauditable while the manuscript claims a single end-to-end run.
Remedy: append refusal observations as per-attempt files (`admission-refusal-<n>.json`) under a task-owned subdirectory, and include them in whatever the run manifest covers.

**15. Retired-path and test defects that will mislead the next reviewer**
Severity: **Minor**
`tests\test_pilot_runner.py`, `pilot_runner.py`
```python
        self.assertEqual(self.m.total_memory_size(), 24333932 * 1024)
...
            self.assertRaises(ValueError,self.m.require_preflight,out)
            self.assertEqual(called,[])   # `called` is never appended
...
    def test_record_case_npz_hash_and_null_on_mismatch(self):
```
The total-memory assertion is pinned to one host; `test_preflight_is_required_before_case_execution` asserts on a list nothing writes, so it proves only that the function raises on an empty directory; the `record_case` test name promises a null-on-mismatch path that does not exist in `record_case`. In the runner, `total_memory_size()`'s non-Windows branch returns a 4 GiB *threshold* as a byte *total*, so `configured_total_memory_bytes()` can report a fabricated 16 TiB host.
Remedy: read the host total from the probe rather than a constant, assert on the observed exception and the absent file rather than a vacuous list, rename or implement the mismatch case, and delete the non-Windows branches in `total_memory_size`/`configured_total_memory_bytes` since `free_memory()` already refuses non-Windows.

---

Yes — findings 1, 2 and 3 block publication of the negative result as currently framed, because the artifacts do not establish which protocol, which timestep schedule, or which module tree produced the three samples, so the result is reportable only as an unreproducible observation rather than a protocol-bound negative finding.