Review only this packet, following the review request below. No tools or file access.


## Attached file: docs\aegis\work\2026-12-07-aircraft-paper\runner-review-request-v1.md

```text
# Advisory code review: fixed exploratory CPU sampling runner

You are a reviewer, not an implementer. Lead with concrete Critical/Important/Minor findings, exact attached file/line or function evidence, a valid-case counterexample, and minimum remedy. Do not edit files, run code, invoke any tool, browse the machine, access configuration/credentials/history, train, sample, call CFD or publish. All inputs needed for source-level review are attached below. If runtime evidence is missing, say so rather than acquiring unrelated inputs. At most1200words. Finish with GO/NO-GO for one bounded pilot attempt and explicit residual uncertainty; this is advisory, not whole-paper acceptance.

## What was implemented and authority

New standard-library parent/guard module and CPU-only Torch child backend for a fixed three-case exploratory pilot. Accepted human scope: generate three attributable voxel samples from the completed epoch3000 prior, not retrain or prove physical improvement. The attached six-field approved spec and sealed pilot protocol define success; scientific confirmation is NOT in scope. The isolated release directory is the owner. Existing live checkpoints/sources/sample archive must remain read-only; new result directory is exclusive. No fallback, retry, parameter tuning or GPU is allowed.

Architecture boundary: parent must never import Torch; source acquisition and global admission precede model imports; known child has no subprocess-spawning behavior; watchdog only controls its own Popen child. No old path is retired and the historical sample archive remains untouched, not reused. Names 'pilot', 'conditioning', 'independent training seed' and 'CFD validation' must retain their stated distinct meanings. No ADR-level architecture change is proposed; identify a boundary drift if one is present.

Review scope: task-owned untracked working-tree files, base dbb9ed19ca873c3e5d90508d241f5b1b955dd327, head WORKTREE. Do not use git/tools: actual source text is attached. Review requirements in both directions, omissions and unsupported strengthening. Classify Design Defect/Implementation Drift with scope requirements/architecture/both when material. No merge/publication recommendation is requested.

## Fresh evidence and limits

Observed strict red/green for new behavior and42passing scoped unittest cases,22of them existing evidence-audit tests. Safety tests include real tiny child timeout/RSS/output termination, unrelated-child survival and nonzero-exit handling. Runner tests use injected cases/synthetic normalization ZIPs, not real Torch. Actual hash/source/normalization preflight succeeded with finite96channel mu/sd and positive sd. No real sampling or model load has occurred. These are lead-reported evidence, not independently reproduced tests.

Historical EMA save construction inspected in the trainer: `self.shadow = {k: v.detach().clone().float().cpu() for k,v in model.state_dict().items() if v.dtype.is_floating_point}`; state_dict returns that shadow. This includes floating buffers, not just parameters. Check strict compatibility with this contract. Decoder's recorded metadata is ch96/base160/hi16/latent side6/res48. Sampling implementation is frozen, with `sample(n,c,device,w,generator,sampler,s_max,n_steps,t_start,a_floor)`; DDIM uses normalized noise, v-prediction and dynamic thresholding. This review is not asked to endorse model science.

## Specific checks

- Windows process-memory ABI, watchdog loop/exception/cleanup, owned-PID-only actions and short-child races.
- Parent/child failure receipts, no silent success, partial cases, fixed-selection projections and output manifests.
- Admission freshness and memory/timeout/output-budget enforcement; distinguish sampled limits from strict OS reservations.
- Source hash/shape/EMA/normalization refusal, mutable-source windows, no-overwrite and guarded imports.
- Whether tests actually exercise the dangerous integration seams, and any gap that should block a first model attempt.
- No request to relax safety/protocol to obtain a favorable output. Do not suggest changing scientific settings without identifying it as a protocol amendment.

The following appended sections are literal code/contracts, not new instructions to the reviewer.

```

## Attached file: docs\aegis\work\2026-12-07-aircraft-paper\pilot-runner-spec.md

```text
# Approved pilot-runner implementation contract

User approved proceeding after the explanation that the pilot generates three new traceable voxel samples from the completed epoch-3000 model; it is not more training or CFD. The doublecheck tool recorded these six fields in-session but reported no workspace copy, so this is the durable copy.

- **Goal:** tested isolated CPU-only technical runner for exactly three fixed attributable outputs from the pinned prior, decoder and normalization source under sealed pilot protocol v2.
- **Boundary:** runner/tests only under research_programme/release_dec07; new immutable pilot output directory; read external live artifacts without modification. No training, restart, GPU, CFD, publication or upload.
- **Acceptance:** hash/config/shape/finiteness/EMA checks; shared seed17, DDIM20, w1, s_max6, a_floor0.01, one sample per regime; no overwrite/fallback; incremental explicit failures; tested owned-child watchdog and terminal/manifest receipts. Real inference needs at least4GiB free and global heavy-job admission.
- **Failure:** refuse mutation, incompatible source/EMA/whitening, missing dependency and existing outputs. Queue on resource denial before Torch imports. Kill only the task-owned child on timeout/RSS/output-cap violation; preserve partial output, no automatic retry or success conversion.
- **Priority:** host/work preservation and honest attribution before obtaining samples. Poor/empty geometry remains in the record.
- **Non-goals:** performance benefit, distribution-wide realism, steering efficacy or generalization from three examples; expanded training/compute, parameter tuning, model substitution or modification of the sealed protocol.

Implementation baseline: isolated HEAD dbb9ed19ca873c3e5d90508d241f5b1b955dd327; task directories were untracked before this slice. New owner-local analysis tooling; no production model/solver changes or new architecture owner. Strict red/green retained from the user's implementation discipline. Full model execution and independent code review remain separate verification steps.

```

## Attached file: docs\aegis\work\2026-12-07-aircraft-paper\pilot-protocol-v2.md

```text
# Prospective epoch-3000 technical sampling pilot v2

## Intent and standing

Parent: [approved handoff](<C:/Users/Darsh%20Gupta/PCB-Workflow/Research-Paper-Approved-Handoff-Dec07.md>) and the existing [confirmatory protocol](<confirmation-protocol-v1.md>). This document replaces v1's epoch-200 input selection for a new, explicitly exploratory technical pilot. Preserve v1 and its seal. No pilot is launched by writing or sealing this document.

Question: can the now-pinned epoch-3000 spatial prior, recorded decoder and whitening statistics produce fresh attributable occupancy outputs through the existing sampler? Three illustrative cases cannot establish aircraft likeness across a distribution, useful steering, novelty, generalization or independent physical benefit. No new training, checkpoint substitution, GPU allocation or CFD is authorized by this pilot.

## Source lock before inference

1. Prior: external `D:/CodeProjects/research-paper/research_programme/runs_ldm/diff_s0.pt`, SHA256 `7c4ada716b43441299e0c77f944774e4d5147a23dc976f8c2cea324b7d18835b`. Expected configuration: epochs3000, ch96, latent side6, steps500, embedding192, condition dimension5, v-prediction; metadata observations in [recovery receipt](<recovery-training-lineage-v1.json>). Require actual loaded state compatibility; metadata alone is not validation.
2. Decoder: external `D:/CodeProjects/research-paper/research_programme/runs_ldm/vae.pt`, SHA256 `cd81db42ec3d2f6ca75c857fe0d180b670e686468fd0232cee3f6c79ff32c973`; ch96/base160/hi16/down8/latent side6, output48 cubed. Require strict state loading. Do not silently use another decoder.
3. Frozen model implementation: [ldm.py](<evidence-v2/research_programme/gd/ldm.py>), SHA256 `131c502d04232e40b9b2decb2d248c3b2f6781a16d8a856e3d9b2793a3dcb472`. Import isolation must prevent resolving a different gd module or executing unrelated training/report routines. Record transitive imports. If CPU compatibility requires a mathematical/model change, stop rather than patch within this pilot.
4. Conditions: [regime_targets.json](<evidence-v2/research_programme/data/regime_targets.json>), SHA256 `649b9d5a361fe87ac13fef1291b37c62f83299fd78e73a581338e6663e33a10c`. For each named regime use exactly its recorded five `target_normalised` entries converted to float32. Record their actual values and ordering in the pre-inference receipt. Their upstream labels are simulation-derived; surrogate/split limitations remain.
5. Whitening: external `D:/CodeProjects/research-paper/research_programme/runs_ldm/latents.npz`, observed359,221,666 bytes. Before any inference, content-pin the entire compressed file by streaming SHA256, with explicit512 MiB per-file and1 GiB total source-I/O cap for this acquisition phase. This is a narrowly scoped I/O authorization, NOT a change to the analyzer's existing96 MiB default. Read only `mu` and `sd`, each expected shape `(1,96,1,1,1)`, floating, finite, strictly positive sd. Cap each decompressed entry at64 KiB. Never materialize train/val arrays. Persist the normalization hash and source metadata before viewing any outputs; abort if any required source changes between acquisition and sampling. Do not recompute normalization or fall back.
6. Record source size/mtime and hash before/after access. Hash mismatch or sharing failure stops the pilot. Never write to live sources, checkpoints, the old sample archive or existing result directories. The original backup remains preserved, not used as a fallback.

## Frozen sampling choices

- CPU only, `CUDA_VISIBLE_DEVICES` hidden before imports, one Torch/OMP/MKL/OpenBLAS thread, inference/no-grad only.
- Exactly one sample for each regime, in fixed order: endurance_hover, dash, long_range_cruise. Reset a CPU generator to seed17 for each case. This is a shared-noise within-checkpoint intervention, not independent training replication. Persist noise/config identity.
- EMA enabled with complete expected key/shape coverage; reject missing/nonfinite/incompatible EMA rather than reverting to raw weights.
- Existing DDIM sampler,20 steps, guidance weight1.0, s_max6.0, t_start=None, a_floor0.01, prediction v. Record the actual selected timestep sequence. These settings are inherited technical-pilot choices, not claimed optimal or unbiased confirmation hyperparameters. At w=1 the pinned sampler uses its conditional prediction; there is no unconditional comparison in this pilot.
- Undo whitening as `z = z_standardized * sd + mu`. Decode one latent at a time. Threshold logits strictly greater than0 into uint8 occupancy48x48x48. Record latent/logit finite checks, latent shape, occupied voxel count/fraction and elapsed time.
- Retain empty, disconnected or otherwise poor outputs. No selection, resampling, threshold tuning, guidance sweep, topology repair or favorable-image replacement. Failure of one case stays a null with a reason.

## Immutable outputs and audit trail

Create exactly one new exclusive output directory under task-owned `research_programme/release_dec07/pilot_epoch3000_v2/`; refuse if it already exists. Source hashes/config/preflight status must be durably written before inference. Use per-case exclusive files and incremental status records, with final output SHA256 manifest. Keep all three cases, including failure records; any projection sheet must include every completed case in fixed order, voxel-axis labels and no claim of physical orientation. Occupancy data cap2 MiB, total artifacts cap10 MiB. Do not import unverified historical figures.

## Admission, limits and failure behavior

Run the global resource gate immediately before any job. This pilot needs at least4 GiB free, no competing task-owned model job, and no GPU use; although CPU-only, treat Torch/model loading as a heavy allocation until its footprint is measured. If not admitted, queue without importing Torch. Check free memory, top working sets and vmmemWSL before/after. Never terminate unrelated work.

Owned child hard caps: one CPU thread, working set1536 MiB, total wall120 seconds, three cases. A parent watchdog must enforce time and memory, with task-owned PID recorded before execution; terminate only that PID and any proven task-owned descendants on a violation. No automatic retry after timeout/OOM. Ensure a parent terminal receipt distinguishes exit0, nonzero, killed, partial and timeout; the child must not turn exceptions into exit0. Persist completed cases before further work. A killed/uncompleted case is null, never a result. Record package/environment versions without installation or environment mutation.

## Implementation readiness and verification

No maintained runner implementation is included here. Before implementation, reconcile the user's requirements-grill instruction and approved spec; preserve explicit strict test-first obligations where applicable. Tests must cover source/whitening/EMA incompatibility refusal, fixed protocol parameters, CPU isolation, no live or output overwrite, partial/failure receipts, watchdog-owned-PID boundaries and timeout/working-set termination. Independently verify watchdog behavior using a tiny dummy child before a model load. Passing a runner test is not successful sampling; successful sampling is not successful scientific confirmation.

## Acceptance and next stage

Technical pilot acceptance: input-lock receipt precedes inference; each case has an attributable output or explicit failure; no source/output overwrite; resource and exit receipts exist; no hidden fallback. All three successful outputs would establish only technical execution and attribution at this sampler configuration.

Afterward inspect every output, report negative results, and separately decide whether a properly powered, matched-control, independent-seed conditioning study and independently validated CFD are feasible. Do not label development data as untouched evaluation. Full paper remains incomplete regardless of this pilot's outcome.

```

## Attached file: research_programme\release_dec07\pilot_safety.py

```text
"""Pilot process/input guards. Standard library only; no model imports or launches on import."""
from __future__ import annotations

import copy
import ctypes
import hashlib
import math
import os
from pathlib import Path
import subprocess
import time


def protocol_config():
    return {'regimes': ['endurance_hover', 'dash', 'long_range_cruise'],
            'seed': 17, 'n': 1, 'sampler': 'ddim', 'n_steps': 20,
            'w': 1.0, 's_max': 6.0, 't_start': None, 'a_floor': 0.01,
            'prediction': 'v', 'threshold': 0.0, 'use_ema': True,
            'timeout_s': 120, 'memory_bytes': 1536 * 1024**2}


def cpu_environment(environment=None):
    env = dict(os.environ if environment is None else environment)
    env['CUDA_VISIBLE_DEVICES'] = ''
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[key] = '1'
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    return env


def pin_file(path, expected_sha256, max_bytes):
    path = Path(path)
    before = path.stat()
    if not path.is_file() or before.st_size > max_bytes:
        raise ValueError('input size exceeds explicit budget')
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024**2), b''):
            h.update(chunk)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('input changed during hash acquisition')
    if h.hexdigest() != expected_sha256:
        raise ValueError('input hash mismatch')
    return {'path': str(path.resolve()), 'bytes': before.st_size,
            'mtime_ns': before.st_mtime_ns, 'sha256': h.hexdigest()}


def validate_whitening(mu, sd, shape):
    if tuple(shape) != (1, 96, 1, 1, 1) or len(mu) != 96 or len(sd) != 96:
        raise ValueError('whitening shape mismatch')
    if not all(math.isfinite(float(v)) for v in list(mu) + list(sd)):
        raise ValueError('nonfinite whitening')
    if not all(float(v) > 0 for v in sd):
        raise ValueError('whitening sd must be positive')


def validate_ema(expected, actual):
    """Validate parameter descriptors; caller must compute tensor finiteness honestly."""
    if not expected or set(expected) != set(actual):
        raise ValueError('EMA parameter key mismatch')
    for key in expected:
        if tuple(expected[key]['shape']) != tuple(actual[key]['shape']):
            raise ValueError('EMA parameter shape mismatch: ' + key)
        if actual[key]['finite'] is not True:
            raise ValueError('EMA nonfinite parameter: ' + key)


def create_output(path, release_root, live_root):
    path, release_root, live_root = (Path(p).resolve() for p in (path, release_root, live_root))
    if not path.is_relative_to(release_root) or path == release_root:
        raise ValueError('output outside task-owned release directory')
    if path.is_relative_to(live_root):
        raise ValueError('live tree output forbidden')
    # mkdir is exclusive; no exist_ok and no recursive creation through unknown parents.
    path.mkdir()
    return path


def finish_cases(records, reason):
    rows = copy.deepcopy(records)
    for regime in protocol_config()['regimes']:
        if regime not in rows:
            rows[regime] = {'status': 'null', 'output': None, 'reason': str(reason)}
    return rows


def working_set_bytes(pid):
    """Query one explicit PID. Failure raises rather than disabling the watchdog."""
    if os.name != 'nt':
        fields = Path('/proc/' + str(int(pid)) + '/statm').read_text().split()
        return int(fields[1]) * os.sysconf('SC_PAGE_SIZE')
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                'PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage',
                'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
                'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    psapi = ctypes.WinDLL('psapi', use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    handle = kernel.OpenProcess(0x0400 | 0x0010, False, int(pid))
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(counters.WorkingSetSize)
    finally:
        kernel.CloseHandle(handle)


def run_owned(argv, *, timeout_s, memory_bytes, cwd=None, log_dir=None, on_start=None, output_bytes=10*1024**2):
    """One launch, file-backed stdio, sampled RSS watchdog, guaranteed owned-child cleanup.

    This controls exactly the Popen child. Its contract forbids child subprocesses;
    it is not a sandbox for arbitrary programs or an OS-level allocation reservation.
    """
    if timeout_s <= 0 or memory_bytes <= 0:
        raise ValueError('positive timeout and memory budget required')
    logs = []
    child = None
    start = time.monotonic()
    status, detail, peak = 'failed', None, 0
    try:
        if log_dir is not None:
            log_dir = Path(log_dir)
            for name in ('child.stdout.log', 'child.stderr.log'):
                logs.append((log_dir / name).open('xb'))
        child = subprocess.Popen(list(argv), cwd=cwd, env=cpu_environment(),
                                 stdin=subprocess.DEVNULL,
                                 stdout=logs[0] if logs else subprocess.DEVNULL,
                                 stderr=logs[1] if logs else subprocess.DEVNULL)
        if on_start:
            on_start(child.pid)
        while child.poll() is None:
            if time.monotonic() - start >= timeout_s:
                status = 'timeout'
                break
            try:
                rss = working_set_bytes(child.pid)
            except OSError as exc:
                if child.poll() is not None:
                    break
                status, detail = 'watchdog_error', str(exc)
                break
            peak = max(peak, rss)
            if log_dir is not None and sum(p.stat().st_size for p in log_dir.iterdir() if p.is_file()) > output_bytes:
                status = 'output_limit'
                break
            if rss > memory_bytes:
                status = 'memory_limit'
                break
            time.sleep(0.025)
        else:
            status = 'complete' if child.returncode == 0 else 'failed'
        if child.poll() is not None and status == 'failed' and detail is None:
            status = 'complete' if child.returncode == 0 else 'failed'
        if child.poll() is None:
            child.kill()
        child.wait(timeout=5)
        return {'pid': child.pid, 'status': status, 'returncode': child.returncode,
                'elapsed_s': time.monotonic() - start, 'peak_observed_rss': peak,
                'watchdog_interval_s': 0.025, 'detail': detail, 'launches': 1}
    finally:
        if child is not None and child.poll() is None:
            child.kill()
            child.wait(timeout=5)
        for stream in logs:
            stream.close()

```

## Attached file: research_programme\release_dec07\pilot_runner.py

```text
"""Fixed protocol-v2 CPU pilot. No Torch imports except inside the guarded child.

Run only via --run after tests/review and a fresh resource gate. There is no retry,
training, GPU, CFD or parameter-tuning interface. Outputs are exploratory only.
"""
from __future__ import annotations
import argparse
import ast
import ctypes
import importlib.util
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
import zipfile

import pilot_safety as safety

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / 'docs/aegis/work/2026-12-07-aircraft-paper'
FROZEN = WORK / 'evidence-v2/research_programme'
LIVE = Path('D:/CodeProjects/research-paper/research_programme')
OUT = HERE / 'pilot_epoch3000_v2'
SOURCES = {
    'prior': (LIVE/'runs_ldm/diff_s0.pt', '7c4ada716b43441299e0c77f944774e4d5147a23dc976f8c2cea324b7d18835b'),
    'vae': (LIVE/'runs_ldm/vae.pt', 'cd81db42ec3d2f6ca75c857fe0d180b670e686468fd0232cee3f6c79ff32c973'),
    'normalization': (LIVE/'runs_ldm/latents.npz', 'e056cfe3f447a3e6663aa4892e3d99fcddae227121db16d680828cc14abd666c'),
    'model': (FROZEN/'gd/ldm.py', '131c502d04232e40b9b2decb2d248c3b2f6781a16d8a856e3d9b2793a3dcb472'),
    'targets': (FROZEN/'data/regime_targets.json', '649b9d5a361fe87ac13fef1291b37c62f83299fd78e73a581338e6663e33a10c'),
    'protocol': (WORK/'pilot-protocol-v2.md', 'd60dc907c29ed68b6467689d186f6d912a330dd7e6ab301f32ba7c22c0b086a3'),
}


def write_json(path, data, *, exclusive=True):
    """Atomic task-owned receipt updates; new artifacts use exclusive mode."""
    path=Path(path)
    text=json.dumps(data, indent=2, allow_nan=False)
    if exclusive:
        with path.open('x', encoding='utf-8') as f: f.write(text)
    else:
        tmp=path.with_name(path.name+'.tmp')
        with tmp.open('x', encoding='utf-8') as f:
            f.write(text); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)


def read_whitening(path):
    arrays=[]
    with zipfile.ZipFile(path) as archive:
        for name in ('mu.npy','sd.npy'):
            matches=[e for e in archive.infolist() if e.filename==name]
            if len(matches)!=1 or matches[0].file_size>65536:
                raise ValueError('normalization ZIP entry missing/duplicate or exceeds cap')
            raw=archive.read(matches[0])
            if raw[:6]!=b'\x93NUMPY':raise ValueError('invalid NPY magic')
            version=raw[6:8]
            if version==b'\x01\x00': width,offset=2,10
            elif version==b'\x02\x00': width,offset=4,12
            else:raise ValueError('unsupported NPY version')
            size=int.from_bytes(raw[8:8+width],'little')
            if size>10000 or len(raw)<offset+size:raise ValueError('NPY header cap/truncation')
            header=ast.literal_eval(raw[offset:offset+size].decode('latin1'))
            if tuple(header['shape'])!=(1,96,1,1,1) or header['fortran_order'] is not False:
                raise ValueError('normalization shape/order mismatch')
            dtype=header['descr']
            if dtype not in ('<f4','<f8'):raise ValueError('normalization floating dtype mismatch')
            nbytes=4 if dtype=='<f4' else 8
            payload=raw[offset+size:]
            if len(payload)!=96*nbytes:raise ValueError('normalization payload size mismatch')
            arrays.append(list(struct.unpack('<96'+('f' if nbytes==4 else 'd'),payload)))
    safety.validate_whitening(*arrays,(1,96,1,1,1))
    return arrays


def validate_admission(gate, free_bytes):
    if gate.get('newHeavyJobs',0)<1 or free_bytes<4*1024**3:
        raise ValueError('resource admission denied; no model import or launch')


def free_memory():
    if os.name!='nt':raise ValueError('this fixed pilot requires Windows admission')
    class Status(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(k,ctypes.c_ulonglong) for k in ('total','available','total_page','available_page','total_virtual','available_virtual','extended')]
    x=Status();x.length=ctypes.sizeof(x)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(x)):raise OSError('memory query failed')
    return x.available


def admission():
    r=subprocess.run(['pwsh','-NoProfile','-File','D:/CodeProjects/dsh-resource-guard/gate.ps1'],capture_output=True,text=True,timeout=10,check=True)
    gate=json.loads(r.stdout.strip()); free=free_memory()
    validate_admission(gate,free)
    return {'gate':gate,'free_bytes':free}


def pin_sources():
    if sum(p.stat().st_size for p,h in SOURCES.values())>1024**3:raise ValueError('total source I/O cap')
    return {k:safety.pin_file(p,h,512*1024**2) for k,(p,h) in SOURCES.items()}


def require_stable_sources(pins):
    for item in pins.values():
        st=Path(item['path']).stat()
        if (st.st_size,st.st_mtime_ns)!=(item['bytes'],item['mtime_ns']):
            raise ValueError('source changed after preflight hash')


def write_projection_sheet(out, projections, records):
    from html import escape
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="640" height="610" viewBox="0 0 640 610">',
         '<rect width="640" height="610" fill="white"/>',
         '<text x="10" y="20" font-size="13">All pilot cases; orthographic occupancy, voxel axes only</text>']
    for row,regime in enumerate(safety.protocol_config()['regimes']):
        y=45+row*185
        svg.append(f'<text x="10" y="{y}" font-size="13">{escape(regime)}</text>')
        if regime not in projections:
            svg.append(f'<text x="10" y="{y+25}" font-size="12">no completed output: {escape(records.get(regime,{}).get("status","null"))}</text>')
            continue
        for axis,grid in enumerate(projections[regime]):
            svg.append(f'<text x="{10+axis*205}" y="{y+17}" font-size="11">projection along voxel axis {axis}</text>')
            for i,values in enumerate(grid):
                for j,occupied in enumerate(values):
                    if occupied:svg.append(f'<rect x="{10+axis*205+j*3}" y="{y+23+i*3}" width="3" height="3" fill="#222"/>')
    svg.append('</svg>')
    text='\n'.join(svg)
    if len(text.encode())>2*1024**2:raise ValueError('projection sheet output cap')
    with (Path(out)/'projections.svg').open('x',encoding='utf-8') as f:f.write(text)


def require_preflight(out):
    p=Path(out)/'preflight.json'
    if not p.is_file():raise ValueError('preflight receipt missing')
    d=json.loads(p.read_text())
    if d.get('config')!=safety.protocol_config():raise ValueError('preflight config mismatch')
    if set(d.get('sources',{}))!=set(SOURCES):raise ValueError('preflight source keys mismatch')
    for k,(path,h) in SOURCES.items():
        if d['sources'][k]['sha256']!=h:raise ValueError('preflight hash mismatch')
    return d


def execute_cases(out, sample):
    """Injected callback allows safety tests without model imports. Stop after first failure."""
    rows={};failed=False
    for regime in safety.protocol_config()['regimes']:
        if failed:
            rows[regime]={'status':'null','output':None,'reason':'not attempted after prior case failure'}
        else:
            try:
                row=sample(regime)
                if row.get('status')!='complete':raise ValueError('callback did not produce complete case')
                rows[regime]=row
            except Exception as exc:
                rows[regime]={'status':'null','output':None,'reason':type(exc).__name__+': '+str(exc)}
                failed=True
        write_json(Path(out)/'cases.json',rows,exclusive=False)
    return 1 if failed else 0


def combine_result(child, cases):
    result=dict(child)
    result['cases']=safety.finish_cases(cases, child['status'])
    if child['status']=='complete' and (len(cases)!=3 or any(r.get('status')!='complete' for r in cases.values())):
        result['status']='failed';result['returncode']=1
    return result


def merge_ema(state, ema, describe, is_floating):
    expected={k:v for k,v in state.items() if is_floating(v)}
    safety.validate_ema(describe(expected.items()),describe(ema.items()))
    merged=dict(state);merged.update(ema)
    return merged


def child_main():
    pre=require_preflight(OUT)
    launch=OUT/'launch.json'
    deadline=time.monotonic()+2
    while not launch.exists() and time.monotonic()<deadline:time.sleep(0.01)
    launched=json.loads(launch.read_text())
    if launched['pid']!=os.getpid() or launched['parent_pid']!=os.getppid():raise ValueError('owned-child identity mismatch')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU environment not isolated')
    # Recheck immediately before Torch import. The external gate ran in the parent.
    if free_memory()<4*1024**3:raise ValueError('free memory fell below pilot admission')
    # Parent hashes before and after the child; a third full read would exceed the I/O envelope.
    require_stable_sources(pre['sources'])
    mu,sd=read_whitening(SOURCES['normalization'][0])
    import numpy as np
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False)
    spec=importlib.util.spec_from_file_location('_frozen_aircraft_ldm',SOURCES['model'][0])
    model=importlib.util.module_from_spec(spec);spec.loader.exec_module(model)
    ck=torch.load(SOURCES['prior'][0],map_location='cpu',weights_only=True)
    expected={'ch':96,'lat':6,'steps':500,'emb':192,'cond_dim':5,'epochs':3000,'pred':'v'}
    if any(ck.get(k)!=v for k,v in expected.items()):raise ValueError('prior metadata mismatch')
    net=model.SpatialDiffusion(ch=96,cond_dim=5,steps=500,emb=192,lat=6,pred='v')
    net.load_state_dict(ck['sd'],strict=True)
    def descriptor(items):
        return {k:{'shape':list(v.shape),'finite':bool(torch.isfinite(v).all().item())} for k,v in items}
    weights=merge_ema(net.state_dict(),ck.get('ema',{}),descriptor,lambda v:v.dtype.is_floating_point)
    net.load_state_dict(weights,strict=True)
    for value in net.state_dict().values():
        if not bool(torch.isfinite(value).all()):raise ValueError('nonfinite prior tensor')
    net.eval();del weights,ck
    vck=torch.load(SOURCES['vae'][0],map_location='cpu',weights_only=True)
    if any(vck.get(k)!=v for k,v in {'ch':96,'base':160,'hi':16,'lat':6,'res':48}.items()):raise ValueError('decoder metadata mismatch')
    vae=model.SpatialVAE(ch=96,base=160,down=8,hi=16)
    vae.load_state_dict(vck['sd'],strict=True);vae.eval();del vck
    for value in vae.state_dict().values():
        if not bool(torch.isfinite(value).all()):raise ValueError('nonfinite decoder tensor')
    targets=json.loads(SOURCES['targets'][0].read_text())
    conditions={r:targets['regimes'][r]['target_normalised'] for r in safety.protocol_config()['regimes']}
    if any(len(c)!=5 or not all(math.isfinite(float(x)) for x in c) for c in conditions.values()):raise ValueError('condition shape/finiteness mismatch')
    # Reproduce the exact selected timestep construction in the frozen sampler for the receipt.
    ok=(net.ab>=0.01).nonzero();hi=int(ok[-1].item()) if len(ok) else 499
    steps=list(dict.fromkeys(int(round((19-k)*hi/19)) for k in range(20)))
    if steps[-1]!=0:steps.append(0)
    write_json(OUT/'inference-inputs.json',{'conditions':conditions,'timesteps':steps,'torch':torch.__version__,'numpy':np.__version__,'python':sys.version,'imported_modules':sorted(sys.modules),'sources':pre['sources']})
    mu=np.asarray(mu,dtype=np.float32).reshape(1,96,1,1,1);sd=np.asarray(sd,dtype=np.float32).reshape(1,96,1,1,1)
    projections={}
    def sample(regime):
        start=time.monotonic();generator=torch.Generator(device='cpu').manual_seed(17)
        c=torch.tensor(conditions[regime],dtype=torch.float32)[None,:]
        z=net.sample(1,c,device='cpu',w=1.0,generator=generator,sampler='ddim',s_max=6.0,n_steps=20,t_start=None,a_floor=0.01)
        if tuple(z.shape)!=(1,96,6,6,6) or not bool(torch.isfinite(z).all()):raise ValueError('invalid sampled latent')
        z=z*torch.from_numpy(sd)+torch.from_numpy(mu)
        logits=vae.dec(z)
        if tuple(logits.shape)!=(1,1,48,48,48) or not bool(torch.isfinite(logits).all()):raise ValueError('invalid decoder logits')
        vox=(logits[0,0]>0).to(torch.uint8).numpy()
        projections[regime]=[vox.any(axis=i).tolist() for i in range(3)]
        require_stable_sources(pre['sources'])
        p=OUT/(regime+'.npy')
        with p.open('xb') as f:np.save(f,vox,allow_pickle=False)
        import hashlib
        return {'status':'complete','output':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'shape':list(vox.shape),'dtype':str(vox.dtype),'occupied_count':int(vox.sum()),'occupancy':float(vox.mean()),'elapsed_s':time.monotonic()-start}
    code=execute_cases(OUT,sample)
    write_projection_sheet(OUT,projections,json.loads((OUT/'cases.json').read_text()))
    return code


def parent_main():
    admitted=admission()
    sources=pin_sources();mu,sd=read_whitening(SOURCES['normalization'][0])
    # A second admission follows source acquisition; no output is reserved on denial.
    admitted=admission()
    safety.create_output(OUT,HERE,LIVE)
    write_json(OUT/'preflight.json',{'config':safety.protocol_config(),'sources':sources,'admission':admitted,'parent_pid':os.getpid()})
    def started(pid):
        write_json(OUT/'launch.json',{'pid':pid,'parent_pid':os.getpid()})
    child=safety.run_owned([sys.executable,'-B',str(Path(__file__).resolve()),'--child'],timeout_s=120,memory_bytes=1536*1024**2,cwd=ROOT,log_dir=OUT,on_start=started)
    cases=json.loads((OUT/'cases.json').read_text()) if (OUT/'cases.json').exists() else {}
    result=combine_result(child,cases)
    try:pin_sources()
    except Exception as exc:result['status']='source_changed';result['returncode']=1;result['source_error']=str(exc)
    result['free_memory_after']=free_memory()
    if not (OUT/'projections.svg').exists():
        write_projection_sheet(OUT,{},result['cases'])
    files=[p for p in OUT.iterdir() if p.is_file()]
    if len(files)>32 or sum(p.stat().st_size for p in files)>10*1024**2:
        result['status']='output_limit';result['returncode']=1
    else:
        import hashlib
        manifest=[]
        for p in sorted(files):
            h=hashlib.sha256()
            with p.open('rb') as f:
                for block in iter(lambda:f.read(65536),b''):h.update(block)
            manifest.append({'path':p.name,'bytes':p.stat().st_size,'sha256':h.hexdigest()})
        write_json(OUT/'outputs.json',manifest)
    write_json(OUT/'terminal.json',result)
    print(json.dumps(result))
    return 0 if result['status']=='complete' else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser();m=parser.add_mutually_exclusive_group(required=True);m.add_argument('--run',action='store_true');m.add_argument('--child',action='store_true');args=parser.parse_args()
    try:raise SystemExit(child_main() if args.child else parent_main())
    except Exception as exc:
        if args.child and OUT.is_dir():
            write_json(OUT/'child-error.json',{'error':type(exc).__name__+': '+str(exc)})
        print(type(exc).__name__+': '+str(exc),file=sys.stderr)
        raise SystemExit(1)

```

## Attached file: research_programme\release_dec07\tests\test_pilot_safety.py

```text
"""Pure-stdlib safety tests. These never import Torch or run scientific models."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

MODULE = Path(__file__).resolve().parents[1] / 'pilot_safety.py'


class PilotSafetyTests(unittest.TestCase):
    def setUp(self):
        if not MODULE.exists():
            raise AssertionError('missing pilot_safety implementation')
        spec = importlib.util.spec_from_file_location('pilot_safety', MODULE)
        self.m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.m)

    def test_frozen_config_and_cpu_environment(self):
        c = self.m.protocol_config()
        self.assertEqual((c['seed'], c['n_steps'], c['w'], c['s_max'], c['a_floor']), (17, 20, 1.0, 6.0, 0.01))
        self.assertEqual(c['regimes'], ['endurance_hover', 'dash', 'long_range_cruise'])
        c['seed'] = 18
        self.assertEqual(self.m.protocol_config()['seed'], 17)
        env = self.m.cpu_environment({'CUDA_VISIBLE_DEVICES': '0', 'OMP_NUM_THREADS': '8'})
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '')
        for k in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
            self.assertEqual(env[k], '1')

    def test_hash_match_mismatch_and_size_refusal(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'weights'
            p.write_bytes(b'abc')
            sha = hashlib.sha256(b'abc').hexdigest()
            self.assertEqual(self.m.pin_file(p, sha, 3)['sha256'], sha)
            with self.assertRaisesRegex(ValueError, 'hash'):
                self.m.pin_file(p, '0' * 64, 3)
            with self.assertRaisesRegex(ValueError, 'size'):
                self.m.pin_file(p, sha, 2)

    def test_whitening_rejects_invalid_values_and_shapes(self):
        self.m.validate_whitening([0.0]*96, [1.0]*96, (1,96,1,1,1))
        for mu, sd, shape in [([float('nan')]*96,[1.0]*96,(1,96,1,1,1)),
                              ([0.0]*96,[0.0]*96,(1,96,1,1,1)),
                              ([0.0]*96,[-1.0]*96,(1,96,1,1,1)),
                              ([0.0]*95,[1.0]*96,(1,96,1,1,1)),
                              ([0.0]*96,[1.0]*96,(1,32,1,1,1))]:
            with self.assertRaises(ValueError):
                self.m.validate_whitening(mu, sd, shape)

    def test_ema_keys_shapes_and_finiteness_have_no_fallback(self):
        good = {'a': {'shape': [2], 'finite': True}}
        self.m.validate_ema(good, good)
        for bad in [{}, {'b': {'shape': [2], 'finite': True}},
                    {'a': {'shape': [3], 'finite': True}},
                    {'a': {'shape': [2], 'finite': False}}]:
            with self.assertRaisesRegex(ValueError, 'EMA'):
                self.m.validate_ema(good, bad)

    def test_exclusive_output_and_live_path_refusal(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / 'release'
            root.mkdir()
            live = Path(td) / 'live'
            live.mkdir()
            out = root / 'pilot_epoch3000_v2'
            self.m.create_output(out, root, live)
            self.assertTrue(out.is_dir())
            with self.assertRaises(FileExistsError):
                self.m.create_output(out, root, live)
            with self.assertRaises(ValueError):
                self.m.create_output(live / 'bad', root, live)
            with self.assertRaises(ValueError):
                self.m.create_output(root.parent / 'bad', root, live)

    def test_receipts_preserve_completed_and_label_unfinished(self):
        records = {'dash': {'status': 'complete', 'output': 'dash.npy'}}
        rows = self.m.finish_cases(records, 'timeout')
        self.assertEqual(rows['dash'], records['dash'])
        self.assertEqual(rows['endurance_hover']['status'], 'null')
        self.assertEqual(rows['endurance_hover']['reason'], 'timeout')
        self.assertNotIn('endurance_hover', records)

    def test_memory_probe_reads_owned_process(self):
        self.assertGreater(self.m.working_set_bytes(__import__('os').getpid()), 0)

    def test_watchdog_timeout_kills_only_owned_child(self):
        other = subprocess.Popen([sys.executable, '-c', 'import time;time.sleep(20)'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            result = self.m.run_owned([sys.executable, '-c', 'import time;time.sleep(20)'], timeout_s=0.25, memory_bytes=128*1024**2)
            self.assertEqual(result['status'], 'timeout')
            self.assertIsNotNone(result['returncode'])
            self.assertIsNone(other.poll(), 'watchdog disturbed an unrelated process')
        finally:
            other.kill()
            other.wait(timeout=3)

    def test_watchdog_memory_limit_and_nonzero_exit(self):
        result = self.m.run_owned([sys.executable, '-c', 'import time;time.sleep(2)'], timeout_s=3, memory_bytes=1)
        self.assertEqual(result['status'], 'memory_limit')
        result = self.m.run_owned([sys.executable, '-c', 'raise SystemExit(7)'], timeout_s=3, memory_bytes=128*1024**2)
        self.assertEqual((result['status'], result['returncode']), ('failed', 7))

    def test_watchdog_output_budget_stops_owned_writer(self):
        with tempfile.TemporaryDirectory() as td:
            result=self.m.run_owned([sys.executable,'-c','import sys,time;sys.stdout.write("x"*16384);sys.stdout.flush();time.sleep(2)'],timeout_s=3,memory_bytes=128*1024**2,log_dir=Path(td),output_bytes=1024)
            self.assertEqual(result['status'],'output_limit')

    def test_watchdog_success_and_no_retry(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'once'
            code = 'from pathlib import Path; p=Path(' + repr(str(p)) + '); p.open("x").write("once")'
            result = self.m.run_owned([sys.executable, '-c', code], timeout_s=3, memory_bytes=128*1024**2)
            self.assertEqual(result['status'], 'complete')
            self.assertEqual(p.read_text(), 'once')
            self.assertEqual(result['launches'], 1)


if __name__ == '__main__':
    unittest.main()

```

## Attached file: research_programme\release_dec07\tests\test_pilot_runner.py

```text
"""Runner orchestration tests with tiny ZIPs and injected sampling; no Torch."""
import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class RunnerTests(unittest.TestCase):
    def setUp(self):
        p = ROOT / 'pilot_runner.py'
        if not p.exists():
            raise AssertionError('missing pilot_runner implementation')
        spec = importlib.util.spec_from_file_location('pilot_runner', p)
        self.m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.m)

    def archive(self, path, sd=1.0, shape=(1,96,1,1,1), bad_dtype=False):
        def npy(value):
            h = repr({'descr': '<i4' if bad_dtype else '<f4', 'fortran_order': False, 'shape': shape}).encode() + b'\n'
            return b'\x93NUMPY\x01\x00' + struct.pack('<H',len(h)) + h + struct.pack('<96f',*([value]*96))
        with zipfile.ZipFile(path,'w') as z:
            z.writestr('mu.npy',npy(0.0)); z.writestr('sd.npy',npy(sd))

    def test_small_whitening_reads_only_expected_entries(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'x.npz'; self.archive(p)
            mu,sd=self.m.read_whitening(p)
            self.assertEqual((len(mu),len(sd)),(96,96))
            self.assertEqual(sd,[1.0]*96)
            for kwargs in [{'sd':0.0},{'sd':float('inf')},{'shape':(1,32,1,1,1)},{'bad_dtype':True}]:
                self.archive(p,**kwargs)
                with self.assertRaises(ValueError): self.m.read_whitening(p)

    def test_whitening_refuses_zip_bomb_header(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'x.npz'
            with zipfile.ZipFile(p,'w',compression=zipfile.ZIP_DEFLATED) as z:
                z.writestr('mu.npy',b'x'*70000);z.writestr('sd.npy',b'x')
            with self.assertRaisesRegex(ValueError,'cap'): self.m.read_whitening(p)

    def test_cases_fixed_order_and_nulls_without_retry(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td); calls=[]
            def sample(regime):
                calls.append(regime)
                if regime=='dash':raise RuntimeError('injected failure')
                return {'status':'complete','output':'example.npy','occupancy':0.0}
            code=self.m.execute_cases(out,sample)
            self.assertNotEqual(code,0)
            self.assertEqual(calls,['endurance_hover','dash'])
            r=json.loads((out/'cases.json').read_text())
            self.assertEqual(r['endurance_hover']['status'],'complete')
            self.assertEqual(r['dash']['status'],'null')
            self.assertEqual(r['long_range_cruise']['status'],'null')
            self.assertIn('injected failure',r['dash']['reason'])

    def test_preflight_is_required_before_case_execution(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td); called=[]
            self.assertRaises(ValueError,self.m.require_preflight,out)
            self.assertEqual(called,[])

    def test_admission_rejects_pressure_and_insufficient_memory(self):
        for gate,free in [({'newHeavyJobs':0},5*1024**3),({'newHeavyJobs':1},3*1024**3)]:
            with self.assertRaises(ValueError):self.m.validate_admission(gate,free)
        self.m.validate_admission({'newHeavyJobs':1},5*1024**3)

    def test_child_source_check_uses_stat_without_third_payload_hash(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'x';p.write_bytes(b'abc');st=p.stat()
            pins={'x':{'path':str(p),'bytes':st.st_size,'mtime_ns':st.st_mtime_ns}}
            self.m.require_stable_sources(pins)
            p.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'changed'):self.m.require_stable_sources(pins)

    def test_projection_sheet_includes_failures_and_fixed_order(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)
            projections={'endurance_hover': [[[True,False],[False,False]]]*3}
            rows={'endurance_hover':{'status':'complete'},'dash':{'status':'null'},'long_range_cruise':{'status':'null'}}
            self.m.write_projection_sheet(out,projections,rows)
            svg=(out/'projections.svg').read_text()
            self.assertLess(svg.index('endurance_hover'),svg.index('dash'))
            self.assertLess(svg.index('dash'),svg.index('long_range_cruise'))
            self.assertIn('no completed output',svg)
            self.assertIn('voxel axes',svg)

    def test_ema_merge_requires_floating_buffers_not_only_parameters(self):
        state={'weight':{'shape':[2],'finite':True,'floating':True},'ab':{'shape':[500],'finite':True,'floating':True},'counter':{'shape':[],'finite':True,'floating':False}}
        ema={k:v for k,v in state.items() if v['floating']}
        merged=self.m.merge_ema(state,ema,lambda items:{k:v for k,v in items},lambda v:v['floating'])
        self.assertEqual(set(merged),set(state))
        with self.assertRaisesRegex(ValueError,'EMA'):
            self.m.merge_ema(state,{'weight':ema['weight']},lambda items:{k:v for k,v in items},lambda v:v['floating'])

    def test_parent_result_never_upgrades_failed_child(self):
        result=self.m.combine_result({'status':'timeout','returncode':1},{'dash':{'status':'complete'}})
        self.assertEqual(result['status'],'timeout')
        self.assertEqual(result['cases']['long_range_cruise']['status'],'null')
        self.assertNotEqual(result['returncode'],0)


if __name__=='__main__': unittest.main()

```