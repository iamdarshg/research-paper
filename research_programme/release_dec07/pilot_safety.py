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
            'w': 4.0, 's_max': 6.0, 't_start': None, 'a_floor': 0.01,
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
        fields = Path('/proc/' + str(int(pid)) + '/statm').read_text(encoding='utf-8').split()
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


def directory_size(folder):
    """Atomic receipt renames may remove a listed tempfile before its stat."""
    import stat
    total=0
    for path in folder.iterdir():
        try:
            info=path.stat()
        except FileNotFoundError:
            continue
        if stat.S_ISREG(info.st_mode):
            total+=info.st_size
    return total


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
                logs.append((log_dir / name).open('xb', encoding='utf-8'))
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
            if log_dir is not None and directory_size(log_dir) > output_bytes:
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
