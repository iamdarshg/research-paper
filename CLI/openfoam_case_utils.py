"""Utilities for local OpenFOAM diagnostic cases.

These helpers are intentionally small and script-friendly. They keep WSL
staging and latest-time pressure-force extraction out of one-off notebooks and
chat snippets.
"""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import tarfile
from pathlib import Path
from typing import Iterable, Optional


def wsl_quote(value: str) -> str:
    return "'" + value.replace("'", "'\"'\"'") + "'"


def windows_path_to_wsl(path: Path) -> str:
    resolved = Path(path).resolve()
    drive = resolved.drive.rstrip(":").lower()
    if not drive:
        raise ValueError(f"Cannot convert path without drive to WSL path: {resolved}")
    parts = [part for part in resolved.parts[1:]]
    return "/mnt/" + drive + "/" + "/".join(part.replace("\\", "/") for part in parts)


def tar_directory_bytes(root: Path) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for path in sorted(root.rglob("*")):
            tar.add(path, arcname=str(path.relative_to(root)))
    return buffer.getvalue()


def extract_tar_bytes(data: bytes, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as tar:
        tar.extractall(target)


def copy_windows_dir_to_wsl(src: Path, wsl_dst: str, *, distro: str | None = None) -> None:
    """Copy a Windows directory into a WSL path via tar over stdin.

    This avoids path-space issues like ``/mnt/c/Users/Darsh Gupta`` being
    accidentally collapsed by shell quoting.
    """
    src = Path(src).resolve()
    distro, _ = wsl_env(distro)
    subprocess.run(
        ["wsl.exe", "-d", distro, "--", "bash", "-lc", f"rm -rf {wsl_quote(wsl_dst)} && mkdir -p {wsl_quote(wsl_dst)}"],
        check=True,
        text=True,
        capture_output=True,
    )
    proc = subprocess.run(
        ["wsl.exe", "-d", distro, "--", "bash", "-lc", f"tar -C {wsl_quote(wsl_dst)} -xf -"],
        input=tar_directory_bytes(src),
        capture_output=True,
    )
    if proc.returncode != 0:
        fallback_src = windows_path_to_wsl(src)
        fallback = subprocess.run(
            [
                "wsl.exe",
                "-d",
                distro,
                "--",
                "bash",
                "-lc",
                f"rm -rf {wsl_quote(wsl_dst)} && mkdir -p {wsl_quote(wsl_dst)} && cp -a {wsl_quote(fallback_src)}/. {wsl_quote(wsl_dst)}/",
            ],
            text=True,
            capture_output=True,
        )
        if fallback.returncode != 0:
            stderr = proc.stderr.decode(errors="ignore")
            stdout = proc.stdout.decode(errors="ignore")
            raise RuntimeError(
                "WSL tar staging failed and path-copy fallback failed. "
                f"tar rc={proc.returncode}, tar stdout={stdout!r}, tar stderr={stderr!r}, "
                f"fallback rc={fallback.returncode}, fallback stdout={fallback.stdout!r}, fallback stderr={fallback.stderr!r}"
            )


def copy_wsl_dir_to_windows(wsl_src: str, dst: Path, *, distro: str | None = None) -> None:
    distro, _ = wsl_env(distro)
    proc = subprocess.run(
        ["wsl.exe", "-d", distro, "--", "bash", "-lc", f"tar -C {wsl_quote(wsl_src)} -cf - ."],
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode(errors="ignore"))
    dst = Path(dst)
    if dst.exists():
        shutil.rmtree(dst)
    extract_tar_bytes(proc.stdout, dst)


_ENV_CACHE: dict[str, tuple[str, str]] = {}


def wsl_env(distro: str | None = None) -> tuple[str, str]:
    """Return ``(distro, bashrc)`` for an OpenFOAM installation that actually runs.

    Detected rather than assumed. Two hard-coded defaults were wrong on this host:
    the registered distribution is ``Ubuntu2404`` (not ``Ubuntu-24.04``), and this
    build installs to ``/usr/lib/openfoam/openfoam2406`` (not ``/usr/share/openfoam``).
    Both are discovered by asking WSL, so a machine with the packaged layout keeps
    working unchanged.

    Raises RuntimeError with the probed evidence if no runnable environment is
    found, because a silent fallback here turns "OpenFOAM is unavailable" into
    "OpenFOAM ran and produced nothing", which is the failure mode this helper
    exists to prevent.
    """
    key = distro or ""
    if key in _ENV_CACHE:
        return _ENV_CACHE[key]

    listing = subprocess.run(
        ["wsl.exe", "-l", "-q"], text=True, capture_output=True, timeout=120
    )
    names = [n.strip().replace("\x00", "") for n in listing.stdout.splitlines()]
    names = [n for n in names if n and "docker-desktop" not in n.lower()]
    probes = [distro] if distro else names
    errors: list[str] = []
    # NOTE: a `for c in /usr/lib/openfoam/*/etc/bashrc` loop returns an empty match
    # under this WSL invocation (the glob is not expanded on the way in), which made
    # the first version of this probe report "no bashrc" on a machine that has one.
    # `find` is used instead because it expands on the Linux side, not the caller's.
    find_cmd = (
        "find /usr/lib/openfoam /usr/share/openfoam -maxdepth 3 -path '*/etc/bashrc' "
        "-type f 2>/dev/null | head -1"
    )
    for name in probes:
        try:
            found = subprocess.run(
                ["wsl.exe", "-d", name, "--", "bash", "-lc", find_cmd],
                text=True, capture_output=True, timeout=180,
            )
        except subprocess.TimeoutExpired:
            errors.append(f"{name}: probe timed out")
            continue
        hits = [
            line.strip().replace("\x00", "")
            for line in (found.stdout or "").splitlines()
            if line.strip().replace("\x00", "")
        ]
        if hits:
            result = (name, hits[0])
            _ENV_CACHE[key] = result
            return result
        errors.append(
            f"{name}: no bashrc under /usr/lib/openfoam or /usr/share/openfoam "
            f"(rc={found.returncode}, err={(found.stderr or '').strip()[:200]})"
        )

    raise RuntimeError(
        "No runnable OpenFOAM environment found. Probed: " + "; ".join(errors)
    )


def run_openfoam_wsl(
    wsl_case: str,
    command: str,
    *,
    distro: str | None = None,
    bashrc: str | None = None,
    timeout: int = 1200,
) -> subprocess.CompletedProcess[str]:
    """Run ``command`` inside ``wsl_case`` with the OpenFOAM environment sourced.

    The command is written to a script file inside WSL and executed, rather than
    passed as ``bash -lc "... source ... && ..."``. Two reasons, both measured:

    1. Inline ``source`` under a ``bash -c`` invocation from Windows did not leave
       the environment in scope for the command that followed it, even though the
       install's own script sources cleanly when run as a file. Passing a file
       removes the difference.
    2. A long command containing quotes, brackets and ``$`` signs is repeatedly
       mangled on the way from Windows through ``wsl.exe``. A file has no quoting
       to get wrong.

    This is the same lesson as everywhere else in this repository: write the
    script to a file instead of trying to quote it on a command line.
    """
    env_distro, env_bashrc = wsl_env(distro)
    env_bashrc = bashrc or env_bashrc

    runner = (
        "set -e\n"
        f'cd {wsl_quote(wsl_case)}\n'
        f'. {wsl_quote(env_bashrc)} >/dev/null 2>&1 || {{ echo "ENV SOURCE FAILED" >&2; exit 97; }}\n'
        f"{command}\n"
    )

    # Stage the runner script through a Windows temp file, which WSL can read at
    # /mnt/<drive>/..., rather than heredoc'ing it in (no heredocs on this host).
    import tempfile

    fd, local = tempfile.mkstemp(suffix=".sh", prefix="foamrun_")
    try:
        with os.fdopen(fd, "w", newline="\n") as fh:
            fh.write(runner)
        wsl_script = windows_path_to_wsl(Path(local))
        shell = f"bash {wsl_quote(wsl_script)}; rc=$?; rm -f {wsl_quote(wsl_script)}; exit $rc"
        return subprocess.run(
            ["wsl.exe", "-d", env_distro, "--", "bash", "-c", shell],
            text=True,
            capture_output=True,
            timeout=timeout,
        )
    finally:
        try:
            os.unlink(local)
        except OSError:
            pass


def numeric_time_dirs(case: Path) -> list[Path]:
    times: list[tuple[float, Path]] = []
    for path in Path(case).iterdir():
        if not path.is_dir():
            continue
        try:
            times.append((float(path.name), path))
        except ValueError:
            continue
    return [path for _, path in sorted(times, key=lambda item: item[0])]


def latest_numeric_time_dir(case: Path) -> Path:
    dirs = numeric_time_dirs(case)
    if not dirs:
        raise RuntimeError(f"No numeric OpenFOAM time directories found in {case}")
    return dirs[-1]


def temporarily_hide_force_files(case: Path) -> list[tuple[Path, Path]]:
    """Hide existing force files so manual pressure integration uses fields.

    ``run_internal_benchmark.pressure_force_from_case`` prefers existing
    ``postProcessing/**/force*.dat`` files. For long continuation runs, those
    files can be stale. This helper temporarily moves them aside.
    """
    moved: list[tuple[Path, Path]] = []
    for path in Path(case).glob("postProcessing/**/force*.dat"):
        hidden = path.with_suffix(path.suffix + ".stale")
        path.rename(hidden)
        moved.append((hidden, path))
    return moved


def restore_hidden_force_files(moved: Iterable[tuple[Path, Path]]) -> None:
    for hidden, original in moved:
        if hidden.exists() and not original.exists():
            hidden.rename(original)


def path_from_env_temp(name: str) -> Path:
    return Path(os.environ["TEMP"]) / name
