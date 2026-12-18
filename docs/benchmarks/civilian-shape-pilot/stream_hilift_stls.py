"""Read only the pinned, native 3D HiLiftAeroML meshes, in bounded windows."""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

REPO = "nvidia/HiLiftAeroML"
REV = "bbec30bcfc6103309c1375c5228b3ad0a586bfaf"
INDEX = Path(__file__).with_name("hilift_stl_index.json")
BLOCK = 1024 * 1024

@dataclass(frozen=True)
class Mesh:
    geometry_id: int
    aoa: str
    size: int
    sha256: str

    @property
    def case(self):
        return f"geo_LHC{self.geometry_id:03d}_AoA_{self.aoa}"

    @property
    def url(self):
        return f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{self.case}/{self.case}.stl"

def load_index():
    data = json.loads(INDEX.read_text(encoding="utf-8"))
    if (data["repo"], data["revision"]) != (REPO, REV):
        raise ValueError("Index does not match the pinned source")
    meshes = [Mesh(*row) for row in data["stls"]]
    if len(meshes) != 1800 or len({m.case for m in meshes}) != 1800 or any(
        not 1 <= m.geometry_id <= 180 or not re.fullmatch(r"-?\d+(?:\.\d+)?", m.aoa)
        or m.size <= 0 or not re.fullmatch("[0-9a-f]{64}", m.sha256)
        for m in meshes
    ):
        raise ValueError("Invalid release index")
    return meshes

def fetch(mesh, destination):
    """Download one mesh atomically, with a byte cap and SHA-256 verification."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / (mesh.case + ".stl")
    if target.exists():
        with target.open("rb") as f:
            if target.stat().st_size == mesh.size and hashlib.file_digest(f, "sha256").hexdigest() == mesh.sha256:
                return target
        raise ValueError(f"Existing file does not match the published mesh: {target}")
    if shutil.disk_usage(destination).free < mesh.size:
        raise OSError(f"Need at least {mesh.size} free bytes for {mesh.case}")
    tmp = None
    try:
        with urlopen(mesh.url, timeout=90) as response, tempfile.NamedTemporaryFile(
            mode="wb", dir=destination, prefix=".hilift-", delete=False
        ) as output:
            tmp = Path(output.name)
            digest = hashlib.sha256()
            left = mesh.size
            while left:
                block = response.read(min(left, BLOCK))
                if not block:
                    raise ValueError(f"Truncated STL: {mesh.case}")
                output.write(block)
                digest.update(block)
                left -= len(block)
            if response.read(1) or digest.hexdigest() != mesh.sha256:
                raise ValueError(f"STL failed published size/SHA-256: {mesh.case}")
        tmp.replace(target)
        return target
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)

@contextmanager
def open_windows(meshes, directory, window=5):
    """Iterate tuples of paths. Consume each tuple before advancing."""
    if not 1 <= window <= 5:
        raise ValueError("Window size must be 1–5")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    def iterate():
        for start in range(0, len(meshes), window):
            with tempfile.TemporaryDirectory(prefix="hilift-window-", dir=directory) as folder:
                yield tuple(fetch(m, folder) for m in meshes[start:start + window])

    steps = iterate()
    try:
        yield steps
    finally:
        steps.close()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", metavar="CASE", help="Repeat for a subset; defaults to all for plan/epoch")
    parser.add_argument("--output", type=Path, default=Path("./hilift-stls"))
    parser.add_argument("--window", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--unique", action="store_true", help="Use one case per byte-identical mesh")
    parser.add_argument("--get", action="store_true", help="Keep specific --case files (up to five)")
    parser.add_argument("--consume", nargs=argparse.REMAINDER, help="Run a command with each window's STL paths appended")
    args = parser.parse_args()
    available = load_index()
    wanted = set(args.case or [])
    if len(wanted) != len(args.case or []):
        parser.error("Repeated case")
    meshes = [m for m in available if not wanted or m.case in wanted]
    if wanted - {m.case for m in meshes}:
        parser.error("Unknown case: " + ", ".join(sorted(wanted - {m.case for m in meshes})))
    if args.get and (args.consume is not None or not 1 <= len(wanted) <= 5):
        parser.error("--get requires 1–5 explicit --case values and no --consume")
    if args.consume == []:
        parser.error("--consume needs a command")
    if args.unique:
        meshes = list({m.sha256: m for m in reversed(meshes)}.values())[::-1]
    totals = [sum(m.size for m in meshes[i:i+args.window]) for i in range(0, len(meshes), args.window)]
    print(f"{len(meshes)} STLs | {sum(totals):,} bytes | largest {args.window}-case window: {max(totals):,} bytes", flush=True)
    if args.get:
        for m in meshes:
            print(fetch(m, args.output))
    elif args.consume:
        with open_windows(meshes, args.output, args.window) as windows:
            for paths in windows:
                subprocess.run([*args.consume, *map(str, paths)], check=True)

if __name__ == "__main__":
    main()
