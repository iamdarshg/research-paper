"""Convert pinned HiLift STLs once, then train from compact XYZ records."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from geometry_stl import SHAPE, STL_RECIPE, raster_surface
from packed_geometry_cache import get_or_build, record_path
from stream_hilift_stls import fetch, load_index

def cache_case(mesh, cache_dir, staging):
    def build():
        staging.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="hilift-window-", dir=staging) as work:
            raw = fetch(mesh, work)
            return raster_surface(raw, kind="stl")[0]
    get_or_build(cache_dir, mesh.sha256, STL_RECIPE, SHAPE, build)
    return record_path(cache_dir, mesh.sha256, STL_RECIPE, SHAPE)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("hilift-xyz-cache"))
    p.add_argument("--scratch", type=Path, default=Path("hilift-stls"))
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--case", action="append")
    group.add_argument("--all-unique", action="store_true")
    p.add_argument("--plan", action="store_true", help="List unique records needed without fetching")
    a = p.parse_args()
    data = load_index()
    if a.case:
        wanted = set(a.case)
        data = [m for m in data if m.case in wanted]
        if len(wanted) != len(data):
            p.error("Unknown --case")
    selected = {}
    for mesh in data:
        selected.setdefault(mesh.sha256, mesh)
    hits = sum(record_path(a.cache, m.sha256, STL_RECIPE, SHAPE).is_file() for m in selected.values())
    print(f"{len(selected)} distinct XYZ records, {hits} already present by filename", flush=True)
    if not a.plan:
        for mesh in selected.values():
            print(mesh.case, cache_case(mesh, a.cache, a.scratch), flush=True)

if __name__ == "__main__":
    main()
