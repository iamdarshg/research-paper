"""Build two OpenFOAM cases at different Mach and diff them, to find the mechanism.

`gate_g7_simplefoam.py` measures that 11 of 14 simpleFoam rows share initial residuals with a
row at a different declared Mach, and that the sharing is exactly at power-of-two Mach ratios
(0.05/0.10/0.20/0.40, 0.15/0.30, 0.25/0.50). A numeric coincidence at those ratios suggests
the case files are identical, not that the solver is insensitive.

The committed case directories are gone (`build/solver_diagnostics/...` was never committed),
so the mechanism cannot be read off disk from the shipped run. It can be reproduced: `make_case`
is a pure file-writer, so two cases can be built here and compared byte for byte.

This does not re-run the suite. It answers one question: does the case file set depend on Mach?
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import sys
import tempfile

import trimesh

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(HERE)
for _p in (REPO, os.path.join(REPO, "CLI")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_internal_benchmark as rib  # noqa: E402
from CLI.openfoam_mach_sweep import SPEED_OF_SOUND  # noqa: E402

STL = os.path.join(REPO, "biplane.stl")
GRID = 16
REYNOLDS = 100000.0
DOMAIN_SCALE = 2.0
# The pairs the artefact shows as sharing residuals, plus one pair that does not.
PAIRS = [(0.05, 0.10), (0.05, 0.20), (0.15, 0.30), (0.10, 0.15)]


def build(mach: float, outdir: str, mesh, frame) -> str:
    domain_min, domain_max, domain_size, _ = frame
    speed = mach * SPEED_OF_SOUND
    case = rib.make_case(
        __import__("pathlib").Path(STL),
        patch_name="biplane_ma%s_simpleFoam" % ("%g" % mach),
        grid_resolution=GRID,
        domain_min=domain_min,
        domain_max=domain_max,
        freestream_speed=speed,
        reynolds_number=REYNOLDS,
    )
    # make_case writes into its own directory; record it, then copy the text files aside.
    dest = os.path.join(outdir, "mach_%g" % mach)
    os.makedirs(dest, exist_ok=True)
    files = {}
    for root, _dirs, names in os.walk(case):
        for n in names:
            p = os.path.join(root, n)
            rel = os.path.relpath(p, case)
            try:
                with open(p, "rb") as fh:
                    files[rel] = fh.read()
            except OSError:
                pass
    for rel, blob in files.items():
        target = os.path.join(dest, rel)
        os.makedirs(os.path.dirname(target) or dest, exist_ok=True)
        with open(target, "wb") as fh:
            fh.write(blob)
    return dest


def diff_dirs(a: str, b: str) -> dict:
    def snap(d):
        out = {}
        for root, _dirs, names in os.walk(d):
            for n in names:
                p = os.path.join(root, n)
                out[os.path.relpath(p, d)] = p
        return out

    fa, fb = snap(a), snap(b)
    only_a = sorted(set(fa) - set(fb))
    only_b = sorted(set(fb) - set(fa))
    differing, identical = [], []
    for rel in sorted(set(fa) & set(fb)):
        with open(fa[rel], "rb") as fh:
            x = fh.read()
        with open(fb[rel], "rb") as fh:
            y = fh.read()
        if x == y:
            identical.append(rel)
        else:
            differing.append(rel)
    return {
        "n_files_a": len(fa),
        "n_files_b": len(fb),
        "only_in_a": only_a,
        "only_in_b": only_b,
        "identical_files": identical,
        "differing_files": differing,
        "file_sets_identical": not only_a and not only_b,
    }


def first_difference(a: str, b: str, rel: str, n: int = 6) -> list[str]:
    pa, pb = os.path.join(a, rel), os.path.join(b, rel)
    if not (os.path.isfile(pa) and os.path.isfile(pb)):
        return []
    with open(pa, encoding="utf-8", errors="replace") as fh:
        la = fh.read().splitlines()
    with open(pb, encoding="utf-8", errors="replace") as fh:
        lb = fh.read().splitlines()
    out = []
    for line in difflib.unified_diff(la, lb, lineterm="", n=0):
        if line.startswith(("---", "+++", "@@")):
            continue
        out.append(line)
        if len(out) >= n:
            break
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "data", "gate_g7_case_diff.json"))
    args = ap.parse_args(argv)

    mesh = trimesh.load_mesh(STL)
    frame = rib.compute_geometry_frame(mesh, DOMAIN_SCALE)

    results = []
    with tempfile.TemporaryDirectory() as td:
        built = {}
        for pair in PAIRS:
            for m in pair:
                if m not in built:
                    built[m] = build(m, td, mesh, frame)
        for lo, hi in PAIRS:
            d = diff_dirs(built[lo], built[hi])
            entry = {
                "mach_a": lo,
                "mach_b": hi,
                "ratio": hi / lo,
                "speed_a": lo * SPEED_OF_SOUND,
                "speed_b": hi * SPEED_OF_SOUND,
                **d,
            }
            # Show what actually differs, so the mechanism is visible rather than inferred.
            entry["differences"] = {
                rel: first_difference(built[lo], built[hi], rel)
                for rel in d["differing_files"][:6]
            }
            results.append(entry)

    payload = {
        "purpose": (
            "Reproduce two cases at different Mach and diff their files, to determine why "
            "11 of 14 simpleFoam rows in the shipped suite share initial residuals with a "
            "row at a different declared Mach."
        ),
        "stl": os.path.relpath(STL, REPO).replace(os.sep, "/"),
        "grid": GRID,
        "reynolds": REYNOLDS,
        "domain_scale": DOMAIN_SCALE,
        "speed_of_sound": SPEED_OF_SOUND,
        "note": (
            "The shipped case directories were never committed, so this rebuilds the case "
            "files from the same constructor the suite used. It tests the constructor, not "
            "the shipped solve."
        ),
        "pairs": results,
        "summary": {
            "n_pairs": len(results),
            "n_pairs_with_identical_file_sets": sum(
                1 for r in results if r["file_sets_identical"] and not r["differing_files"]
            ),
            "n_pairs_with_byte_identical_cases": sum(
                1 for r in results if r["file_sets_identical"] and not r["differing_files"]
            ),
        },
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1)
        fh.write("\n")

    for r in results:
        print(
            "M %.2f vs %.2f (x%.1f): %d files, differing %d, only_a %d, only_b %d"
            % (
                r["mach_a"], r["mach_b"], r["ratio"], r["n_files_a"],
                len(r["differing_files"]), len(r["only_in_a"]), len(r["only_in_b"]),
            )
        )
        for rel, lines in list(r["differences"].items())[:3]:
            print("    %s:" % rel)
            for ln in lines[:4]:
                print("      %s" % ln)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())