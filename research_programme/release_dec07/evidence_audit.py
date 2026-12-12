"""Read-only, standard-library evidence arithmetic. Never unpickle or load tensors."""
from __future__ import annotations

import ast
import collections
import hashlib
import json
import math
import pickletools
import statistics
import struct
import zipfile
from pathlib import Path, PureWindowsPath

MAX_FILE_BYTES = 96 * 1024**2
MAX_HEADER_BYTES = 10_000
# Hashes of the original capture manifests, not regenerated checkout manifests.
_CAPTURE_MANIFESTS = {
    "evidence-v2": "b8a5ba2e5f091b9f3d31a0a169d17d82698862ee1ea86e365bc0016c2674ae52",
    "evidence-addendum-v1": "22179355d3861ba312c9d49b0ab617ebb4fac3c4075ccfc244f70d2366009046",
}
_CAPTURE_ROOT = PureWindowsPath(
    "D:/CodeProjects/research-paper-codex-release-dec06/docs/aegis/work/"
    "2026-12-07-aircraft-paper"
)


def sha256(path: Path) -> str:
    path = Path(path)
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError("file exceeds streaming hash budget")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def _copied_source(path: Path, record: dict, *, allow_archive: bool) -> Path:
    root = path.parent
    source = Path(record["snapshot"]).resolve()
    if not source.is_relative_to(root):
        rel = record.get("relativePath", "")
        parts = rel.split("/")
        if (not allow_archive or not parts
                or any(part in {"", ".", ".."} or ":" in part or chr(92) in part
                       for part in parts)
                or PureWindowsPath(record["snapshot"]) !=
                   _CAPTURE_ROOT.joinpath(root.name, *parts)):
            raise ValueError("copied path is outside snapshot")
        source = root.joinpath(*parts).resolve()
    if source == root or not source.is_relative_to(root):
        raise ValueError("copied path is outside snapshot")
    return source


def verify_copied_manifest(path: Path) -> int:
    """Verify frozen copies; only exact published manifest identities can be relocated."""
    path = Path(path).resolve()
    raw = path.read_bytes()
    data = json.loads(raw.decode("utf-8-sig"))
    if len(data["records"]) > 100:
        raise ValueError("manifest record cap exceeded")
    expected = _CAPTURE_MANIFESTS.get(path.parent.name)
    allow_archive = hashlib.sha256(raw).hexdigest() == expected
    if (expected and not allow_archive and b"\r" not in raw
            and hashlib.sha256(raw.replace(b"\n", b"\r\n")).hexdigest() == expected):
        raise ValueError("checkout normalized this frozen manifest; stage the original "
                         "evidence bundle and verify its recorded hashes")
    seen = set()
    for record in data["records"]:
        if not record.get("snapshot") or record.get("status", "pinned-copy") != "pinned-copy":
            continue
        source = _copied_source(path, record, allow_archive=allow_archive)
        if source in seen:
            raise ValueError("duplicate copied path")
        if sha256(source) != record["sha256"]:
            raise ValueError(f"hash mismatch: {source.name}")
        seen.add(source)
    return len(seen)


def _npy_header(stream):
    if stream.read(6) != b"\x93NUMPY":
        raise ValueError("not a NumPy array header")
    version = stream.read(2)
    if version not in (b"\x01\x00", b"\x02\x00", b"\x03\x00"):
        raise ValueError("unsupported NumPy header version")
    width = 2 if version[0] == 1 else 4
    raw = stream.read(width)
    if len(raw) != width:
        raise ValueError("truncated header length")
    length = int.from_bytes(raw, "little")
    if length > MAX_HEADER_BYTES:
        raise ValueError("header size cap exceeded")
    raw = stream.read(length)
    if len(raw) != length:
        raise ValueError("truncated array header")
    header = ast.literal_eval(raw.decode("utf-8" if version[0] == 3 else "latin1"))
    shape = header.get("shape")
    if not isinstance(shape, tuple) or not all(type(n) is int and n >= 0 for n in shape):
        raise ValueError("invalid array shape")
    if not isinstance(header.get("descr"), str) or type(header.get("fortran_order")) is not bool:
        raise ValueError("invalid array header")
    return header


def read_integer_split(path: Path) -> set[int]:
    """Read at most 1 MiB of integer indices, without NumPy or pickle."""
    path = Path(path)
    if path.stat().st_size > 1024**2:
        raise ValueError("split file size cap exceeded")
    with path.open("rb") as stream:
        header = _npy_header(stream)
        formats = {"<i8": "<q", "<i4": "<i", ">i8": ">q", ">i4": ">i"}
        if header["descr"] not in formats or len(header["shape"]) != 1:
            raise ValueError("expected a one-dimensional integer split")
        fmt = formats[header["descr"]]
        payload = stream.read()
        if len(payload) != header["shape"][0] * struct.calcsize(fmt):
            raise ValueError("integer payload length mismatch")
        values = [v[0] for v in struct.iter_unpack(fmt, payload)]
    if len(values) != len(set(values)):
        raise ValueError("duplicate split indices")
    if any(v < 0 for v in values):
        raise ValueError("negative split index")
    return set(values)


def summarize_splits(splits: dict[str, set[int]]) -> dict:
    return {
        "split_sizes": {name: len(values) for name, values in splits.items()},
        "spatial_val_in_old_train": len(splits["split_val_48"] & splits["split_train"]),
        "old_val_in_spatial_train": len(splits["split_val"] & splits["split_train_48"]),
        "spatial_train_val_overlap": len(splits["split_train_48"] & splits["split_val_48"]),
        "old_train_val_overlap": len(splits["split_train"] & splits["split_val"]),
        "basis": "index relationships only; corpus ordering and family identity require separate evidence",
    }


def inspect_npz_headers(path: Path) -> list[dict]:
    """Inspect ZIP member headers without reading array payloads."""
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        if len(entries) > 100:
            raise ValueError("archive member cap exceeded")
        result = []
        for entry in entries:
            if not entry.filename.endswith(".npy"):
                continue
            with archive.open(entry) as stream:
                header = _npy_header(stream)
            result.append({"key": entry.filename[:-4], "shape": list(header["shape"]),
                           "dtype": header["descr"], "fortran_order": header["fortran_order"]})
    return result


def inspect_checkpoint_literals(path: Path) -> dict:
    """Extract literal observations, NOT a reconstructed/validated checkpoint object."""
    wanted = {"ch", "base", "hi", "lat", "res", "epochs", "n_params", "iou",
              "steps", "cond_dim", "emb", "p_drop", "pred"}
    with zipfile.ZipFile(path) as archive:
        entries = [e for e in archive.infolist() if e.filename.endswith("/data.pkl")]
        if len(entries) != 1 or entries[0].file_size > 1024**2:
            raise ValueError("checkpoint metadata size/member cap exceeded")
        ops = list(pickletools.genops(archive.read(entries[0])))
    literals = collections.defaultdict(list)
    strings = {"BINUNICODE", "SHORT_BINUNICODE", "UNICODE"}
    scalars = strings | {"BININT", "BININT1", "BININT2", "BINFLOAT", "INT", "FLOAT"}
    for i, (op, arg, _) in enumerate(ops):
        if op.name not in strings or arg not in wanted:
            continue
        j = i + 1
        while j < len(ops) and ops[j][0].name in {"MEMOIZE", "BINPUT", "LONG_BINPUT"}:
            j += 1
        if j < len(ops) and ops[j][0].name in scalars:
            literals[arg].append(ops[j][1])
    return {"scalar_literals": dict(literals),
            "limitation": "opcode observations, not structural unpickling or tensor/architecture validation"}


def _median(values):
    return statistics.median(values) if values else None


def _change(new, old):
    return new / old - 1 if new is not None and old not in (None, 0) else None


def summarize_cfd(data: dict) -> dict:
    """Collapse deterministic repeats by geometry/grid; preserve failed geometries."""
    if len(data["cases"]) > 10_000 or len(data.get("diagnostics", [])) > 10_000:
        raise ValueError("CFD record cap exceeded")
    diagnostics = {}
    for row in data.get("diagnostics", []):
        key = (row["id"], row["grid"], row["seed"])
        if key in diagnostics:
            raise ValueError("duplicate diagnostic identity")
        diagnostics[key] = row
    seen, groups = set(), collections.defaultdict(list)
    generated_grids = set()
    for row in data["cases"]:
        if row["source"] not in {"real", "cond", "uncond"}:
            raise ValueError("unknown CFD source")
        if row["source"] != "real":
            generated_grids.add(row["grid"])
        if row["cd"] is None and not row.get("error"):
            raise ValueError("null coefficient needs a reason")
        key = (row["source"], row.get("regime_tag"), row["grid"], row["id"], row["seed"])
        if key in seen:
            raise ValueError("duplicate case identity")
        seen.add(key)
        if row["cd"] is not None and not math.isfinite(row["cd"]):
            raise ValueError("non-finite coefficient")
        groups[key[:-1]].append(row)
    if len(generated_grids) > 1:
        raise ValueError("multiple generated grids require separate comparisons")
    geometries = []
    for (source, regime, grid, ident), rows in groups.items():
        numbers = [r["cd"] for r in rows if r["cd"] is not None]
        details = [diagnostics.get((ident, grid, r["seed"]), {}) for r in rows]
        areas = [d.get("projected_area_lattice") for d in details]
        area = areas[0] if areas and all(a == areas[0] for a in areas) else None
        if area is not None and (not math.isfinite(area) or area <= 0):
            raise ValueError("invalid reference area")
        re = [d["reynolds_turbulent"] for d in details if d.get("reynolds_turbulent") is not None]
        cd = _median(numbers)
        geometries.append({"source": source, "regime": regime, "grid": grid, "id": ident,
                           "cd": cd, "area_cells": area, "cd_area_cells": cd * area if cd is not None and area is not None else None,
                           "solver_rows": len(rows), "distinct_cd_values": len(set(numbers)),
                           "reynolds_turbulent": _median(re)})
    regimes = {}
    names = sorted({g["regime"] for g in geometries if g["source"] != "real" and g["regime"] is not None})
    for regime in names + ["ALL"]:
        subset = [g for g in geometries if g["source"] != "real" and (regime == "ALL" or g["regime"] == regime)]
        result = {}
        for source in ("cond", "uncond"):
            arm = [g for g in subset if g["source"] == source]
            result[source] = {"unique_geometries": len(arm), "solver_rows": sum(g["solver_rows"] for g in arm),
                              "geometries_with_cd": sum(g["cd"] is not None for g in arm),
                              "geometries_missing_area": sum(g["area_cells"] is None for g in arm),
                              "median_cd": _median([g["cd"] for g in arm if g["cd"] is not None]),
                              "median_cd_times_area_cells": _median([g["cd_area_cells"] for g in arm if g["cd_area_cells"] is not None])}
        result["relative_median_cd_change"] = _change(result["cond"]["median_cd"], result["uncond"]["median_cd"])
        result["relative_median_cd_area_change"] = _change(result["cond"]["median_cd_times_area_cells"], result["uncond"]["median_cd_times_area_cells"])
        regimes[regime] = result
    return {"case_rows": len(data["cases"]), "null_case_rows": sum(r["cd"] is None for r in data["cases"]),
            "geometry_grid_groups": len(geometries), "groups_with_nonidentical_cd": sum(g["distinct_cd_values"] > 1 for g in geometries),
            "geometries": geometries, "regimes": regimes,
            "caveat": "Cd*Aref in lattice cells is a same-grid diagnostic, not dimensional force or mission performance"}


def summarize_upstream_anchors(local_rows: list[dict], upstream_examples: list[dict]) -> dict:
    """Join full internal design names; deduplicate illustrative-folder aliases."""
    if len(local_rows) > 2500 or len(upstream_examples) > 32:
        raise ValueError("design anchor count cap exceeded")
    local, by_folder = {}, {}
    for row in local_rows:
        name = row["design_spec"].get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("missing internal design name")
        if name in local and (local[name]["design_spec"], local[name]["performance"]) != (row["design_spec"], row["performance"]):
            raise ValueError("conflicting local identity")
        local[name] = row
        by_folder[row["source_id"]] = name
    upstream, pair_rows, collisions = {}, 0, 0
    for row in upstream_examples:
        name = row["design_spec"].get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("missing upstream internal design name")
        if row["folder"] in by_folder and by_folder[row["folder"]] != name:
            collisions += 1
        if name in upstream and (upstream[name]["design_spec"], upstream[name]["performance"]) != (row["design_spec"], row["performance"]):
            raise ValueError("conflicting upstream identity")
        upstream[name] = row
        pair_rows += name in local
    matches = []
    for name, remote in upstream.items():
        if name not in local:
            continue
        row = local[name]
        fields = {key: {"local": row["performance"].get(key), "upstream": value,
                        "equal": row["performance"].get(key) == value}
                  for key, value in remote["performance"].items()
                  if type(value) in (int, float)}
        matches.append({"internal_name": name, "local_source_id": row["source_id"],
                        "design_spec_equal": row["design_spec"] == remote["design_spec"], "fields": fields})
    return {"unique_matched_designs": len(matches), "matched_pair_rows": pair_rows,
            "folder_name_collisions": collisions, "numeric_fields_compared": sum(len(m["fields"]) for m in matches),
            "numeric_fields_equal": sum(f["equal"] for m in matches for f in m["fields"].values()),
            "full_design_specs_equal": sum(m["design_spec_equal"] for m in matches), "matches": matches,
            "scope": "illustrative identity/label anchors only; not full-corpus or physical validation"}


def render_anchor_macros(summary: dict) -> str:
    fields = {"AnchorDesigns": "unique_matched_designs", "AnchorFields": "numeric_fields_compared",
              "AnchorEqualFields": "numeric_fields_equal"}
    return "\n".join(f"\\newcommand{{\\{name}}}{{{summary[key]}}}" for name, key in fields.items()) + "\n"


def render_cfd_table(summary: dict) -> str:
    lines = [r"\begin{tabular}{lrrr}", r"\hline", r"Regime & Unique geometries (C/U) & $\Delta C_d$ (\%) & $\Delta(C_d A)$ (\%) \\", r"\hline"]
    for regime, item in summary["regimes"].items():
        label = regime.replace("_", r"\_")
        counts = f"{item['cond']['unique_geometries']} / {item['uncond']['unique_geometries']}"
        cd = item["relative_median_cd_change"]
        area = item["relative_median_cd_area_change"]
        cd_text = f"{100 * cd:+.2f}" if cd is not None else "--"
        area_text = f"{100 * area:+.2f}" if area is not None else "--"
        lines.append(f"{label} & {counts} & {cd_text} & {area_text} " + r"\\")
    return "\n".join(lines + [r"\hline", r"\end{tabular}", ""])


def run_release_audit(evidence_root: Path, output_dir: Path) -> dict:
    """Verify frozen copies, recompute arithmetic, and write a new output directory."""
    evidence_root, output_dir = Path(evidence_root).resolve(), Path(output_dir).resolve()
    if output_dir.is_relative_to(evidence_root):
        raise ValueError("output must be outside frozen evidence")
    if output_dir.exists():
        raise ValueError("output already exists; choose a fresh run directory")
    snapshot = evidence_root / "evidence-v2"
    manifests = [snapshot / "manifest.json"]
    addendum = evidence_root / "evidence-addendum-v1" / "manifest.json"
    if addendum.exists():
        manifests.append(addendum)
    verified = sum(verify_copied_manifest(path) for path in manifests)
    manifest = json.loads(manifests[0].read_text(encoding="utf-8-sig"))
    pinned = {r["relativePath"] for r in manifest["records"]
              if r.get("status") == "pinned-copy" and r.get("snapshot")}
    data = snapshot / "research_programme" / "data"
    split_names = ("split_train", "split_val", "split_train_48", "split_val_48")
    required = {f"research_programme/data/{name}.npy" for name in split_names}
    required.add("research_programme/data/aero_score.json")
    if not required.issubset(pinned):
        raise ValueError("required analysis input is not a pinned copy")
    splits = {name: read_integer_split(data / f"{name}.npy") for name in split_names}
    cfd = summarize_cfd(json.loads((data / "aero_score.json").read_text(encoding="utf-8-sig")))
    report = {"schema": "aircraft-release-audit/v1", "verified_copied_inputs": verified,
              "source_manifests": {p.parent.name: sha256(p) for p in manifests},
              "splits": summarize_splits(splits), "cfd": cfd,
              "scope": "recomputed stored-record arithmetic only; no training, CFD, tensor loading or scientific confirmation"}
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "analysis.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    (output_dir / "cfd_table.tex").write_text(render_cfd_table(cfd), encoding="utf-8")
    return report


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    default_root = Path(__file__).resolve().parents[2] / "docs/aegis/work/2026-12-07-aircraft-paper"
    parser.add_argument("--evidence-root", type=Path, default=default_root)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = run_release_audit(args.evidence_root, args.output_dir)
    print(json.dumps({"verified_copied_inputs": report["verified_copied_inputs"],
                      "geometry_grid_groups": report["cfd"]["geometry_grid_groups"],
                      "output_dir": str(args.output_dir)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
