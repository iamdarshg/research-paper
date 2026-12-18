#!/usr/bin/env python3
"""Download only the pinned geometry inputs for the civilian reconstruction pilot."""
import argparse
import hashlib
import io
import json
import re
import tarfile
import tempfile
import urllib.request
import zipfile
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
EMMI = "https://huggingface.co/datasets/mistralai/Emmi-Wing/resolve/883f11a05a0ce9ab7957e295cbd4a03f66d49f06/"
AERO = ("https://huggingface.co/datasets/fyyqwq/AeroVerse/resolve/108b2bcf01d62e7a0fc5b7c9fd47d4cdfe68952e/"
        "archives/transport_turboprop/transport_turboprop-00088.tar.zst")
CRM = ("https://huggingface.co/datasets/nvidia/HiLiftAeroML/resolve/bbec30bcfc6103309c1375c5228b3ad0a586bfaf/"
       "geo_LHC001_AoA_4/geo_LHC001_AoA_4.stl")
CRM_BYTES = 205550884
CRM_SHA = "ab0f59a9e20f792db86bc387ff67b672193b0804d875371bb12c6e2c4008e3ce"
PREFIX = 40 * 1024**2
# file path, raw-deflate payload offset, compressed bytes, output bytes, CRC32, object bytes
ZIP_MEMBERS = {
    1426: ("full_dataset/part_01/run_1426.zip", 77702910, 9391768, 19811134, 2058684341, 92128607),
    13766: ("full_dataset/part_13/run_13766.zip", 81399770, 9930454, 20694984, 3161001109, 96545896),
    27240: ("full_dataset/part_27/run_27240.zip", 75440667, 9054803, 19088334, 1869020016, 89318102),
    # Outer scans.zip stores run_61.zip uncompressed. Use the inner STL payload directly.
    61: ("scans.zip", 28532092322 + 94 + 118192644, 13646819, 28624684, 3675638935, 34105190394),
}

def req(url, headers=None):
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=45)

def range_bytes(url, start, size, total):
    end = start + size - 1
    if not (0 <= start <= end < total):
        raise ValueError("Invalid pinned byte range")
    url += ("&" if "?" in url else "?") + f"pilot_range={start}-{end}"
    with req(url, {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}) as f:
        expected = f"bytes {start}-{end}/{total}"
        if f.status != 206 or f.headers.get("Content-Range") != expected:
            raise ValueError(f"Expected exact HTTP 206 range {expected}; refused full or mismatched response")
        data = f.read(size + 1)
    if len(data) != size:
        raise ValueError("Mismatched range byte count")
    return data

def sha(data):
    return hashlib.sha256(data).hexdigest()

def file_matches(path, expected, size=None):
    if not path.is_file() or (size is not None and path.stat().st_size != size):
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == expected

def wing_bytes(compressed, size, crc, expected):
    decomp = zlib.decompressobj(-zlib.MAX_WBITS)
    data = decomp.decompress(compressed, size + 1)
    if (len(data) != size or not decomp.eof or decomp.unused_data or decomp.unconsumed_tail
            or zlib.crc32(data) != crc or sha(data) != expected):
        raise ValueError("STL size, deflate, CRC or SHA-256 mismatch")
    return data

def atomic_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as td:
        temp = Path(td) / "payload"
        temp.write_bytes(data)
        temp.replace(path)

def write_emmi(root):
    path = HERE / "emmi-pilot/civilian_wing_condition_labels.json"
    manifest = {r["case"]: r["geometry_sha256"] for r in json.loads(path.read_text())}
    if set(manifest) != set(ZIP_MEMBERS):
        raise ValueError("Unexpected Emmi manifest IDs")
    for i, (name, offset, count, size, crc, total) in ZIP_MEMBERS.items():
        directory = root / ("emmi-pilot" if i == 61 else "emmi-pilot/release-pilot")
        dest = directory / f"run_{i}.zip"
        if dest.exists():
            with zipfile.ZipFile(dest) as z:
                info = z.getinfo("wing.stl")
                if info.file_size != size or sha(z.read(info)) != manifest[i]:
                    raise ValueError(f"Existing {dest.name} disagrees; remove it from the output folder and retry")
            print(f"Verified existing Emmi-Wing {i}")
            continue
        data = wing_bytes(range_bytes(EMMI + name, offset, count, total), size, crc, manifest[i])
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as td:
            temp = Path(td) / "geometry-only.zip"
            with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as z:
                z.writestr("wing.stl", data)
            temp.replace(dest)
        print(f"Verified Emmi-Wing {i} (STL only)")

def write_aero(root):
    manifest = json.loads((HERE / "aeroversesources/sample_manifest.json").read_text())
    target = root / "aeroversesources"
    pending = {}
    for row in manifest:
        if (not re.fullmatch(r"records/transport_turboprop/G99/G99_90[789]/mesh\.obj", row["path"])
                or not re.fullmatch(r"G99-G99_90[789]\.obj", row["local"])):
            raise ValueError("Unexpected AeroVerse entry")
        dest = target / row["local"]
        if not file_matches(dest, row["sha256"]):
            if dest.exists():
                raise ValueError(f"Existing {dest.name} disagrees")
            pending[row["path"]] = (dest, row["sha256"])
    if not pending:
        print("Verified existing AeroVerse G99 meshes")
        return
    import zstandard
    compressed = range_bytes(AERO, 0, PREFIX, 443302277)
    matches = {}
    with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(compressed)) as raw:
        with tarfile.open(fileobj=raw, mode="r|") as archive:
            for entry in archive:
                if entry.name not in pending:
                    continue
                if not entry.isfile() or entry.size > 20_000_000:
                    raise ValueError("Unsafe or oversized OBJ member")
                data = archive.extractfile(entry).read()
                if sha(data) != pending[entry.name][1] or entry.name in matches:
                    raise ValueError("AeroVerse OBJ integrity failure")
                matches[entry.name] = data
                if len(matches) == len(pending):
                    break
    if matches.keys() != pending.keys():
        raise ValueError("Pinned 40 MiB prefix did not contain all requested meshes")
    for name, data in matches.items():
        atomic_bytes(pending[name][0], data)
    print("Verified AeroVerse G99 meshes")

def write_crm(root):
    dest = root / "crmhl.stl"
    if file_matches(dest, CRM_SHA, CRM_BYTES):
        print("Verified existing HiLiftAeroML CRM-HL mesh")
        return
    if dest.exists():
        raise ValueError("Existing crmhl.stl disagrees")
    with tempfile.TemporaryDirectory(dir=root) as td:
        temp = Path(td) / "crmhl.stl"
        digest = hashlib.sha256()
        n = 0
        with req(CRM, {"Accept-Encoding": "identity"}) as f, temp.open("wb") as out:
            length = f.headers.get("Content-Length")
            if f.status != 200 or (length is not None and int(length) != CRM_BYTES):
                raise ValueError("Unexpected CRM-HL response")
            while data := f.read(min(1024**2, CRM_BYTES - n + 1)):
                n += len(data)
                if n > CRM_BYTES:
                    raise ValueError("CRM-HL response exceeded pinned length")
                digest.update(data)
                out.write(data)
        if n != CRM_BYTES or digest.hexdigest() != CRM_SHA:
            raise ValueError("CRM-HL size or SHA-256 mismatch")
        temp.replace(dest)
    print("Verified HiLiftAeroML CRM-HL mesh")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", choices=("emmi", "aeroverse", "crm"), help="Fetch one source only")
    p.add_argument("--output", type=Path, default=HERE, help="Output root (default: beside this script)")
    p.add_argument("--plan", action="store_true", help="Print pinned payload sizes without network access")
    args = p.parse_args()
    sizes = {"emmi": sum(r[2] for r in ZIP_MEMBERS.values()), "aeroverse": PREFIX, "crm": CRM_BYTES}
    chosen = [args.only] if args.only else list(sizes)
    for key in chosen:
        print(f"{key}: {sizes[key]:,} payload bytes (uncached)")
    if not args.plan:
        args.output.mkdir(parents=True, exist_ok=True)
        for key in chosen:
            {"emmi": write_emmi, "aeroverse": write_aero, "crm": write_crm}[key](args.output)

if __name__ == "__main__":
    main()
