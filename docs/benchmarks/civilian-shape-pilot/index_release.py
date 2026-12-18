"""Snapshot the pinned publisher tree, retaining only native STL files."""
import json
import re
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

REV = "bbec30bcfc6103309c1375c5228b3ad0a586bfaf"
REPO = "nvidia/HiLiftAeroML"
TREE = f"https://huggingface.co/api/datasets/{REPO}/tree/{REV}"
PATTERN = re.compile(r"(geo_LHC(\d{3})_AoA_(-?\d+(?:\.\d+)?))/\1\.stl")

def main():
    url = TREE + "?recursive=true&limit=1000"
    rows = []
    visited = set()
    while url:
        if url in visited or not url.startswith(TREE + "?"):
            raise ValueError("unexpected pagination")
        visited.add(url)
        with urlopen(url, timeout=45) as response:
            entries = json.load(response)
            next_url = re.search(r'<([^>]+)>;\s*rel="next"', response.headers.get("Link", ""))
        for entry in entries:
            if entry["type"] != "file" or not entry["path"].lower().endswith(".stl"):
                continue
            match = PATTERN.fullmatch(entry["path"])
            if not match:
                raise ValueError(f"unexpected STL path: {entry['path']}")
            lfs = entry["lfs"]
            if lfs["size"] != entry["size"] or not re.fullmatch("[0-9a-f]{64}", lfs["oid"]):
                raise ValueError("unexpected content metadata")
            rows.append([int(match[2]), match[3], entry["size"], lfs["oid"]])
        print(len(visited), len(rows), flush=True)
        url = next_url[1] if next_url else None
    rows.sort(key=lambda r: (r[0], float(r[1])))
    sizes_by_hash = {r[3]: r[2] for r in rows}
    ids = Counter(r[0] for r in rows)
    angles = Counter(r[1] for r in rows)
    if (len(rows) != 1800 or len({(r[0], r[1]) for r in rows}) != 1800
        or set(ids) != set(range(1,181)) or set(ids.values()) != {10}
        or len(angles) != 10 or set(angles.values()) != {180}):
        raise ValueError("incomplete pinned STL matrix")
    print(len(rows), len(sizes_by_hash), sum(r[2] for r in rows), sum(sizes_by_hash.values()), angles)
    header = json.dumps({"repo": REPO, "revision": REV, "columns": ["geometry_id","aoa","bytes","sha256"]})
    Path(__file__).with_name("hilift_stl_index.json").write_text(
        header[:-1] + ', "stls": [\n' + ',\n'.join(json.dumps(r) for r in rows) + '\n]}\n',
        encoding="utf-8"
    )

if __name__ == "__main__":
    main()
