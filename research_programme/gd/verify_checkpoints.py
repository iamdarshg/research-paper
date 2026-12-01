"""Verify that the checkpoint manifest describes the checkpoints actually on disk.

The final reviewer's item 2 read: "I did not verify `data/populations_s0.npz`
against the checkpoints (runs/ exists on disk but is untracked, so I could not
distinguish a checkpoint that produced the populations from one that did not;
data/checkpoint_manifest.json exists and I did not validate its hashes)."

That is the honest position for a reader of the repository, and it is the whole
of finding R5: the weights are not committed, so the only bridge between a
reported number and the weights that produced it is this manifest. A manifest
nobody has checked is a claim, not provenance. This module checks it.

What it establishes, and what it does not
-----------------------------------------
It establishes that each file named in the manifest exists at the stated size
and has the stated SHA-256, and that `total_bytes` equals the sum of the files
it names. It therefore proves the manifest is *internally faithful to the disk*.

It does NOT establish that these checkpoints are the ones that produced
`data/populations_s0.npz`. That link needs a re-run of generation from the
weights, which is the expensive path and is not what this script does. The
distinction matters: a hash match rules out silent substitution, corruption and
a manifest written from a different run directory, and rules in nothing about
what the weights compute.

Exit status is 0 only if every hash matches, so this can gate a build.
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
DATA = os.path.join(PROG, "data")
RUNS = os.path.join(PROG, "runs")
MANIFEST = os.path.join(DATA, "checkpoint_manifest.json")

CHUNK = 1 << 20


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def check_files(entries, root, label):
    """Compare (path, expected_size, expected_sha) triples against disk."""
    missing, wrong_size, wrong_hash = [], [], []
    total = 0
    for rel, size, want in entries:
        path = os.path.join(root, rel)
        if not os.path.exists(path):
            missing.append(rel)
            continue
        got_size = os.path.getsize(path)
        total += got_size
        if size is not None and got_size != size:
            wrong_size.append((rel, size, got_size))
            continue
        got = sha256_of(path)
        if got != want:
            wrong_hash.append((rel, want[:12], got[:12]))
    return {
        "label": label,
        "n_expected": len(entries),
        "n_found": len(entries) - len(missing),
        "missing": missing,
        "wrong_size": wrong_size,
        "wrong_hash": wrong_hash,
        "bytes_hashed": total,
        "ok": not (missing or wrong_size or wrong_hash),
    }


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    as_json = "--json" in argv

    if not os.path.exists(MANIFEST):
        print("manifest absent: %s" % MANIFEST)
        return 2
    with open(MANIFEST, encoding="utf-8") as f:
        man = json.load(f)

    ckpt = [(os.path.join(e["run"], e["file"]), e["bytes"], e["sha256"])
            for e in man["entries"]]
    ck = check_files(ckpt, RUNS, "checkpoints")

    splits = [(name, meta.get("bytes"), meta["sha256"])
              for name, meta in man.get("splits", {}).items()]
    sp = check_files(splits, DATA, "splits")

    # The manifest's own totals are a claim about its rows; check them too, since
    # a totals field that disagrees with the rows it summarises is how a stale
    # manifest passes a spot check.
    declared_n = man.get("n_checkpoints")
    declared_bytes = man.get("total_bytes")
    totals_ok = (declared_n == len(man["entries"])
                 and declared_bytes == ck["bytes_hashed"])

    ok = ck["ok"] and sp["ok"] and totals_ok

    if as_json:
        print(json.dumps({"ok": ok, "checkpoints": ck, "splits": sp,
                          "declared_n": declared_n,
                          "declared_bytes": declared_bytes,
                          "totals_ok": totals_ok}, indent=2))
        return 0 if ok else 1

    for r in (ck, sp):
        print("%-12s %d of %d files present, %d bytes hashed"
              % (r["label"], r["n_found"], r["n_expected"], r["bytes_hashed"]))
        for rel in r["missing"]:
            print("   MISSING     %s" % rel)
        for rel, want, got in r["wrong_size"]:
            print("   SIZE        %s expected %d got %d" % (rel, want, got))
        for rel, want, got in r["wrong_hash"]:
            print("   SHA256      %s expected %s got %s" % (rel, want, got))
    if not totals_ok:
        print("   TOTALS      manifest declares %s files / %s bytes, disk has "
              "%d / %d" % (declared_n, declared_bytes,
                           len(man["entries"]), ck["bytes_hashed"]))

    if ok:
        print("\nOK all %d checkpoint hashes and %d split hashes match the "
              "manifest, and its totals agree with the files it names"
              % (ck["n_expected"], sp["n_expected"]))
        print("   (This proves the manifest matches the disk. It does not prove "
              "these weights produced the reported populations; that needs a "
              "generation re-run.)")
    else:
        print("\nFAILED the manifest does not describe the checkpoints on disk")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())