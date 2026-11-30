"""Ship the split manifests, and ship the checkpoints' hashes rather than the weights.

A fresh clone failed the deliverable audit. Two very different things were behind it.

* The split manifests are 37 KB in total and they *are* the definition of the held-out
  cohort. A paper whose central claim is "held-out performance" cannot be verified if the
  partition lives only on the author's disk. They were gitignored by a blanket
  `research_programme/data/*.npy` rule aimed at the 316 MB feature caches, so the rule was
  right and its scope was wrong. They are committed here.

* The checkpoints are 133 MB of weights across 60 files. The mandate says to use
  "appropriate storage and provenance references for large files" and not to "commit
  enormous checkpoints indiscriminately", so the correct deliverable is a hash manifest
  plus the committed command that regenerates them -- not the binary blobs. This script
  writes `data/checkpoint_manifest.json` with a sha256 and byte size for every checkpoint
  so any copy a reader obtains can be verified against the one these results came from.
"""
import hashlib
import io
import json
import os

PROG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(PROG)
GITIGNORE = os.path.join(REPO, ".gitignore")
NL = "\n"


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- 1. split manifests
ig = io.open(GITIGNORE, encoding="utf-8", newline="").read()
nl = "\r\n" if "\r\n" in ig else "\n"
needle = "research_programme/data/*.npy"
assert needle in ig, "the blanket npy rule is not where this script expects it"
negation = ("# the split manifests are the definition of the held-out cohort: 37 KB in total and\n"
            "# the only record of which designs were held out. The blanket rule above exists to\n"
            "# keep the 316 MB feature caches out of the tree, and was catching these too.\n"
            "!research_programme/data/split_train.npy\n"
            "!research_programme/data/split_val.npy\n"
            "!research_programme/data/split_train_48.npy\n"
            "!research_programme/data/split_val_48.npy")
if "!research_programme/data/split_train.npy" not in ig:
    ig = ig.replace(needle, needle + nl + negation.replace("\n", nl), 1)
    io.open(GITIGNORE, "w", encoding="utf-8", newline="").write(ig)
    print("gitignore: split manifests un-ignored")
else:
    print("gitignore: split manifests already un-ignored")

splits = {}
for nm in ("split_train.npy", "split_val.npy", "split_train_48.npy", "split_val_48.npy"):
    p = os.path.join(PROG, "data", nm)
    assert os.path.exists(p), nm
    splits[nm] = {"bytes": os.path.getsize(p), "sha256": sha256(p)}
print("splits:", len(splits), "files,", sum(v["bytes"] for v in splits.values()), "bytes")

# ---------------------------------------------------------------- 2. checkpoint manifest
runs = os.path.join(PROG, "runs")
entries = []
for tag in sorted(os.listdir(runs)):
    d = os.path.join(runs, tag)
    if not os.path.isdir(d):
        continue
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".pt"):
            continue
        p = os.path.join(d, fn)
        entries.append({
            "run": tag,
            "file": fn,
            "bytes": os.path.getsize(p),
            "sha256": sha256(p),
        })
assert entries, "no checkpoints found"

total = sum(e["bytes"] for e in entries)
man = {
    "why_not_committed": (
        "%.1f MB of weights across %d files. The mandate directs provenance references for "
        "large files rather than indiscriminate commits, so the hashes ship and the weights "
        "do not. Every claim in the paper is regenerated from committed JSON artefacts by "
        "committed scripts, so the weights are needed only to re-run generation, not to "
        "verify a reported number." % (total / 1e6, len(entries))),
    "n_checkpoints": len(entries),
    "total_bytes": total,
    "regenerate": [
        "python gd/prepare_corpus.py          # rebuilds data/cache32.npy and data/cache48.npy",
        "python gd/stage_a.py --k 16 --seed 0 # writes runs/res32_k16_s0/{vae.pt,diff_white.pt}",
        "python gd/stage_a_pop.py             # the full sweep: 6 widths x 3 seeds at 32^3",
    ],
    "verification": (
        "sha256 of each file's bytes; compare against the row for that run. A mismatch means "
        "the checkpoint is not the one these results came from, and numbers reproduced from "
        "it are not comparable to the paper."),
    "splits": splits,
    "entries": entries,
}
out = os.path.join(PROG, "data", "checkpoint_manifest.json")
with open(out, "w", encoding="utf-8", newline=NL) as f:
    json.dump(man, f, indent=2, sort_keys=True)
    f.write("\n")
print("wrote data/checkpoint_manifest.json: %d checkpoints, %.1f MB" % (len(entries), total / 1e6))
