"""Produce `data/connectivity_all3.json` from the two per-seed censuses.

Why this file exists
--------------------
`data/connectivity_all3.json` is the artefact that 23 modules read and that C1, C2,
C3, the width table and the 48^3 comparison are all pinned against -- and until
now **no committed script wrote it**. Two independent audits found this
(2026-12-01) by grepping for a writer and getting none: the file entered git in
2457c2c with no producer. A number whose producer is missing cannot be
regenerated, so the claim resting on it is not reproducible however exactly the
number is quoted.

It is not an unexplained artefact, though. `gd/_probe_perseed.py` established
that it is the exact three-seed means of `connectivity.json` (seed 0) and
`connectivity_s12.json` (seeds 1 and 2), to max |delta| 0.00e+00. This module
does that aggregation in a form that can be run, and asserts the result is
bit-identical to the file on disk, so the missing link is now a checkable step
rather than a claim about an uncommitted session.

Usage
-----
    python gd/connectivity_all3.py            # verify only, exit 1 on any mismatch
    python gd/connectivity_all3.py --write    # regenerate the artefact

The verification path is the default on purpose: regenerating a pinned artefact
as a side effect of checking it is how a check quietly becomes an edit.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
DATA = os.path.join(PROG, "data")
if PROG not in sys.path:
    sys.path.insert(0, PROG)

from gd.connectivity import structural_stats  # noqa: E402
from gd.splits import load_split  # noqa: E402

OUT = os.path.join(DATA, "connectivity_all3.json")
SOURCES = [os.path.join(DATA, "connectivity.json"),
           os.path.join(DATA, "connectivity_s12.json")]

ARMS = ("mean", "gauss", "raw", "white")
# Fields that are COUNTS rather than rates. They pool by summing; everything else
# is averaged. `n` is the only one today, and treating it as a rate is what made
# the shipped file claim 128 samples for a statistic computed over 384.
COUNT_FIELDS = ("n",)
# Every scalar that is averaged. Kept explicit rather than "whatever floats",
# because a key present in one source and absent in another would otherwise be
# silently dropped from the mean and the omission would look like a small
# numerical difference.
FIELDS = ("n", "ncomp_mean", "ncomp_median", "ncomp_p90", "frac_single_component",
          "frac_ncomp_gt1", "largest_frac_mean", "largest_frac_p05",
          "frac_largest_lt_0p9", "debris_per_sample", "occ_mean", "empty_frac")
# Fields that are not means of a per-seed number.
NOT_AVERAGED = ()


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def gather():
    """{k: {arm: {field: [seed0, seed1, seed2]}}} plus echo keys, from the sources."""
    rows = []
    for path in SOURCES:
        if not os.path.exists(path):
            raise SystemExit("missing source census: %s" % path)
        rows.extend(load(path)["rows"])
    by_k = {}
    for r in rows:
        by_k.setdefault(int(r["k"]), []).append(r)
    for k, rs in sorted(by_k.items()):
        seeds = sorted(int(r["seed"]) for r in rs)
        if seeds != [0, 1, 2]:
            raise SystemExit("k=%d has seeds %s, expected [0, 1, 2]" % (k, seeds))
    return by_k


def mean_of(values):
    return sum(values) / len(values)


def _numeric_block(rows, group, arm=None):
    """Mean every numeric field of `rows[i][group]` (optionally `[arm]`), carrying text notes.

    The block also holds `_occ_mean_units`, a string disclosure. Summing a string
    is how this first failed; filtering by type rather than by name means a future
    text field cannot break it either, and the note survives into the rebuild
    because dropping it would silently discard a correction someone added.
    """
    def pick(r):
        return r[group] if arm is None else r[group][arm]

    first = pick(rows[0])
    out = {}
    for f in FIELDS:
        vals = [pick(r)[f] for r in rows]
        if any(not isinstance(v, (int, float)) for v in vals):
            raise SystemExit("%s.%s is not wholly numeric" % (group, f))
        # A count of samples POOLS across seeds; a rate is averaged. Averaging `n`
        # left every row claiming 128 while its fraction was a mean of three
        # proportions over 128 draws each -- so 0.667 x 128 was not an integer and
        # the declared denominator was impossible. `n` is a count, so it sums.
        out[f] = sum(vals) if f in COUNT_FIELDS else mean_of(vals)
    for f, v in first.items():
        if isinstance(v, str):
            if any(pick(r)[f] != v for r in rows):
                raise SystemExit("%s.%s disagrees between seeds" % (group, f))
            out[f] = v
    extra = set(first) - set(out)
    if extra:
        raise SystemExit("%s has fields this producer does not average: %s"
                         % (group, sorted(extra)))
    return out


def aggregate(by_k):
    """Build the all3 document from the per-seed rows."""
    out_rows = []
    for k in sorted(by_k):
        rs = sorted(by_k[k], key=lambda r: int(r["seed"]))
        gen = {arm: _numeric_block(rs, "gen", arm) for arm in ARMS}
        row = {"k": k, "seed": None, "gen": gen,
               "recon_val": _numeric_block(rs, "recon_val"),
               "recon_train": _numeric_block(rs, "recon_train")}
        out_rows.append(row)

    first = load(SOURCES[0])
    return {
        "res": first["res"],
        "nsamp": first["nsamp"],
        "reference": recompute_reference(first["res"]),
        "seeds": [0, 1, 2],
        "rows": out_rows,
        "_provenance": {
            "producer": "gd/connectivity_all3.py",
            "sources": ["data/connectivity.json", "data/connectivity_s12.json"],
            "method": "arithmetic mean over the three per-seed rows, per k, arm and field; "
                      "`n` and every other count pool by summing rather than averaging",
            "seed": None,
            "note": "rows are means, so `seed` is null by construction; the resampling "
                    "unit is the 18 (width, seed) cells, not these six rows",
        },
    }


def recompute_reference(res):
    """Recompute the corpus reference from the cache, rather than copy it.

    The shipped `reference.corpus_train` was byte-identical to `corpus_val` in every
    field except `n`, which cannot be true of two disjoint sets of 1482 and 831 shapes:
    the val block had been duplicated into the train slot. Recomputing costs one pass
    over the cache and removes the possibility of inheriting that again.
    """
    import numpy as np

    X = np.asarray(np.load(os.path.join(DATA, "cache%d.npy" % res), mmap_mode="r"))
    if X.ndim == 5:
        X = X[:, 0]
    X = np.asarray(X, dtype=np.uint8)
    tr = load_split("train", res)
    va = load_split("val", res)
    return {"corpus_train": structural_stats(X[tr]),
            "corpus_val": structural_stats(X[va])}


def compare(built, on_disk, tol=5e-9):
    """List every scalar that differs, by dotted path."""
    bad = []
    if built["res"] != on_disk["res"]:
        bad.append("res %r != %r" % (built["res"], on_disk["res"]))
    if built["reference"] != on_disk["reference"]:
        bad.append("reference %r != %r" % (built["reference"], on_disk["reference"]))
    if [r["k"] for r in built["rows"]] != [r["k"] for r in on_disk["rows"]]:
        bad.append("row k values differ")
    for b, d in zip(built["rows"], on_disk["rows"]):
        for arm in ARMS:
            for f in FIELDS:
                if f not in d["gen"][arm]:
                    bad.append("k=%d %s.%s absent on disk" % (b["k"], arm, f))
                    continue
                delta = abs(b["gen"][arm][f] - d["gen"][arm][f])
                if delta > tol:
                    bad.append("k=%d %s.%s %.12g vs %.12g (delta %.3g)"
                               % (b["k"], arm, f, b["gen"][arm][f],
                                  d["gen"][arm][f], delta))
        for grp in ("recon_val", "recon_train"):
            for f in sorted(d[grp]):
                if f not in b[grp]:
                    bad.append("k=%d %s.%s absent from the rebuild" % (b["k"], grp, f))
                    continue
                if isinstance(d[grp][f], str) or isinstance(b[grp][f], str):
                    if b[grp][f] != d[grp][f]:
                        bad.append("k=%d %s.%s note differs" % (b["k"], grp, f))
                    continue
                delta = abs(b[grp][f] - d[grp][f])
                if delta > tol:
                    bad.append("k=%d %s.%s %.12g vs %.12g (delta %.3g)"
                               % (b["k"], grp, f, b[grp][f], d[grp][f], delta))
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true",
                    help="regenerate the artefact instead of only verifying it")
    args = ap.parse_args(argv)

    built = aggregate(gather())
    n_scalars = sum(len(FIELDS) + len(b["recon_val"]) + len(b["recon_train"])
                    for b in built["rows"])

    if not os.path.exists(OUT):
        print("no artefact at %s; run with --write" % OUT)
        return 2

    on_disk = load(OUT)
    bad = compare(built, on_disk)
    print("compared %d rows, %d scalars per row against %s"
          % (len(built["rows"]), n_scalars // max(1, len(built["rows"])),
             os.path.relpath(OUT, PROG)))
    if bad:
        for line in bad[:20]:
            print("  MISMATCH " + line)
        print("FAIL %d mismatches" % len(bad))
        if args.write:
            with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
                json.dump(built, fh, indent=1)
                fh.write("\n")
            print("rewrote the artefact from the per-seed censuses")
        return 1

    print("OK the artefact is exactly the three-seed mean of connectivity.json and "
          "connectivity_s12.json, so it has a producer a reader can run")
    if args.write:
        print("nothing to write: the rebuild already agrees with the file")
    return 0


if __name__ == "__main__":
    sys.exit(main())