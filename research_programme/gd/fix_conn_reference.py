"""Repair the corpus reference blocks in the connectivity artefacts, and prove the repair.

Reviewer M found that `reference.corpus_train.occ_mean` is the val figure: 0.029975 where the
1482 train shapes average 0.030438710. The same value sits in `connectivity.json` and
`connectivity_s12.json`, so the defect predates the seed pooling.

It cannot be repaired by re-running the producer. `gd/connectivity.py` regenerates the whole
file, including the per-(width, seed) generation rows, which means re-running every sampler;
that is not a repair of one field, it is a new experiment with a different outcome. So this
script recomputes the two reference blocks from the cache using the same `structural_stats`
the producer uses and rewrites **only the differing numeric literals, in place, as text**.

Editing text rather than re-serialising the document is deliberate. A `json.dump` round trip
reformats the whole file (key order, spacing, indentation) and the resulting diff is 600 lines
of noise around a two-value change, which makes review of the actual change impossible and
makes an accidental structural edit easy to miss. The text edit is then re-parsed and the
re-parsed document is compared field by field to a fresh recomputation, so a repair that only
matched the digits it touched is caught.

Why it matters even though no quoted number moves: the field is the denominator of every
"exactly the corpus value" sentence in the matched-occupancy section.
"""
import json
import os
import re
import sys

import numpy as np

PROG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROG not in sys.path:
    sys.path.insert(0, PROG)

from gd.connectivity import structural_stats  # noqa: E402
from gd.splits import load_split  # noqa: E402

DATA = os.path.join(PROG, "data")

TARGETS = ("connectivity.json", "connectivity_s12.json")
BLOCKS = ("corpus_train", "corpus_val")


def recompute(res=32):
    X = np.asarray(np.load(os.path.join(DATA, "cache%d.npy" % res), mmap_mode="r"))
    if X.ndim == 5:
        X = X[:, 0]
    X = np.asarray(X, dtype=np.uint8)
    return {
        "corpus_train": structural_stats(X[load_split("train", res)]),
        "corpus_val": structural_stats(X[load_split("val", res)]),
    }


def _block_span(text, block):
    """(start, end) character span of the `"<block>": {...}` object, by brace matching."""
    key = '"%s"' % block
    i = text.find(key)
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return j, k
    return None


def patch_text(text, blocks):
    """Substitute each block's scalar literals in place. Returns (new_text, changes)."""
    changes = []
    for block in BLOCKS:
        span = _block_span(text, block)
        if span is None:
            continue
        start, end = span
        segment = text[start:end + 1]
        for field, want in blocks[block].items():
            m = re.search(r'("%s":\s*)([^,\n}]+)' % re.escape(field), segment)
            if not m:
                continue
            had = m.group(2).strip()
            if had == repr(want) or _same(had, want):
                continue
            new_seg = segment[:m.start(2)] + repr(want) + segment[m.end(2):]
            changes.append((block, field, had, repr(want)))
            segment = new_seg
        text = text[:start] + segment + text[end + 1:]
    return text, changes


def _same(literal, want):
    try:
        return float(literal) == float(want)
    except (TypeError, ValueError):
        return False


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    apply = "--apply" in argv
    fresh = recompute(32)

    # The two splits are disjoint and unequal in size, so these must differ. Assert it here
    # rather than trusting the same reasoning that let the duplicate through.
    assert fresh["corpus_train"]["n"] == 1482, fresh["corpus_train"]["n"]
    assert fresh["corpus_val"]["n"] == 831, fresh["corpus_val"]["n"]
    assert fresh["corpus_train"]["occ_mean"] != fresh["corpus_val"]["occ_mean"], (
        "the two splits recomputed to the same occupancy; the splits are broken, not the file")

    total = 0
    for name in TARGETS:
        path = os.path.join(DATA, name)
        if not os.path.exists(path):
            print("%-28s absent, skipped" % name)
            continue
        with open(path, encoding="utf-8", newline="") as fh:
            text = fh.read()
        doc = json.loads(text)
        if doc.get("res") != 32:
            print("%-28s res=%r, skipped (cache is 32^3)" % (name, doc.get("res")))
            continue

        new_text, changes = patch_text(text, fresh)
        print("%-28s %d literal(s) to change" % (name, len(changes)))
        for block, field, had, want in changes:
            print("    %s.%s %s -> %s" % (block, field, had, want))
        total += len(changes)

        if apply and changes:
            # Re-parse before writing: a text edit that produced invalid JSON must never land.
            check = json.loads(new_text)
            for block in BLOCKS:
                if check["reference"][block] != fresh[block]:
                    print("    REFUSED: reparsed %s does not equal the recomputation" % block)
                    return 2
            if check["rows"] != doc["rows"]:
                print("    REFUSED: the rows changed, and this repair must not touch them")
                return 2
            with open(path, "w", encoding="utf-8", newline="") as fh:
                fh.write(new_text)
            print("    written (%d -> %d bytes)" % (len(text), len(new_text)))

    if not total:
        print("no disagreement: every reference block already reproduces")
        return 0
    if not apply:
        print("\n(dry run; pass --apply to write)")
        return 1

    for name in TARGETS:
        path = os.path.join(DATA, name)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8", newline="") as fh:
            doc = json.loads(fh.read())
        if doc.get("res") != 32:
            continue
        assert doc["reference"] == fresh, "VERIFY FAILED %s" % name
        print("verified %s reference == fresh recomputation" % name)
    return 0


if __name__ == "__main__":
    sys.exit(main())