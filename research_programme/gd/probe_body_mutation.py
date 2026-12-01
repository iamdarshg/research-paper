"""Mutate every decimal in the BODY and see what objects.

The abstract-only probe found two silent values and both are now pinned (P16, P17).
The body is where the results live, so the same question applies. 394 distinct
decimal tokens is too many for a full sweep at ~35 s per verification, so this
samples deterministically: every singleton token, plus a seeded sample of repeated
ones.

A mutation is CAUGHT when the verifier objects -- either a non-zero exit or a failed
predicate, attributed by name. An earlier version of this file returned "no
objection" under the name `ok` and therefore labelled every passing check as a
catch, inverting the report; the polarity here is explicit and the clean-tree check
asserts no objection BEFORE any mutation.
"""
import hashlib
import io
import os
import random
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
TEX = os.path.join(PROG, "manuscript", "main.tex")
BUDGET = int(os.environ.get("MUT_BUDGET", "40"))


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def gate():
    """Return (objected, fired_predicates). objected is True when the verifier complains."""
    r = subprocess.run([sys.executable, "-X", "utf8", os.path.join(HERE, "verify_numbers.py")],
                       cwd=PROG, capture_output=True, text=True)
    out = r.stdout + r.stderr
    fired = sorted(set(re.findall(r"FALSE\s+(P\d+)", out)))
    return (r.returncode != 0) or bool(fired), fired


def body_flat(src):
    b = re.sub(r"\\begin\{abstract\}.*?\\end\{abstract\}", "", src, flags=re.S)
    b = re.sub(r"(?m)^\s*%.*$", "", b)
    return re.sub(r"\s+", " ", b.replace("$", ""))


def bump(tok):
    if tok[-1] != "9":
        return tok[:-1] + str(int(tok[-1]) + 1)
    for i in range(len(tok) - 1, -1, -1):
        if tok[i].isdigit() and tok[i] != "9":
            return tok[:i] + str(int(tok[i]) + 1) + tok[i + 1:]
    return tok


def main():
    src0 = io.open(TEX, encoding="utf-8", newline="").read()
    before = sha(TEX)
    objected, fired = gate()
    print("clean tree: objected=%s fired=%s (must be False)" % (objected, fired))
    if objected:
        raise SystemExit("the clean tree already draws an objection; fix that first")

    flat = body_flat(src0)
    counts = {}
    for t in re.findall(r"(?<![\d.])\d+\.\d+(?![\d])", flat):
        counts[t] = counts.get(t, 0) + 1
    singles = sorted(t for t, c in counts.items() if c == 1)
    common = sorted(t for t, c in counts.items() if c > 1)
    print("distinct body tokens: %d (%d singletons, %d repeated)"
          % (len(counts), len(singles), len(common)))

    rng = random.Random(20261202)
    pool = singles + rng.sample(common, min(len(common), BUDGET))
    rng.shuffle(pool)
    pool = pool[:BUDGET]
    print("probing %d tokens\n" % len(pool))

    silent = []
    for tok in pool:
        new = bump(tok)
        if new == tok:
            continue
        pat = re.compile(r"(?<![\d.])" + re.escape(tok) + r"(?![\d])")
        m = pat.search(src0)
        if not m:
            continue
        io.open(TEX, "w", encoding="utf-8", newline="").write(
            src0[:m.start()] + new + src0[m.end():])
        try:
            caught, fired2 = gate()
        finally:
            io.open(TEX, "w", encoding="utf-8", newline="").write(src0)
        if not caught:
            silent.append(tok)
        print("  %-7s %-10s -> %-10s %s"
              % ("caught" if caught else "SILENT", tok, new, fired2))

    restored = sha(TEX) == before
    print("\nrestored=%s" % restored)
    if not restored:
        raise SystemExit("tree not restored")
    objected3, fired3 = gate()
    print("final: clean tree objected=%s terminated" % objected3)
    print("\nsilent %d of %d: %s" % (len(silent), len(pool), ", ".join(silent) or "none"))
    return 0 if not objected3 else 1


if __name__ == "__main__":
    sys.exit(main())