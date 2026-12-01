"""Mutate each abstract number and ask the real verifier whether it notices.

`audit_abstract_pins.py` only looks at the presence-pin list, so it reports a
value as unguarded when a semantic predicate would in fact catch it. This tool
answers the question directly: perturb one number at a time in the manuscript,
run the shipped verifier exactly as the build does, and record whether it fails.
A number that survives perturbation is a number no script is protecting.

Read-only in effect: the manuscript is restored from a sha256-checked copy after
every probe, and the tool refuses to exit if the tree did not come back.
"""
from __future__ import annotations

import hashlib
import io
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
TEX = os.path.join(PROG, "manuscript", "main.tex")
WANT = os.environ.get("ABSTRACT_ONLY", "1") == "1"


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def slice_env(src, begin, end):
    i = src.find(begin)
    j = src.find(end, i)
    return "" if i < 0 or j < 0 else src[i:j]


def decimal_tokens(text):
    """Values a reader would quote. En/em dashes separate ranges; they are not signs."""
    txt = text.replace("\u2013", " ").replace("\u2014", " ")
    txt = re.sub(r"--", " ", txt)
    txt = re.sub(r"\s+", " ", txt.replace("$", "").replace("{,}", ","))
    return re.findall(r"(?<![\d.])-?\d+\.\d+(?![\d])", txt)


def perturb(value):
    """Change the last significant digit, keeping a plausible-looking number."""
    m = re.match(r"^(-?)(\d+(?:\.\d+)?)$", value)
    if not m:
        return None
    sign, body = m.group(1), m.group(2)
    if "." in body:
        head, _, tail = body.partition(".")
        # bump the final decimal digit, wrapping 9 -> 8 so the length never changes
        d = tail[-1]
        d2 = str((int(d) + 1) % 9 if int(d) != 9 else 8)
        return sign + head + "." + tail[:-1] + d2
    return sign + str(int(body) + 1)


def verifier_ok():
    r = subprocess.run([sys.executable, "-X", "utf8", os.path.join(HERE, "verify_numbers.py")],
                       cwd=PROG, capture_output=True, text=True,
                       env=dict(os.environ, SOURCE_DATE_EPOCH="1735689600"))
    out = r.stdout + r.stderr
    fails = [ln.strip() for ln in out.splitlines() if "FAIL" in ln or "FALSE" in ln]
    return r.returncode == 0, fails


def main():
    src0 = io.open(TEX, encoding="utf-8", newline="").read()
    before = sha(TEX)
    scope = slice_env(src0, r"\begin{abstract}", r"\end{abstract}") if WANT else src0
    if not scope:
        raise SystemExit("could not find the abstract")

    toks = []
    for t in decimal_tokens(scope):
        if t not in toks:
            toks.append(t)
    print("probing %d distinct decimal tokens in %s\n"
          % (len(toks), "the abstract" if WANT else "the whole source"))

    ok0, _ = verifier_ok()
    if not ok0:
        raise SystemExit("the verifier fails on the clean tree; fix that before probing")

    guarded, unguarded = [], []
    try:
        for t in toks:
            alt = perturb(t)
            if alt is None or alt == t:
                continue
            # Replace exactly one textual occurrence inside the abstract span.
            i = src0.find(scope)
            j = i + len(scope)
            span = src0[i:j]
            k = span.find(t)
            # skip a token whose first occurrence is part of a longer number
            while k >= 0 and (span[k + len(t):k + len(t) + 1].isdigit()
                              or (k > 0 and span[k - 1] in "0123456789.")):
                k = span.find(t, k + 1)
            if k < 0:
                print("  SKIP %-9s no clean occurrence" % t)
                continue
            mutated = src0[:i] + span[:k] + alt + span[k + len(t):] + src0[j:]
            io.open(TEX, "w", encoding="utf-8", newline="").write(mutated)
            try:
                ok, fails = verifier_ok()
            finally:
                io.open(TEX, "w", encoding="utf-8", newline="").write(src0)
            if ok:
                unguarded.append(t)
                print("  SILENT  %-9s -> %-9s no check objected" % (t, alt))
            else:
                guarded.append(t)
                print("  caught  %-9s -> %-9s %s" % (t, alt, fails[0][:74] if fails else ""))
    finally:
        io.open(TEX, "w", encoding="utf-8", newline="").write(src0)

    after = sha(TEX)
    print("\ncaught %d, silent %d; restored=%s" % (len(guarded), len(unguarded),
                                                   before == after))
    if unguarded:
        print("silent: " + ", ".join(unguarded))
    if before != after:
        raise SystemExit("the manuscript was NOT restored")
    ok1, _ = verifier_ok()
    print("final verifier ok=%s" % ok1)
    return 0 if ok1 else 1


if __name__ == "__main__":
    sys.exit(main())