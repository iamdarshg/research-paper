"""Throwaway probe: does P21 see the 75-epoch caption value at all?"""
import re
import sys

sys.path.insert(0, ".")
from gd import verify_numbers as V


def flat_of(text):
    raw = V.read_tex_tree()
    body = "\n".join("" if ln.lstrip().startswith("%") else V.strip_comment(ln)
                     for ln in raw.splitlines())
    return re.sub(r"\s+", " ", body.replace("$", ""))


def p21(flat):
    for name, ok, msg in V.semantic_predicates(flat):
        if name == "P21":
            return ok, msg
    return None, "P21 predicate not found"


flat = flat_of(None)
print("BASELINE           ", p21(flat))

for label, old, new in [
    ("75ep value 0.689->0.700", "0.689 at 75", "0.700 at 75"),
    ("75ep value 0.689->0.753", "0.689 at 75", "0.753 at 75"),
    ("delete 75ep clause", ", 0.689 at 75 and 0.677 at 150", " and 0.677 at 150"),
    ("delete whole four-width clause", "averaged over the four decoder widths the reconstruction mean is 0.753 at 25 epochs, 0.689 at 75 and 0.677 at 150", "the reconstruction mean varies"),
]:
    mutated = flat.replace(old, new)
    changed = mutated != flat
    ok, msg = p21(mutated) if changed else (None, "MUTATION DID NOT APPLY")
    print(f"{label:32s} applied={changed!s:5s} -> ok={ok} {msg[:70]}")

# How many epoch means does the predicate assert?
cap = V.load("capacity_all3.json")
by = {}
for r in cap["cells"]:
    by.setdefault(r["epochs"], []).append(r["recon_single_mean"])
for k in sorted(by):
    print(f"  epochs={k:3d} n={len(by[k])} mean={sum(by[k])/len(by[k]):.6f}")
