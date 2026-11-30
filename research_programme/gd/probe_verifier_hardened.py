"""Prove the hardened verifier fails on each class of drift reviewer 3 (N4) found it blind to.

Each probe mutates a COPY, runs the verifier against it, and requires a non-zero exit. The real
tree is never touched: the artefact and the manuscript are restored in a finally block and their
SHA-256 re-asserted.
"""
import hashlib, json, os, subprocess, sys, shutil

PROG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX = os.path.join(PROG, "manuscript", "main.tex")
BI = os.path.join(PROG, "data", "blind_identity.json")
TG = os.path.join(PROG, "data", "topo_gate.json")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def run():
    r = subprocess.run([sys.executable, "-X", "utf8", os.path.join(PROG, "gd", "verify_numbers.py"),
                        "--quiet"], cwd=PROG, capture_output=True, text=True)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def probe(name, path, mutate):
    before = sha(path)
    original = open(path, "rb").read()
    try:
        data = original.decode("utf-8")
        new = mutate(data)
        assert new != data, f"{name}: mutation was a no-op"
        open(path, "w", encoding="utf-8", newline="").write(new)
        code, out = run()
        caught = code != 0
        first = ""
        for ln in out.splitlines():
            if ln.startswith("FAIL") or ln.strip().startswith("MISSING") or ln.strip().startswith("FALSE"):
                first = ln.strip()
                break
        print(f"  {'CAUGHT ' if caught else 'MISSED '} {name:44s} exit={code} {first[:100]}")
        return caught
    finally:
        open(path, "wb").write(original)
        assert sha(path) == before, f"{name}: FAILED TO RESTORE {path}"


def rep1(data, old, new):
    assert old in data, f"anchor missing: {old[:60]}"
    return data.replace(old, new, 1)


results = {}
# (1) a single drifted duplicate: one of several occurrences of the same number
results["single drifted duplicate (0.99960)"] = probe(
    "single drifted duplicate (0.99960)", TEX,
    lambda d: d.replace("0.99960", "0.99961", 1))

# (2) a prose relation flip the presence arm cannot see
results["prose relation flip 15x -> 61x"] = probe(
    "prose relation flip 15x -> 61x", TEX,
    lambda d: rep1(d, "of $15$ times", "of $61$ times"))

# (3) a retracted phrasing reinserted
results["retracted phrase reinserted"] = probe(
    "retracted phrase reinserted", TEX,
    lambda d: rep1(d, "\\begin{abstract}", "\\begin{abstract} The identity holds to within four parts "
                                           "in a thousand. "))

# (4) broken arithmetic with honest-looking flags
def break_identity(d):
    j = json.loads(d)
    r0 = j["grids"]["32"]["rows"][0]
    r0["removed_frac"] = r0["removed_frac"] * 3.0   # leave all_identities_hold: true
    return json.dumps(j, indent=1)

results["identity broken, flag left true"] = probe(
    "identity broken, flag left true", BI, break_identity)

# (5) a cohort-size change
def change_cohort(d):
    j = json.loads(d)
    j["grids"]["32"]["n"] = 96
    return json.dumps(j, indent=1)

results["cohort 831 -> 96"] = probe("cohort 831 -> 96", BI, change_cohort)

# (6) the gate's completeness claim restored (N2 direction)
results["completeness claim restored"] = probe(
    "completeness claim restored", TEX,
    lambda d: rep1(d, "The two together reject every emitter we could construct \\emph{except} a family",
                   "The two together reject every emitter we could construct but for a family"))

# (7) the N1 defect class reappearing in the MANUSCRIPT (it walked past review once already)
results["double-backslash before percent"] = probe(
    "double-backslash before percent", TEX,
    lambda d: rep1(d, "at occupancy matched to within a fraction of a",
                   "at occupancy matched to within a fraction of a " + "\\\\" + "% of a"))

# (8) the gate-section prose drifting back to a hand count. This is the exact defect the
# arm was written for: "fourteen of the seventeen bounds" survived every other check
# because the number appears nowhere else in the manuscript.
results["gate count reverted to a hand count"] = probe(
    "gate count reverted to a hand count", TEX,
    lambda d: rep1(d, "driving thirteen of the seventeen bounds",
                   "driving fourteen of the seventeen bounds"))

# (9) the withdrawal living on in a prose document. The absence arm used to read only the
# manuscript, so a retracted comparison could sit in the claims matrix -- the document a referee
# is actually handed -- while the .tex was already correct. This is a real regression that
# happened, not a hypothetical.
CM = os.path.join(PROG, "CLAIMS_EVIDENCE_MATRIX.md")
results["retracted comparison reinserted in the claims matrix"] = probe(
    "retracted comparison reinserted in the claims matrix", CM,
    lambda d: d + "\n\nThe largest oracle value anywhere in the grid (0.611) stays below the "
                 "worst census width (0.728).\n")

# (10) the same failure mode in README.md, which is the first thing anyone reads.
RD = os.path.join(PROG, "README.md")
results["retracted ratio reinserted in the README"] = probe(
    "retracted ratio reinserted in the README", RD,
    lambda d: d + "\nPer-voxel accuracy loses exactly the removed cell fraction (ratio 0.996 "
                 "at 32-cubed, 1.000 at 48-cubed).\n")

# (11) the defect this paper is about, committed by us: stating that a measured budget agrees with
# a "closed form" when the agreement is the definition. `1/self_iou - 1` IS `inflation/100` because
# the thickened copy contains the original. We actually wrote this paragraph and shipped it for
# about an hour before catching it, so it is pinned as a probe.
results["evasion budget described as a fitted closed form"] = probe(
    "evasion budget described as a fitted closed form", TEX,
    lambda d: rep1(d, "Those rows are one quantity in two notations, not an empirical curve: a",
                   "Those numbers follow a closed form: it predicts 5.26, 8.70, 11.11 and 17.65 "
                   "percent at those four radii, and the measurement lands within 0.06 percentage "
                   "points of all four. A"))

print()
print(f"caught {sum(results.values())}/{len(results)}; all files restored")
sys.exit(0 if all(results.values()) else 1)
