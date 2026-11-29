"""Deterministic manuscript build: regenerate tables/figures from recorded data, stage
beside main.tex, compile with tectonic. No inference required; safe to re-run at any time.

Usage: python gd/build_paper.py
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TECTONIC = Path(r"D:\tmp\tectonic\tectonic.exe")

# Reproducible output. Matplotlib and tectonic both stamp wall-clock creation dates into the
# PDFs they write, so two builds of identical data differ byte-for-byte and every rebuild
# shows up as a dirty tree. Pinning SOURCE_DATE_EPOCH makes the build a pure function of the
# recorded artefacts, which is what "reproducible" has to mean for a committed PDF.
SOURCE_DATE_EPOCH = "1735689600"  # 2025-01-01T00:00:00Z, arbitrary but fixed


def run(cmd, **kw):
    print("$", " ".join(str(c) for c in cmd))
    env = dict(os.environ)
    env["SOURCE_DATE_EPOCH"] = SOURCE_DATE_EPOCH
    env.update(kw.pop("env", {}) or {})
    return subprocess.run(cmd, cwd=kw.pop("cwd", ROOT), capture_output=True, text=True,
                          env=env, **kw)


def main():
    # 0. Recompute the descriptor-suite comparison.  It is a pure function of the
    #    recorded populations and the source, so it is cheap and must precede the prose
    #    regenerator that quotes it.
    p = ROOT / "gd" / "desc_topo.py"
    if p.exists():
        r = run([sys.executable, str(p)])
        print(f"desc_topo: rc={r.returncode} {r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""}")
        if r.returncode != 0:
            print(r.stderr[-2000:])
            return 1

    # 1. Regenerate every table that has a generator.
    gens = ["tab_capacity.py", "tab_res48.py"]
    for g in gens:
        p = ROOT / "gd" / g
        if not p.exists():
            print(f"SKIP {g} (absent)")
            continue
        r = run([sys.executable, str(p)])
        if r.returncode != 0:
            print(f"FAILED {g}:\n{r.stderr[-2000:]}")
            return 1

    # 2. Regenerate figures/tables from JSON only.
    for g in ["topo_figures.py", "fig_blindness2.py", "fig_res48.py", "figures.py", "fig_mechanism.py"]:
        p = ROOT / "gd" / g
        if not p.exists():
            continue
        r = run([sys.executable, str(p)])
        print(f"figures {g}: rc={r.returncode}")
        if r.returncode != 0:
            print(r.stderr[-2000:])

    # 2b. Regenerate prose sections whose numbers must track the artefacts.
    #     ORDER MATTERS: sec_res48.py rewrites everything from "The dissociation
    #     replicates" up to "\section{Discussion}", which is the range later
    #     subsections live in, so any section inserted into that range must be
    #     regenerated AFTER it or it is silently clobbered. sec_gates.py goes last
    #     for that reason.
    for g in ["sec_res48.py", "sec_blind_res.py", "sec_desc_topo.py", "sec_mechanism.py",
         "sec_mechanism_fig.py", "sec_gates.py"]:
        p = ROOT / "gd" / g
        if not p.exists():
            continue
        r = run([sys.executable, str(p)])
        print(f"section {g}: rc={r.returncode} {r.stdout.strip()}")
        if r.returncode != 0:
            print(r.stderr[-2000:])
            return 1

    # 3. Stage beside main.tex so relative paths resolve.
    ms = ROOT / "manuscript"
    for sub, pat in (("figs", "*.pdf"), ("tables", "*.tex")):
        (ms / sub).mkdir(exist_ok=True)
        for f in (ROOT / sub).glob(pat):
            shutil.copy2(f, ms / sub / f.name)

    # 3b. Cross-check every number the prose reports against the artefact it rests on.
    r = run([sys.executable, str(ROOT / "gd" / "verify_numbers_strict.py")])
    print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-800:])
    if r.returncode != 0:
        print("NUMBER CHECK FAILED - fix the paper or the artefact before compiling")
        return 1

    # 4. Compile.
    if not TECTONIC.exists():
        print(f"ERROR tectonic missing at {TECTONIC}")
        return 1
    r = run([str(TECTONIC), "--keep-logs", "-o", "manuscript", "manuscript/main.tex"])
    errs = [ln for ln in (r.stdout + r.stderr).splitlines()
            if ln.startswith("error:") or "Overfull" in ln or "Underfull" in ln]
    print("\n".join(errs[:40]))
    pdf = ms / "main.pdf"
    if pdf.exists():
        print(f"\nOK main.pdf {pdf.stat().st_size} bytes")
        return 0
    print("FAILED: no PDF produced")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())