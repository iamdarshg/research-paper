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

    # 4. Compile. BOTH documents: the supplement is generated from the same artefacts, so
    # compiling only main.tex let supplementary.pdf fall hours behind its own .tex with
    # nothing failing. A stale deliverable that no check compares against its source is the
    # same defect class as a hand-typed count.
    if not TECTONIC.exists():
        print(f"ERROR tectonic missing at {TECTONIC}")
        return 1
    for doc in ("main.tex", "supplementary.tex"):
        r = run([str(TECTONIC), "--keep-logs", "-o", "manuscript",
                 str(ms / doc)])
        errs = [ln for ln in (r.stdout + r.stderr).splitlines()
                if ln.startswith("error:") or "Overfull" in ln or "Underfull" in ln]
        print("\n".join(errs[:40]))
        out = ms / doc.replace(".tex", ".pdf")
        if not out.exists():
            print(f"FAILED: no PDF produced for {doc}")
            return 1
        print(f"OK {out.name} {out.stat().st_size} bytes")

    # The supplement must be newer than the sources it is generated from, or it is showing a
    # reader numbers the manuscript has already replaced.
    sup_tex = ms / "supplementary.tex"
    sup_pdf = ms / "supplementary.pdf"
    assert sup_pdf.stat().st_mtime >= sup_tex.stat().st_mtime - 1.0, (
        "supplementary.pdf is older than supplementary.tex; the compile did not take")

    # 5. Sweep the compiled deliverables for the defect classes this programme has actually
    # hit: leaked sentinels, unsubstituted placeholders, duplicated paragraphs, lost
    # subjects, retracted phrasings that survived one copy of the rewrite, and figure/table
    # numbering gaps. Every one of those reached a committed PDF at least once, which is why
    # this runs on the output rather than on the source.
    r = run([sys.executable, str(ROOT / "gd" / "sweep_pdfs.py")])
    tail = (r.stdout or r.stderr).strip()
    print(tail.splitlines()[-1] if tail else "sweep produced no output")
    if r.returncode != 0:
        print(tail)
        print("RELEASE SWEEP FAILED - the compiled PDF carries a defect, not just the source")
        return 1

    # 6. Every staged figure that the manuscript does not use must have a recorded reason,
    # and every reason must be borne out by the compiled text. Nine of fourteen figures are
    # orphans; the census and the oracle gap became tables, and five belong to retired
    # claims. An unexplained orphan is a picture a reproducing reader would build and the
    # paper would not use.
    for script in ("figure_coverage.py", "check_figure_map.py"):
        r = run([sys.executable, str(ROOT / "gd" / script)])
        tail = (r.stdout or r.stderr).strip()
        print(tail.splitlines()[-1] if tail else "%s produced no output" % script)
        if r.returncode != 0:
            print(tail)
            print("FIGURE MAP FAILED - run gd/figure_coverage.py and check the reasons")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())