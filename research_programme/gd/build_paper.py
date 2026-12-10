"""Deterministic manuscript build: regenerate tables/figures from recorded data, stage
beside main.tex, compile with a LaTeX engine resolved from PATH. No inference required; safe
to re-run at any time.

Usage: python gd/build_paper.py
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def latex_engine():
    """The LaTeX engine to compile with, resolved from PATH.

    This was a hard-coded `Path(r"D:\\tmp\\tectonic\\tectonic.exe")`, which meant the documented
    build command could not run on any machine but the one it was written on. A reproducibility
    package that only builds on its author's laptop is not a reproducibility package.
    Tectonic is preferred because it fetches packages on demand and needs one pass.
    """
    # A real TeX distribution beats a store-aliased stub: the WindowsApps tectonic alias
    # resolves on PATH but the rebuilt PDF carried 'Section ??', so its cross-references
    # were never resolved. Try an installed distribution first.
    if TINYTEX.exists():
        return str(TINYTEX)
    for name in ("tectonic", "pdflatex", "xelatex", "lualatex"):
        found = shutil.which(name)
        if found:
            return found
    # Last resort: this host keeps tectonic outside PATH. Kept as a fallback rather than the
    # primary so a reader on any other machine still builds, which is the point of resolving.
    local = Path.home() / "tectonic" / "tectonic.exe"
    for cand in (Path(r"D:\tmp\tectonic\tectonic.exe"), local):
        if cand.exists():
            return str(cand)
    return None

# A WindowsApps alias can resolve on PATH while behaving as a stub. Prefer a real TeX
# distribution's pdflatex when one is installed but not on PATH.
TINYTEX = Path(r"C:\ProgramData\TinyTeX\bin\windows\pdflatex.exe")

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
    gens = ["tab_capacity.py", "tab_res48.py", "tab_repair.py"]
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
    for g in ["topo_figures.py", "fig_blindness2.py", "fig_res48.py", "figures.py",
              "fig_mechanism.py", "fig_voxels3d.py"]:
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
         "sec_mechanism_fig.py", "sec_gates.py", "sec_g1_cluster.py", "sec_new.py",
         "sec_repro.py"]:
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
    #
    # TWO verifiers, because they answer different questions and each can fail alone:
    #
    #   patch_guard.py            is the FILE structurally intact: no control bytes, no tabs,
    #                             no bare command words, braces balanced, dollars even? This
    #                             catches escape corruption, which both number verifiers are
    #                             blind to by construction -- they strip whitespace and $ and
    #                             look for numbers, so a paragraph reading "among\textbf{mean}"
    #                             passes both while the PDF prints a tab and the word "extbf".
    #
    #   verify_numbers_strict.py  is each curated number PRESENT, and is it a standalone
    #                             number rather than a substring of a longer one?
    #   verify_numbers.py         do the sentences that quote those numbers still SAY what
    #                             the artefacts record? (25 semantic predicates: the two
    #                             variance decompositions, the base of a gain, the retraction
    #                             of a crossing, the coverage claim, the duplicated-value
    #                             counts, the retracted phrasings, the measured amplification
    #                             triple, ...)
    #
    # Only the first used to run here, and that was a silent hole. A generator rewrite
    # deleted the abstract's "$0.576$ base" and the G7 section's disclosure paragraph in
    # one session; the build reported OK both times because a presence check cannot see a
    # sentence that is gone. They were caught only by running the second verifier by hand.
    for verifier, what in (("patch_guard.py", "PATCH GUARD FAILED"),
                           ("verify_numbers_strict.py", "NUMBER PRESENCE CHECK FAILED"),
                           ("verify_numbers.py", "SEMANTIC CHECK FAILED")):
        r = run([sys.executable, str(ROOT / "gd" / verifier)])
        tail = (r.stdout or "").strip().splitlines()
        print("%s: %s" % (verifier, tail[-1] if tail else (r.stderr or "")[-600:]))
        if r.returncode != 0:
            # Print the whole failure block, not just its last line: the last line of a
            # failing verifier is the summary, and the summary alone does not say which
            # predicate broke or what the artefact held.
            for ln in tail[:-1]:
                if ln.startswith("FAIL") or ln.strip().startswith("FALSE") or ln.strip().startswith("MISSING"):
                    print("   ", ln.strip()[:200])
            print("%s - fix the paper or the artefact before compiling" % what)
            return 1

    # 4. Compile. BOTH documents: the supplement is generated from the same artefacts, so
    # compiling only main.tex let supplementary.pdf fall hours behind its own .tex with
    # nothing failing. A stale deliverable that no check compares against its source is the
    # same defect class as a hand-typed count.
    #
    # The engine is resolved, not hard-coded. It was `Path(r"D:\tmp\tectonic\tectonic.exe")`,
    # which meant the documented build could not run on any machine but this one -- a
    # reproducibility defect in a file whose whole job is reproducibility.
    engine = latex_engine()
    if engine is None:
        print("ERROR no LaTeX engine found: put `tectonic` or `pdflatex` on PATH")
        return 1
    print(f"engine: {engine}")
    for doc in ("main.tex", "supplementary.tex"):
        cmd = ([engine, "--keep-logs", "-o", "manuscript", str(ms / doc)]
               if os.path.basename(engine).startswith("tectonic")
               else [engine, "-interaction=nonstopmode", "-output-directory=manuscript",
                     str(ms / doc)])
        if not os.path.basename(engine).startswith("tectonic"):
            # pdflatex needs two passes to resolve refs/toc, and runs from the manuscript dir
            # so that figs/ and tables/ resolve without -output-directory games.
            for _ in range(2):
                r = run(cmd, cwd=str(ms))
        else:
            r = run(cmd)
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

    # 4b. Keep the README's headline counts current. This is a build step and not a manual
    # sync because the page count changes whenever a paragraph grows: during one session the
    # PDF went 49 -> 50 pages while an unrelated fix was being made, and the README was stale
    # again within a single build. A number that must change whenever anything changes belongs
    # in the build. The audit still checks it independently, which is what makes the check
    # meaningful rather than self-certifying.
    r = run([sys.executable, str(ROOT / "gd" / "sync_readme_counts.py")])
    tail = (r.stdout or r.stderr).strip()
    print(tail.splitlines()[-1] if tail else "sync_readme_counts produced no output")
    if r.returncode != 0:
        print(tail)
        print("README SYNC FAILED - the README's counts could not be brought up to date")
        return 1

    # 4c. The README also restates the manuscript's coverage figures (distinct decimal tokens,
    # how many the pins cover, and the same two numbers counting prose alone). Those were typed
    # by hand and had drifted to 603/94/376/25.0% while the manuscript said 655/102/436/23.4%.
    # Rather than transcribe either string into the other, this reads the four numbers back out
    # of the coverage paragraph that sec_repro.py emitted and writes them into the README, so a
    # single measurement owns both documents. It fails closed if either sentence has moved.
    r = run([sys.executable, str(ROOT / "gd" / "sync_readme_coverage.py")])
    tail = (r.stdout or r.stderr).strip()
    print(tail.splitlines()[-1] if tail else "sync_readme_coverage produced no output")
    if r.returncode != 0:
        print(tail)
        print("README COVERAGE SYNC FAILED - the README and the manuscript report different "
              "pin-coverage figures")
        return 1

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

    # 7. state.json is measured from the artefacts (PDF bytes, pytest, the verifier), so it is
    # correct only if it is written AFTER the PDF it describes exists. It was not in the build
    # at all: the PDF grew from 883959 to 895136 bytes during one build and state.json still
    # said the old size, which gd/audit_deliverables.py reports as INCONSISTENT and which the
    # deliverable-audit test then fails on. A number that must change whenever anything changes
    # belongs in the build for the same reason the README counts do.
    r = run([sys.executable, str(ROOT / "gd" / "update_state2.py")])
    tail = (r.stdout or r.stderr).strip()
    print(tail.splitlines()[-1] if tail else "update_state2 produced no output")
    if r.returncode != 0:
        print(tail)
        print("STATE FAILED - state.json could not be brought up to the artefacts")
        return 1

    # 8. And prove it, rather than trusting the script that just wrote it: the audit measures
    # every count independently. Running it here means a build can no longer return success
    # while leaving the shipped tree internally inconsistent.
    r = run([sys.executable, str(ROOT / "gd" / "audit_deliverables.py")])
    tail = (r.stdout or r.stderr).strip()
    last = tail.splitlines()[-1] if tail else "audit_deliverables produced no output"
    print(last)
    if r.returncode != 0:
        print(tail)
        print("DELIVERABLE AUDIT FAILED - the tree is internally inconsistent after the build")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())