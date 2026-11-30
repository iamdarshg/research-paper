"""Prove each figure-map check can fail, and that it fails for the right reason.

A check whose only observed state is green is decoration. This injects each defect class the
map is supposed to catch and reports whether the check noticed.

It works on COPIES in a temporary directory. An earlier version rewrote
`manuscript/main.tex` in place and restored it afterwards; on a tree that a second writer is
editing concurrently, a build reading the file mid-probe would compile the injected defect.
Nothing here needs write access to the manuscript, so nothing here takes it.

Run from research_programme/:  python gd/probe_figure_map.py
"""
import io
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
MS = os.path.join(PROG, "manuscript")
sys.path.insert(0, HERE)

import check_figure_map as C  # noqa: E402
import figure_coverage as FC  # noqa: E402

BS = chr(92)


def run_with(why_patch=None, tex_patch=None):
    """Run the check against a copy of the manuscript, with optional patches applied.

    `tex_patch` is one (old, new) pair or a list of them. Every pair must match, because a
    patch that silently fails to apply makes the probe test nothing while reporting MISSED --
    which is how an earlier version of probe 7 passed a check it never exercised.

    Returns (exit_code, stdout).
    """
    orig_why = dict(FC.WHY)
    tmp = tempfile.mkdtemp(prefix="figmap_")
    tex_copy = os.path.join(tmp, "main.tex")
    try:
        tex = io.open(os.path.join(MS, "main.tex"), encoding="utf-8").read()
        pairs = []
        if tex_patch is not None:
            pairs = list(tex_patch) if isinstance(tex_patch, list) else [tex_patch]
        for old, new in pairs:
            if tex.count(old) != 1:
                raise AssertionError("probe anchor appears %d times, need exactly 1: %r"
                                     % (tex.count(old), old))
            tex = tex.replace(old, new, 1)
        # Always write the copy: a probe that patches only WHY (no source change) still needs
        # a readable path, and a missing write would make the check read a stale file.
        io.open(tex_copy, "w", encoding="utf-8").write(tex)
        if why_patch:
            FC.WHY.update(why_patch)
        old_stdout = sys.stdout
        buf = io.StringIO()
        try:
            sys.stdout = buf
            code = C.main(tex_path=tex_copy,
                          pdf_path=os.path.join(MS, "main.pdf"))
        finally:
            sys.stdout = old_stdout
        return code, buf.getvalue()
    finally:
        FC.WHY.clear()
        FC.WHY.update(orig_why)
        shutil.rmtree(tmp, ignore_errors=True)


def report(name, code, out, want_fragment):
    ok = code != 0 and any(w in out for w in want_fragment)
    print("%-4s %-56s %s" % ("CAUGHT" if ok else "MISSED", name,
                             "" if ok else "(exit %d; none of %r in output)"
                             % (code, want_fragment)))
    if not ok and os.environ.get("FIGMAP_VERBOSE"):
        print(out)
    return ok


def main() -> int:
    tex = io.open(os.path.join(MS, "main.tex"), encoding="utf-8").read()
    results = []

    # 1. A reason that cites a label the manuscript does not define.
    code, out = run_with(why_patch={"fig_capacity": "superseded by tab:does_not_exist"})
    results.append(report("cites an undefined label", code, out, ["does not define"]))

    # 2. A reason that cites a section the manuscript does not define.
    code, out = run_with(why_patch={"fig_capacity": "superseded by Section 99.4"})
    results.append(report("cites an undefined section", code, out, ["which exists"]))

    # 3. A reason that cites a real section for a subject that is not in it.
    code, out = run_with(why_patch={
        "fig_capacity": "superseded by the capacity grid in Section 2 about xylography"})
    results.append(report("cites a real section for an absent subject", code, out,
                          ["is in that section"]))

    # 4. A reason citing a real label of the WRONG KIND (a figure label for a table claim).
    #    The label must be written as 'fig:mechanism'. An earlier probe wrote 'fig_mechanism'
    #    with no colon, the label regex found nothing, and the probe reported MISSED -- the
    #    check was right and the probe was testing nothing.
    code, out = run_with(why_patch={"fig_capacity": "superseded by fig:mechanism"})
    results.append(report("cites a figure label as a table", code, out,
                          ["table label", "resolves", "printed as"]))

    # 5. A label that exists in source but whose caption cannot be matched in the PDF --
    #    simulated by renaming the label so the source caption is orphaned.
    code, out = run_with(tex_patch=(BS + "label{tab:capacity}", BS + "label{tab:capacityX}"))
    results.append(report("a table label no longer resolves", code, out, ["does not define"]))

    # 6. A figure the map calls IN USE that the document never numbers.
    code, out = run_with(why_patch={"fig_new_unused": "IN USE - Figure 9"})
    results.append(report("an in-use figure is not numbered", code, out,
                          ["figures are in use"]))

    # 7. A caption's SUBJECT is replaced in the source but not in the compiled PDF, so the
    #    source caption no longer describes the printed float. Three earlier versions of this
    #    probe tested nothing and reported MISSED:
    #      (a) it patched a caption whose figure is marked IN USE, which the check skips;
    #      (b) it reworded the caption, which still shared 16 of 27 content words (0.593,
    #          above the 0.5 bar) and correctly still resolved;
    #      (c) it patched an \input-ed table whose caption is not in main.tex at all.
    #    It now patches tab:matched, which fig_oracle_gap's reason cites, with a caption about
    #    an unrelated subject.
    code, out = run_with(tex_patch=(
        BS + "caption{Matched-occupancy control. The threshold is chosen per arm so that "
             "occupancy\n  equals the corpus value $0.0300$; connectivity is then read off "
             "at that threshold. This\n  removes the confound that a lower threshold simply "
             "fills the box. Corpus $=1.000$.}",
        BS + "caption{Xylographic registration of the hull's binder humidity against a "
             "slurry\n  viscosity proxy, per kiln. Nothing here concerns occupancy, "
             "thresholds or\n  connectivity; the measurements are of drying lumber.}"))
    results.append(report("a caption's subject stops matching the PDF", code, out,
                          ["resolves", "printed as"]))

    print()
    n_ok = sum(1 for r in results if r)
    print("caught %d/%d" % (n_ok, len(results)))

    after = io.open(os.path.join(MS, "main.tex"), encoding="utf-8").read()
    if after != tex:
        print("FAIL the manuscript changed; this probe must not write to it")
        return 1
    print("manuscript untouched")
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
