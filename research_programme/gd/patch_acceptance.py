"""Surgically update gd/make_acceptance.py for the gate audits.

Adds loaders for the four gate artefacts, the asserted conditions the new
classification rests on, a gate section in the document, and corrects the counts
(129 tests, 38 pages). Edits are anchored and each must match exactly once.
"""
import io
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
P = os.path.join(PROG, "gd", "make_acceptance.py")


def once(src, old, new, label=""):
    n = src.count(old)
    assert n == 1, f"{label or old[:40]}: expected 1 match, got {n}"
    return src.replace(old, new, 1)


def main():
    src = io.open(P, encoding="utf-8").read()

    # 1. Loaders + assertions for the gate artefacts.
    src = once(
        src,
        '    assert gs["structure_floor_is_usable"] is False\n',
        '    assert gs["structure_floor_is_usable"] is False\n'
        '\n'
        '    # Gate audits (Section 7). Asserted, not trusted: if any of these\n'
        '    # stops holding the classification sentence below becomes false.\n'
        '    gg1 = json.load(open(os.path.join(DATA, "gate_g1.json")))\n'
        '    gcal = json.load(open(os.path.join(DATA, "gate_g1_calibrated.json")))\n'
        '    gjoint = json.load(open(os.path.join(DATA, "gate_g1_joint.json")))\n'
        '    gdis = json.load(open(os.path.join(DATA, "gate_g1_discriminative.json")))\n'
        '    gref = json.load(open(os.path.join(DATA, "gate_g7_reference.json")))\n'
        '    gbias = json.load(open(os.path.join(DATA, "gate_g7_bias.json")))\n'
        '    gcorpus = [r for r in gg1["rows"] if r["tag"].startswith("corpus")][0]\n'
        '    assert gcorpus["n"] == 300 and gcorpus["pass_frac"] < 0.5\n'
        '    assert gdis["admitted_checks"] == ["largest_component_fraction"]\n'
        '    assert len(gdis["admitted_checks"]) == 1\n'
        '    assert gdis["gate"]["heldout_corpus_pass_frac"] == 1.0\n'
        '    assert gref["n_within_gate"] == 2 and gref["n_matched"] == 8\n'
        '    assert gref["reference_spread"]["worst_abs_relative_change"] > gref["gate_tolerance"]\n'
        '    assert gbias["ratio_model"]["slope_per_mach"] < 0\n',
        "gate loaders",
    )

    # 2. Classification paragraph: add the gate result as further grounds for C,
    #    and say plainly that the gates were audited rather than passed.
    old_class = (
        'A paper whose two headline empirical claims each lost their strongest form, and whose '
        'proposed\nremedy was itself withdrawn, is not a B. It is a C with an unusually '
        'well-documented correction\nrecord — which is what the paper now is, on purpose.\n'
    )
    # NOTE: new_class must be a PLAIN string. The braces below are interpolation
    # expressions meant to be evaluated when the TARGET file runs, so they have to
    # survive this script as literal text -- an f-string here would evaluate them
    # now and fail on undefined names.
    new_class = (
        'A paper whose two headline empirical claims each lost their strongest form, and whose '
        'proposed\nremedy was itself withdrawn, is not a B. It is a C with an unusually '
        'well-documented correction\nrecord — which is what the paper now is, on purpose.\n'
        '\n'
        '## The two gates the mandate asked for, and what auditing them produced\n'
        '\n'
        'The instruction was to meet the geometric-validity gate and the sonicFoam gate. Neither '
        'could be\n*passed*, and the reason in both cases is a fact about the instrument rather '
        'than about the\ngenerator. We audited both and report the audit.\n'
        '\n'
        '**Geometric validity.** The shipped screen passes {100*gcorpus["pass_frac"]:.1f}% of '
        'held-out real\naircraft, so a generated sample failing it was never evidence of a '
        'defect. Recalibrated on the\ntraining split it passes '
        '{100*gcal["corpus"]["val_heldout_pass_frac"]:.1f}%. Required to both accept real '
        'aircraft and\nseparate generated ones, exactly **one of seventeen** checks survives: '
        '`{gdis["admitted_checks"][0]}`,\naccepting '
        '{100*gdis["per_check"]["largest_component_fraction"]["corpus_accept_calibrated"]:.1f}% '
        'of real aircraft and leaving a\n'
        '{100*gdis["per_check"]["largest_component_fraction"]["discrimination"]:.1f}-point '
        'margin over the best arm. Ten of the other\nsixteen checks are passed by generated '
        'samples MORE often than by real aircraft. This is the\npaper\'s thesis arriving from a '
        'direction we did not construct.\n'
        '\n'
        '**sonicFoam.** The 5% agreement gate is unevaluable on the shipped data because the '
        'reference is\nnot grid-converged: it disagrees with itself by '
        '{100*gref["reference_spread"]["best_abs_relative_change"]:.0f}–'
        '{100*gref["reference_spread"]["worst_abs_relative_change"]:.0f}% between the two grids '
        'it was run on, against a 5%\ntolerance. {gref["n_within_gate"]} of '
        '{gref["n_matched"]} matched-grid rows pass, which is a statement about grid\nchoice. '
        'Four numerical explanations for the disagreement were tested and refuted — transit\n'
        'count, Reynolds mismatch, LBM grid convergence, and the training-drag substitution. '
        'What survives\nis a smooth monotone multiplicative bias in Mach (ratio '
        '{gbias["rows"][0]["ratio"][str(gbias["grids"][0])]:.2f} at M=0.05 falling to\n'
        '{gbias["rows"][-1]["ratio"][str(gbias["grids"][0])]:.2f} at M=0.30) that is nearly '
        'grid-independent: it changes\n'
        '{100*gbias["grid_independence"]["mean_abs_ratio_change_between_grids"]:.1f}% across '
        'refinement while each solver changes\n'
        '{100*gbias["grid_independence"]["mean_abs_solver_change_between_grids"]:.1f}% on its '
        'own.\n'
        '\n'
        'Both gates are therefore **not met, and not passed** — they are audited, and in each '
        'case the\naudit explains why the gate could not have been met by any generator '
        'evaluated against that\nreference. That is a negative result about the instruments, '
        'which is the same kind of result this\npaper reports elsewhere.\n'
    )
    src = once(src, old_class, new_class, "classification section")

    # 3. Test count and page count.
    src = once(src, "**Tests green** — 104 passed, runnable from the repository root.",
               "**Tests green** — 129 passed, runnable from the repository root.")
    src = once(src, "- **Manuscript compiles** — 34 pages, clean, only hbox warnings.",
               "- **Manuscript compiles** — 38 pages, clean, only hbox warnings.")
    src = once(src, "**Manuscript.** `research_programme/manuscript/main.pdf`, 34 pages, compiles clean.",
               "**Manuscript.** `research_programme/manuscript/main.pdf`, 38 pages, compiles clean.")
    src = once(src, "| F20 | minor | Suite is 81 tests, not 71; fails to collect from repo root | **Fixed.** 104 tests;",
               "| F20 | minor | Suite is 81 tests, not 71; fails to collect from repo root | **Fixed.** 129 tests;")

    # 4. A limitations entry for the gates, since a C must state what it did not do.
    old_lim = (
        '5. **Two resolutions, not three.** Training at 96³ is a compute limit, not a logical one.\n'
    )
    new_lim = (
        '5. **Two resolutions, not three.** Training at 96³ is a compute limit, not a logical one.\n'
        '6. **The CFD gate is closed as unevaluable, not as passed.** No grid-converged sonicFoam\n'
        '   reference exists on this host (OpenFOAM has no runnable WSL distribution here), so the\n'
        '   multiplicative bias we characterise has not been shown to vanish at a resolved\n'
        '   reference. The claim is about the gate\'s evaluability, not about solver agreement.\n'
        '7. **The validity audit covers one screen on one corpus.** The finding that it collapses to\n'
        '   a component count is measured at $32^3$ on 300 held-out aircraft with thresholds we\n'
        '   did not choose; a screen tuned for a different corpus could discriminate where this\n'
        '   one does not, and we say so in C21 rather than claiming the other sixteen checks are\n'
        '   useless in general.\n'
    )
    src = once(src, old_lim, new_lim, "limitations")

    io.open(P, "w", encoding="utf-8", newline="").write(src)
    print(f"updated {P}; {len(src)} bytes")


if __name__ == "__main__":
    main()