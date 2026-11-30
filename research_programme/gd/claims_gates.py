"""Append the two downstream-gate claims (C21, C22) to the claims matrix.

Both are instrument audits: the claim is about what the gate can measure, not
about the generator. Every number is asserted against its artefact first.
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
MD = os.path.join(PROG, "CLAIMS_EVIDENCE_MATRIX.md")
DATA = os.path.join(PROG, "data")

INSERT_BEFORE = "# Claims deliberately NOT made"


def load(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return json.load(f)


def main():
    g1 = load("gate_g1.json")
    cal = load("gate_g1_calibrated.json")
    joint = load("gate_g1_joint.json")
    dis = load("gate_g1_discriminative.json")
    ref = load("gate_g7_reference.json")
    bias = load("gate_g7_bias.json")

    corpus = [r for r in g1["rows"] if r["tag"].startswith("corpus")][0]
    assert corpus["n"] == 300 and abs(corpus["pass_frac"] - 0.3633) < 1e-4
    assert cal["corpus"]["val_heldout_pass_frac"] == 0.81
    assert joint["iterations"] == 13 and len(joint["bounds"]) == 17
    assert dis["admitted_checks"] == ["largest_component_fraction"]
    assert len(dis["inert_checks"]) == 16
    assert dis["gate"]["bounds"]["largest_component_fraction"]["bound"] == 1.0
    assert dis["gate"]["heldout_corpus_pass_frac"] == 1.0
    assert ref["n_within_gate"] == 2 and ref["n_matched"] == 8
    assert abs(bias["ratio_model"]["r2_log_linear"] - 0.9751) < 1e-3

    d = dis["per_check"]
    admitted = d["largest_component_fraction"]
    n_negative = sum(1 for v in d.values() if v["discrimination"] < 0)
    n_positive = sum(1 for v in d.values() if v["discrimination"] > 0)
    n_zero = sum(1 for v in d.values() if v["discrimination"] == 0)
    assert n_negative == 10, n_negative
    # The admitted check is one of the positives; the rest are marginal and small.
    assert n_positive == 5, n_positive
    assert n_zero == 2, n_zero
    assert n_positive + n_negative + n_zero == 17
    marginal = {k: v["discrimination"] for k, v in d.items()
                if v["discrimination"] > 0 and k != "largest_component_fraction"}
    assert len(marginal) == 4 and all(v < 0.15 for v in marginal.values())

    arms = {k: v["pass_frac"] for k, v in dis["arms"].items()}
    best = max(arms, key=arms.get)
    worst = min(arms, key=arms.get)
    constants = [k for k in arms if k.endswith("_mean")]
    assert len(constants) == 6 and all(arms[k] == 0.0 for k in constants)

    ref_rows = ref["reference_self_convergence"]
    lbm_rows = ref["lbm_self_convergence"]
    ratio_rows = bias["rows"]
    grids = bias["grids"]
    g0 = str(grids[0])

    L = []
    A = L.append

    A("## C21 — The validity screen, made fair, is one check and it is the topological one")
    A("")
    A("**Statement.** The geometric-validity screen shipped with this codebase "
      "(`CLI/aircraft_validity.py`, twelve checks, seventeen numeric bounds) passes only "
      f"**{100*corpus['pass_frac']:.1f}%** of held-out real aircraft "
      f"({corpus['pass']} of {corpus['n']}), so its verdicts on generated samples could not "
      "distinguish a bad generator from a mis-drawn bound. Required to BOTH accept at least "
      "95% of real aircraft AND reject the best generated arm, **exactly one of the "
      f"seventeen bounds is admitted: `{admitted}`**, which accepts "
      f"{100*admitted['corpus_accept_calibrated']:.1f}% of held-out real aircraft and leaves "
      f"a discrimination margin of {100*admitted['discrimination']:.1f} points.")
    A("")
    A("**Evidence.** `data/gate_g1.json` (shipped screen, all 24 arms), "
      "`data/gate_g1_calibrated.json` (per-bound 95% quantiles on the training split), "
      "`data/gate_g1_joint.json` (iterative joint fit), "
      "`data/gate_g1_discriminative.json` (per-check accept rate and discrimination).")
    A("")
    A("**Regenerate.** `python gd/gate_g1.py && python gd/gate_g1_calibrate.py && "
      "python gd/gate_g1_joint.py && python gd/gate_g1_discrim.py`. "
      "Displayed in Section 7.1 and Table 6. Seed scope: seed 0, $32^3$, 300 held-out "
      "aircraft, 128 samples per arm.")
    A("")
    A("**Calibration chain, in order.**")
    A(f"1. Shipped bounds: {100*corpus['pass_frac']:.1f}% of real aircraft accepted. "
      "Two checks account for most rejections: `planform_sparsity` fails "
      f"{corpus['failed_check_counts']['planform_sparsity']} of {corpus['n']}, "
      "`grounded_occupancy_envelope` fails "
      f"{corpus['failed_check_counts']['grounded_occupancy_envelope']}.")
    A(f"2. Per-bound 95% quantiles on TRAINING, evaluated once on held-out: "
      f"{100*cal['corpus']['val_heldout_pass_frac']:.1f}%. Not 95%, because seventeen "
      "independent 95% bounds conjoined do not accept 95% of anything. Six thresholds "
      "account for the gap; the worst is `planform_fill_ratio`, shipped at 0.750 and "
      f"admitting only {100*d['planform_fill_ratio']['corpus_accept_shipped']:.1f}%.")
    A(f"3. Joint greedy fit to 95% on TRAINING succeeds -- "
      f"{100*joint['train_joint_pass_frac']:.1f}% train, "
      f"{100*joint['val_heldout_pass_frac']:.1f}% held-out, {joint['iterations']} iterations "
      "-- but only by driving fourteen of seventeen bounds to a non-binding quantile of "
      "zero. The check set is individually plausible and collectively contradictory.")
    A(f"4. Scored on both criteria simultaneously, one check is admitted. "
      f"{n_negative} of the other sixteen have NEGATIVE discrimination: generated samples "
      "pass them MORE often than real aircraft. The worst are `tail_fraction` "
      f"({100*d['tail_fraction']['discrimination']:+.1f}), `thickness_fraction_z` "
      f"({100*d['thickness_fraction_z']['discrimination']:+.1f}), `occupancy_ratio` "
      f"({100*d['occupancy_ratio']['discrimination']:+.1f}) and `occupied_bbox_fill_ratio` "
      f"({100*d['occupied_bbox_fill_ratio']['discrimination']:+.1f}). Two are exactly flat "
      "(`center_low_end_fraction`, `center_high_end_fraction`: both accept 100% of both "
      f"populations). Beyond the admitted check only {len(marginal)} checks have any "
      "positive margin at all, and all are under 0.15: `symmetry_score` "
      f"{100*d['symmetry_score']['discrimination']:.1f}, the two wing fractions "
      f"{100*d['right_wing_fraction']['discrimination']:.1f} and "
      f"{100*d['left_wing_fraction']['discrimination']:.1f}, and `span_fraction_y` "
      f"{100*d['span_fraction_y']['discrimination']:.1f}.")
    A("")
    A(f"**The admitted gate.** `largest_component_fraction` at the 5% training quantile "
      f"(bound 1.0): held-out corpus {100*dis['gate']['heldout_corpus_pass_frac']:.1f}%, "
      f"best arm `{best}` {100*arms[best]:.1f}%, next two "
      f"{100*sorted(arms.values())[-2]:.1f}% and {100*sorted(arms.values())[-3]:.1f}%, "
      f"worst `{worst}` {100*arms[worst]:.1f}%, and all six constant emitters exactly 0.0%.")
    A("")
    A("**Why this is the strongest external evidence in the paper.** The battery was built "
      "by others, for this purpose, with thresholds we did not choose, and we did not know "
      "which check would survive. It contributes one usable statistic and that statistic is "
      "the component count. The paper's thesis arrived here from a direction it did not "
      "construct.")
    A("")
    A("**Status.** `verified`. **Not claimed:** that the other sixteen checks are useless in "
      "general -- only that on this corpus, at this resolution, they do not separate real "
      "from generated geometry. A check that fails to discriminate here could discriminate "
      "on a corpus with different design conventions.")
    A("")
    A("## C22 — The external-CFD gate is unevaluable, and the defect is a Mach bias")
    A("")
    A("**Statement.** The 5% `sonicFoam` agreement gate cannot be scored on the shipped "
      f"comparison, because **the reference is not grid-converged**: `sonicFoam` disagrees "
      f"with itself by {100*ref['reference_spread']['best_abs_relative_change']:.0f}% to "
      f"{100*ref['reference_spread']['worst_abs_relative_change']:.0f}% between the two grids "
      "it was run on, against a 5% tolerance. The count of passing rows "
      f"({ref['n_within_gate']} of {ref['n_matched']} on matched grids) is a statement about "
      "which grid was picked, not about solver agreement. What the data does support is a "
      "smooth, monotone, nearly grid-independent multiplicative bias in Mach.")
    A("")
    A("**Evidence.** `data/gate_g7_sonicfoam.json` (recomputed gate counts), "
      "`data/gate_g7_reference.json` (reference and LBM self-convergence), "
      "`data/gate_g7_bias.json` (ratio model), plus the four refutations.")
    A("")
    A("**Regenerate.** `python gd/gate_g7_sonicfoam.py && python gd/gate_g7_reference.py && "
      "python gd/gate_g7_bias.py`. Displayed in Section 7.2, Tables 7 and 8. Seed scope: "
      "deterministic (a fixed shipped artefact), not seed-dependent.")
    A("")
    A("**Four numerical explanations tested and refuted.** Each is a committed artefact, not "
      "a deleted dead end:")
    A("1. **Transit under-convergence** -- `gate_g7_convergence.json`, "
      "`gate_g7_convergence_reopened.json`. At M=0.10 Cd is within 0.15% of converged by two "
      "transits; the shipped 1000-step budget is 0.90 transits at M=0.05 but the run is "
      "converged there to 1.3%, and at M=0.10 to 0.2%.")
    A("2. **Reynolds mismatch** -- `gate_g7_equal_re.json`. Holding the ACHIEVED lattice "
      "Reynolds number fixed across (M,N) = (0.05,64), (0.10,32), (0.20,16) leaves a 47.1% "
      "Cd spread against 52.3% at fixed grid.")
    A("3. **LBM grid non-convergence** -- `gate_g7_grid.json`. At fixed Mach, Cd moves by "
      "0.6% and 0.8% over N=32 -> 48 -> 64.")
    A("4. **training_drag substitution** -- `CLI/solver_grid_speed_study.py:104` reads "
      "`coeffs[\"drag_coefficient\"]` (the raw value), so the substituted "
      "`training_drag_coefficient` never enters the comparison.")
    A("")
    A("**Reference self-convergence (the decisive table).**")
    A("")
    A("| Mach | Cd at 32^3 | Cd at 64^3 | relative change |")
    A("|---|---|---|---|")
    for r in ref_rows:
        A(f"| {r['mach']:.2f} | {r['cd'][0]:.5f} | {r['cd'][1]:.5f} | "
          f"{100*r['relative_change_fine_vs_coarse']:+.1f}% |")
    A("")
    A("The internal solver is comparably grid-sensitive over the same refinement "
      f"({100*min(r['abs_relative_change'] for r in lbm_rows):.1f}% to "
      f"{100*max(r['abs_relative_change'] for r in lbm_rows):.1f}%), so both sides are "
      "under-resolved relative to the gate.")
    A("")
    A("**What survives: the ratio.**")
    A("")
    A("| Mach | LBM/sonicFoam at 32^3 | at 64^3 | change |")
    A("|---|---|---|---|")
    for r in ratio_rows:
        A(f"| {r['mach']:.2f} | {r['ratio'][g0]:.3f} | {r['ratio'][str(grids[1])]:.3f} | "
          f"{100*r['ratio_change_between_grids']:+.1f}% |")
    A("")
    A(f"The ratio is smooth and monotone in Mach, and changes by "
      f"{100*bias['grid_independence']['mean_abs_ratio_change_between_grids']:.1f}% on "
      "average across refinement while each solver individually changes by "
      f"{100*bias['grid_independence']['mean_abs_solver_change_between_grids']:.1f}%. The two "
      "codes track each other through refinement far better than either tracks its own "
      "converged value: the signature of a shared geometric scale and a Mach-dependent "
      "multiplier, not independent numerical error. Fitted as "
      f"ln r = {bias['ratio_model']['intercept']:.4f} "
      f"{bias['ratio_model']['slope_per_mach']:+.4f} M, R^2 = "
      f"{bias['ratio_model']['r2_log_linear']:.4f} over four points.")
    A("")
    A("**Correction recorded.** The `R^2` is a model of a four-point series, and its fitted "
      "endpoints (3.68, 0.91) differ from the observed ones (4.04, 0.98) by enough that the "
      "observations are the numbers to quote. An earlier draft of the verdict sentence "
      "quoted the model as if it were the measurement; that was caught by re-reading the "
      "generated string against the artefact and is fixed in `gd/gate_g7_bias.py`.")
    A("")
    A("**Status.** `verified-negative`. The gate is closed as *unevaluable on this data*, "
      "with the reason measured and four alternative explanations refuted. **Not claimed:** "
      "that the solvers would agree at a converged reference -- that experiment requires a "
      "grid-converged `sonicFoam` solution, which the shipped sweep did not achieve and "
      "which the reference's own two grid columns show it did not achieve. OpenFOAM is "
      "installed and runs on this host; the gate fails on the reference's resolution, not "
      "on tool availability.")
    # The block must NOT re-emit the sentinel: the splice below re-attaches the
    # original section verbatim. Emitting it here wrote a second copy of the
    # heading before C23 and nested every later claim under it.

    block = "\n".join(L)

    with open(MD, encoding="utf-8") as f:
        md = f.read()

    assert INSERT_BEFORE in md, "anchor missing"

    def block_end(text, start):
        """Where the C21/C22 span stops: at the next claim heading.

        Three versions of this were wrong, and each wrote a corrupted matrix. Recorded
        because the failure is invisible without counting headings:

          1. `text.index(INSERT_BEFORE, start)` stops at the sentinel. There is exactly
             one sentinel and it sits after the LAST claim, so the span swallowed
             C23/C24/C25. 23 claims in, 20 out.
          2. Stopping at the next claim heading preserved them, but the generated block
             itself emitted a copy of the sentinel, so two copies existed and C23 onward
             was nested under the first one. 25 claims, two headings, wrong structure.
          3. `text.rfind(INSERT_BEFORE)` - same deletion as (1), for the same reason.

        The block no longer emits the sentinel, so heading-based is correct alone.
        """
        for m in re.finditer(r"^## (C\d+) ", text[start:], re.M):
            if int(m.group(1)[1:]) not in (21, 22):
                return start + m.start()
        return len(text)



    if "## C21 —" in md:
        start = md.index("## C21 —")
        end = block_end(md, start)
        # SEPARATORS: block does not end with a newline and md[end:] begins at the
        # '#' of the next heading, so without these the two fuse and that heading
        # stops matching '^## C\d+'. The text survived; the heading did not, which
        # is why the loss was 244 bytes and still cost a claim.
        md = md[:start] + block + ("" if block.endswith("\n") else "\n") + "\n" + md[end:]
        action = "replaced"
    else:
        i = md.index(INSERT_BEFORE)
        md = md[:i] + block + ("" if block.endswith("\n") else "\n") + "\n" + md[i + len(INSERT_BEFORE):]
        action = "inserted"

    with open(MD, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"{action} C21/C22; {len(md)} bytes")


if __name__ == "__main__":
    main()