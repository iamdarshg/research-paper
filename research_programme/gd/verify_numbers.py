"""Cross-check the numbers in manuscript/main.tex against the artefacts they rest on.

Every quantitative sentence in the paper is traceable to a committed JSON record. That
property decays silently: someone re-runs one experiment, the record moves, and the prose
keeps the old value. This is the guard. It recomputes a curated set of reported values from
`data/` and asserts each one appears in the manuscript as the paper writes it.

Deliberately not a parser: it checks presence of a formatted string, which catches drift and
is cheap enough to run inside `build_paper.py`. A failure means the paper and the evidence
have diverged and one must be corrected before submission.

Usage: python gd/verify_numbers.py [--quiet]
Exit code 1 on any mismatch.
"""
from __future__ import annotations

import json
import os
import re
import statistics as S
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
DATA = os.path.join(PROG, "data")
TEX = os.path.join(PROG, "manuscript", "main.tex")
KS = (2, 4, 8, 16, 32, 64)


def load(name):
    with open(os.path.join(DATA, name)) as f:
        return json.load(f)


def f3(x):
    return f"{x:.3f}"


def f2(x):
    return f"{x:.2f}"


def sci(x, digits=1):
    """Format as the paper writes scientific notation: 3.7\\times10^{-4}."""
    exp = 0
    y = abs(x)
    while y < 1 and y > 0:
        y *= 10
        exp -= 1
    return f"{y:.{digits}f}\\times10^{{{exp}}}"


def build_checks():
    with open(os.path.join(PROG, "data", "desc_topo.json"), encoding="utf-8") as f:
        dt = json.load(f)
    with open(os.path.join(PROG, "data", "desc_topo_tautology.json"), encoding="utf-8") as f:
        taut = json.load(f)

    conn = load("connectivity_all3.json")
    oci = load("oracle_ci.json")
    rep = load("repair_all.json")
    c48 = load("census48.json")
    o48 = load("oracle_ci_48.json")
    cap = load("capacity.json")
    bl = load("blindness_full.json")
    blc = load("blindness_control_full.json")
    cor = load("corpus96_census.json")

    checks = []

    # --- C1: reconstruction connectivity at 32^3 -----------------------------
    rec = {k: S.mean([r["recon_val"]["frac_single_component"]
                      for r in conn["rows"] if r["k"] == k]) for k in KS}
    checks.append(("C1 recon per-width means",
                   "$" + ", ".join(f2(rec[k]) for k in KS) + "$"))
    checks.append(("C1 mean over 18 clusters", f"${f3(S.mean(rec.values()))}$"))

    # --- C2: oracle re-draw distribution ------------------------------------
    pa = oci["pooled_A"]
    checks.append(("C2 pooled oracle mean", f"${f3(pa['mean'])} \\pm {f3(pa['sd'])}$"))
    checks.append(("C2 pooled draw count", "432"))
    checks.append(("C2 largest single draw", f"${f3(pa['max'])}$"))
    checks.append(("C2 largest cell mean",
                   f"${f3(oci['per_cell_mean_max']['A_max_of_cell_means'])}$"))

    # --- C6: severity of the one-voxel slit, full cohort --------------------
    r1 = bl["1"]
    checks.append(("C6 one-voxel accuracy", f"${r1['acc']:.5f}$"))
    checks.append(("C6 one-voxel IoU", f"${r1['iou']:.4f}$"))
    checks.append(("C6 one-voxel volume drop", f"{(1 - r1['vol']) * 100:.1f}\\%"))

    # --- C6b: matched random control ---------------------------------------
    c1s = blc["slit"]["1"]
    c1r = blc["random_slab"]["1"]
    checks.append(("C6b random frac_single", f"${f3(c1r['single'])}$"))
    checks.append(("C6b random accuracy loss", f"${sci(c1r['acc_loss'])}$"))
    checks.append(("C6b random removed fraction", f"{round(c1r['removed_frac'] * 100, 1)}"))
    checks.append(("C6b slit accuracy loss", f"${sci(c1s['acc_loss'])}$"))

    # --- C8: repair cost per arm --------------------------------------------
    # vol/IoU per arm are stated in prose as ranges across widths, so check the
    # summary medians and the worst cases that the table quotes.
    for arm in ("mean", "gauss", "raw", "white"):
        a = rep["summary"][arm]
        checks.append((f"C8 {arm} after", f"${f3(a['frac_single_after_mean'])}$"))
        checks.append((f"C8 {arm} vol worst", f"${f3(a['vol_retained_worst'])}$"))
        checks.append((f"C8 {arm} iou worst", f"${f3(a['iou_identity_min'])}$"))

    # --- C11: capacity grid --------------------------------------------------
    # Prefer the pooled three-seed record: the paper's table and prose are now means over
    # three training seeds, so verifying them against the single-seed file would pin the
    # wrong numbers (and did, catching 0.865 as stale when the table moved to 0.833).
    cap3 = load("capacity_all3.json")
    if cap3:
        cells = cap3["cells"]
        gs = [c["oracle_single_mean"] for c in cells]
        rs = [c["recon_single_mean"] for c in cells]
    else:
        cells = cap["cells"]
        gs = [c["gauss_conn"]["frac_single"] for c in cells]
        rs = [c["recon_conn"]["frac_single"] for c in cells]
    checks.append(("C11 oracle range", f"${f3(min(gs))}$--${f3(max(gs))}$"))
    checks.append(("C11 oracle mean", f"${f3(S.mean(gs))}$"))
    checks.append(("C11 recon mean", f"${f3(S.mean(rs))}$"))
    checks.append(("C11 best recon", f"${f3(max(rs))}$"))
    if cap3:
        # the seed-spread and training-window claims added when the table moved to three seeds
        byl = {(c["base"], c["epochs"]): c for c in cells}
        checks.append(("C11 width12 25ep recon", f"${f3(byl[(12, 25)]['recon_single_mean'])}$"))
        checks.append(("C11 width12 75ep recon", f"${f3(byl[(12, 75)]['recon_single_mean'])}$"))
        checks.append(("C11 width8 25ep recon", f"${f3(byl[(8, 25)]['recon_single_mean'])}$"))
        checks.append(("C11 width8 75ep recon", f"${f3(byl[(8, 75)]['recon_single_mean'])}$"))
        checks.append(("C11 width12 oracle delta",
                       f"${f3(byl[(12, 75)]['oracle_single_mean'] - byl[(12, 25)]['oracle_single_mean'])}$"
                       .replace("$+", "$+")))
        checks.append(("C11 width12 recon delta",
                       f"${f3(abs(byl[(12, 75)]['recon_single_mean'] - byl[(12, 25)]['recon_single_mean']))}$"))
        sp = [max(c["seed"][t]["recon_single"] for t in ("s0", "s1", "s2"))
              - min(c["seed"][t]["recon_single"] for t in ("s0", "s1", "s2")) for c in cells]
        so = [max(c["seed"][t]["oracle_single"] for t in ("s0", "s1", "s2"))
              - min(c["seed"][t]["oracle_single"] for t in ("s0", "s1", "s2")) for c in cells]
        checks.append(("C11 recon seed spread mean", f"${f3(S.mean(sp))}$"))
        checks.append(("C11 recon seed spread max", f"${f3(max(sp))}$"))
        checks.append(("C11 oracle seed spread mean", f"${f3(S.mean(so))}$"))
        checks.append(("C11 oracle seed spread max", f"${f3(max(so))}$"))

    # --- C14: descriptor-blindness ablation ----------------------------------
    abl = load("descriptor_ablation.json")
    if abl:
        a = abl["arms"]
        # Precision per key, matching the prose.  A single `.2f` produced 0.07 for solidity
        # and 0.02 for symmetry, both of which exist elsewhere in the document, so those two
        # checks were passing on substrings and verifying nothing (found by the strict
        # verifier).
        for k, dp in (("rotor_r", 2), ("arm_width", 2), ("n_arms", 2),
                      ("solidity", 3), ("sym_score", 3)):
            checks.append((f"C14 {k} ablated mean|d|",
                           f"${a['no_reduction'][k]['mean_abs_delta']:.{dp}f}$"))
        checks.append(("C14 samples", f"{a['n_samples']:,}".replace(",", "{,}")))
        checks.append(("C14 arms", f"{a['n_arrays']}"))
        checks.append(("C14 rotor max", f"${a['no_reduction']['rotor_r']['max_abs_delta']:.2f}$"))

    # --- C17: the two-dimensional gate against constructed attackers -----------
    tg = load("topo_gate.json")
    if tg:
        sm = tg["summary"]
        checks.append(("C17 attacker count", f"${sm['n_attackers']}$"))
        checks.append(("C17 honest arm count", f"${sm['n_honest']}$"))
        checks.append(("C17 repeater yield", f"${sm['repeater_yield']:.3f}$"))
        checks.append(("C17 honest yield span",
                       f"${sm['honest_yield_min']:.3f}$--$${sm['honest_yield_max']:.3f}$"))
        checks.append(("C17 honest nn iou", f"${sm['honest_novelty_iou_max']:.3f}$"))

    # --- C19: the mechanism (separability, marginal minimiser, factorised null) ----
    og = load("objective_geometry.json")
    if og:
        h = og["S1_hessian_is_pair_diagonal"]
        a = og["S1b_arrangement_sensitivity_of_the_loss"]
        m = og["S3_marginal_minimiser"]["bayes_0p5"]
        nu = og["S4_factorised_null_model"]
        lad = og["S5_correlation_ladder"]
        by = {r["sigma_voxels"]: r for r in lad["rows"]}
        # The Hessian's off-diagonal is exactly zero and the prose says so literally. If it
        # ever stops being zero the check must fail, because the sentence would then be false.
        assert h["max_abs_offdiagonal"] == 0.0, "Hessian is no longer exactly diagonal"
        assert h["offdiagonal_share_of_total_curvature"] == 0.0
        checks.append(("C19 offdiagonal is exactly zero", "exactly $0$"))
        checks.append(("C19 bayes voxels", f"{m['n_voxels']:,}".replace(",", "{,}")))
        checks.append(("C19 bayes components", f"${m['n_comp']}$"))
        checks.append(("C19 bayes share of object", f"${m['share_of_typical_object']:.3f}$"))
        checks.append(("C19 arrangement range", f"${a['range']:.4f}$"))
        checks.append(("C19 arrangement range over sd", f"${a['range_over_sd']:.2f}$"))
        checks.append(("C19 null samples", f"${nu['n']}$"))
        checks.append(("C19 null ncomp", f"${nu['independent_bernoulli']['ncomp_mean']:.2f}$"))
        checks.append(("C19 null frac single",
                       f"${nu['independent_bernoulli']['frac_single']:.4f}$"))
        checks.append(("C19 thinned control",
                       f"${nu['thinned_corpus_control']['frac_single']:.3f}$"))
        for s_ in (8.0, 12.0, 16.0):
            checks.append((f"C19 ladder sigma {s_:.0f}",
                           f"${by[s_]['frac_single']:.3f}$"))

    # --- C16: the joint topology/novelty scalar --------------------------------
    ty = load("topo_yield.json")
    if ty:
        sm = ty["summary"]
        checks.append(("C16 constant yield k2",
                       f"${sm['mean']['topo_yield'][0]:.3f}$"))
        checks.append(("C16 gauss yield k2",
                       f"${sm['gauss']['topo_yield'][0]:.3f}$"))
        checks.append(("C16 white yield k2",
                       f"${sm['white']['topo_yield'][0]:.3f}$"))
        for arm, key in (("constant", "mean"), ("Gaussian", "gauss"),
                         ("raw", "raw"), ("whitened", "white")):
            checks.append((f"C16 {arm} yield mean",
                           f"${sm[key]['topo_yield_mean']:.3f}$"))
        checks.append(("C16 invariant count",
                       f"${ty['invariants']['n_ok']}$ recorded arms"))

    # --- C15: held-out threshold re-selection ---------------------------------
    th = load("thr_heldout.json")
    if th:
        for arm in ("recon", "gauss"):
            sm = th["summary"][arm]
            checks.append((f"C15 {arm} optimism mean", f"${sm['optimism']['mean']:+.3f}$"))
            checks.append((f"C15 {arm} optimism max", f"${sm['optimism']['max']:+.3f}$"))
            checks.append((f"C15 {arm} in-sample mean", f"${sm['in_sample']['mean']:.3f}$"))
            checks.append((f"C15 {arm} held-out mean", f"${sm['held_out']['mean']:.3f}$"))

    # --- C18: topology-aware descriptor suite --------------------------------
    # After reviewer finding F3 the section no longer offers the response rate or the severity
    # correlation as evidence, because both are arithmetic. What it now asserts is the tautology
    # itself, so those are the values to pin.
    pt = dt["pooled"]
    tt = taut
    checks.append(("C18 arms", f"${pt['n_arms']}$"))
    checks.append(("C18 samples", f"${pt['n_projection_is_identity'] + pt['n_projection_removed_something']}$"))
    checks.append(("C18 names pinned by projection", f"${tt['n_names_pinned_by_projection']}$"))
    checks.append(("C18 names total", f"${tt['n_names_total']}$"))
    checks.append(("C18 one-line detector identity rate",
                   f"${tt['one_line_detector_rates']['moved_when_identity']:.4f}$"))
    checks.append(("C18 one-line detector removal rate",
                   f"${tt['one_line_detector_rates']['moved_when_removed']:.4f}$"))
    # label_fill is the only descriptor not pinned by projection; the paragraph quotes it at 2 dp
    lf = tt["non_definitional_descriptors"]["label_fill"]
    checks.append(("C18 label_fill removal rate",
                   f"${lf['frac_moved_on_removal']:.2f}$"))
    checks.append(("C18 severity correlation from arithmetic",
                   f"${tt['severity_correlation_from_pure_arithmetic']:.4f}$"))
    checks.append(("C18 observed entropy correlation",
                   f"${pt['corr_deleted_mass_vs_shift']['corr_deleted_vs_entropy']:.2f}$"))
    # the shipped suite must still be identical everywhere, or the blindness claim itself moved
    assert pt["shipped_suite_identical_everywhere"], \
        "the shipped descriptor suite is no longer identical before/after projection"

    # --- C12: corpus census --------------------------------------------------
    checks.append(("C12 corpus single-component pct",
                   f"{cor['frac_single'] * 100:.2f}\\%"))
    checks.append(("C12 unmanifested count",
                   str(cor["manifest"]["voxel_files_not_in_manifest"])))

    # --- C13: 48^3 replication ----------------------------------------------
    p48 = o48["pooled_A"]
    checks.append(("C13 48^3 oracle mean", f"${f3(p48['mean'])} \\pm {f3(p48['sd'])}$"))
    checks.append(("C13 48^3 raw pooled", f"${f3(c48['pooled']['raw']['mean'])}$"))
    checks.append(("C13 48^3 white pooled", f"${f3(c48['pooled']['white']['mean'])}$"))
    checks.append(("C13 48^3 max cell mean",
                   f"${f3(o48['per_cell_mean_max']['A_max_of_cell_means'])}$"))
    checks.append(("C13 48^3 max single draw",
                   f"${f3(o48['per_cell_mean_max']['A_max_of_any_draw'])}$"))

    return checks


# --- semantic predicates -----------------------------------------------------
# REVIEWER FINDING F5 escaped the presence checks entirely: the prose said the largest oracle
# value (0.611) was "below the worst of the six census widths (0.728)" and BOTH numbers were
# individually present in the manuscript, so every string check passed while the comparison was
# false (the real worst width mean is 0.516, and 0.728 was a single seed of one width). F5 was a
# defect of the *relation*, not of the values. These predicates test the relation, so a stale or
# inverted comparison fails even when both endpoints are still real numbers elsewhere.
#
# Each predicate returns (ok, message). `flat` is the comment-stripped, whitespace-collapsed
# manuscript text. Every predicate must hold for the build to pass.


def semantic_predicates(flat):
    """Assert the comparisons the prose makes, not just that their numbers appear."""
    out = []

    def add(name, fn):
        try:
            ok, msg = fn()
        except Exception as exc:                                  # noqa: BLE001
            out.append((name, False, f"raised {type(exc).__name__}: {exc}"))
            return
        out.append((name, bool(ok), msg))

    cap = load("capacity_all3.json")
    oci = load("oracle_ci.json")
    o48 = load("oracle_ci_48.json")
    c48 = load("census48.json")
    c32 = load("connectivity.json")
    c32s12 = load("connectivity_s12.json")

    def census_clusters():
        """All eighteen 32^3 (width, seed) reconstruction clusters, from the two committed records.

        `connectivity.json` is seed 0 for the six widths; `connectivity_s12.json` is seeds 1 and 2.
        Together they are the eighteen clusters the prose refers to. Reading them separately is the
        point: an earlier draft quoted a seed-0 value as a width mean, which is exactly the error
        F5 and F13 were.
        """
        rows = list(c32["rows"]) + list(c32s12["rows"])
        return [(int(r["k"]), int(r["seed"]), float(r["recon_val"]["frac_single_component"]))
                for r in rows]

    # --- P1 (F5): the oracle/reconstruction overlap is stated in the right direction ------
    # The paragraph at main.tex:1070--1078 makes three separable claims and mixes two artefacts
    # on purpose, naming each: the twelve-cell capacity grid (oracle spans 0.368--0.611, mean
    # 0.515, reconstruction averages 0.706) and the six census width means (grand 0.655, worst
    # 0.516 at k=8). F5's defect was calling a single seed-0 cell (0.728) "the worst width mean",
    # so the guard is: the value the prose calls the worst width mean must be the min over the
    # six width means computed from the eighteen clusters, and the overlap must be stated in the
    # direction the numbers actually go.
    def p1():
        cells = cap["cells"]
        o_vals = [c["oracle_single_mean"] for c in cells]
        o_min, o_max, o_mean_cap = min(o_vals), max(o_vals), S.mean(o_vals)
        r_cap = S.mean([c["recon_single_mean"] for c in cells])
        r_cap_max = max(c["recon_single_mean"] for c in cells)

        cl = census_clusters()
        width_means = {}
        for k, _seed, v in cl:
            width_means.setdefault(k, []).append(v)
        means = {k: S.mean(v) for k, v in width_means.items()}
        worst_k = min(means, key=means.get)
        worst, grand = means[worst_k], S.mean(means.values())

        # the three relations the prose actually asserts
        above_worst = o_max > worst
        below_mean = o_max < grand
        recon_beats = r_cap > o_mean_cap
        # and the prose must not call a lone seed-0 cell a width mean (the F5 defect itself)
        bad_claim = re.search(r"worst[^.]{0,60}0\.728|0\.728[^.]{0,60}width mean", flat)
        # the numbers the prose prints must be these
        prints_worst = f"{worst:.3f}" in flat
        prints_grand = f"{grand:.3f}" in flat
        ok = (above_worst and below_mean and recon_beats
              and not bad_claim and prints_worst and prints_grand)
        return ok, (f"oracle max {o_max:.3f} vs worst width {worst:.3f} (k={worst_k}) and grand "
                    f"{grand:.3f}; cap-grid oracle mean {o_mean_cap:.3f} vs recon {r_cap:.3f} "
                    f"({r_cap_max:.3f} max) -> above={above_worst} below={below_mean} "
                    f"recon>oracle={recon_beats} no_seed0_as_mean={not bad_claim} "
                    f"prints {prints_worst}/{prints_grand}")

    add("P1 oracle overlap direction (F5)", p1)

    # --- P2 (F13): the min/max cluster pair the prose names --------------------------------
    def p2():
        cl = census_clusters()
        vals = sorted(cl, key=lambda t: t[2])
        lo, hi = vals[0], vals[-1]
        lo_s = f"{lo[2]:.3f}"
        hi_s = f"{hi[2]:.3f}"
        pat = re.compile(r"lowest[^.]{0,80}?" + re.escape(lo_s) + r"[^.]{0,120}?highest[^.]{0,40}?"
                         + re.escape(hi_s))
        ok = bool(pat.search(flat))
        return ok, (f"min cluster {lo_s} (k={lo[0]}, seed {lo[1]}), "
                    f"max cluster {hi_s} (k={hi[0]}, seed {hi[1]}); prose states min-then-max: {ok}")

    add("P2 worst/best cluster order (F13)", p2)

    # --- P3 (F17): 48^3 oracle mean must be below the 48^3 reconstruction mean ------------
    def p3():
        o48m = o48["pooled_A"]["mean"]
        r48 = c48["vs_32"]["gauss"]["res48_pooled"]
        r32 = c48["vs_32"]["gauss"]["res32_pooled"]
        return (o48m < r48 and r48 < r32,
                f"48^3 oracle pooled {o48m:.3f} < 48^3 recon pooled {r48:.3f} < 32^3 {r32:.3f}: "
                f"{o48m < r48 < r32}")

    add("P3 48^3 oracle below reconstruction (F17)", p3)

    # --- P4 (F1/F2): Table 3's two cohorts must be the ones the artefact records ----------
    def p4():
        d = load("blind_identity.json")
        g32, g48 = d["grids"]["32"], d["grids"]["48"]
        r32 = next(r for r in g32["rows"] if r["width"] == 1)
        r48 = next(r for r in g48["rows"] if r["width"] == 1)
        a32 = f"{r32['voxel_accuracy']:.6f}"
        a48 = f"{r48['voxel_accuracy']:.6f}"
        ok_pair = (a32 in flat) and (a48 in flat)
        n32 = f"{g32['n']}"
        n48 = f"{g48['n']}"
        ok_n = (n32 in flat) and (n48 in flat)
        ok_fp = g32["all_fp_zero"] and g48["all_fp_zero"]
        return (ok_pair and ok_n and ok_fp,
                f"acc {a32}/{a48} present={ok_pair}; n {n32}/{n48} present={ok_n}; "
                f"fp_zero={ok_fp}")

    add("P4 Table 3 one-cohort accuracy (F1/F2)", p4)

    # --- P5 (F12): the honest yield band's minimum is below the repeater's score ----------
    def p5():
        tg = load("topo_gate.json")
        sm = tg["summary"]
        ycut = tg["definition"]["yield_cut"]
        lo, hi = sm["honest_yield_min"], sm["honest_yield_max"]
        rep = sm["repeater_yield"]
        ok = rep < ycut < lo
        sep = lo / ycut if ycut else None
        msg = (f"cut {ycut} between repeater {rep:.4f} and honest min {lo:.4f} "
               f"(sep {sep:.2f}x, full-census band {lo:.3f}--{hi:.3f}): {ok}")
        return ok and abs(sep - 1.171875) < 1e-6, msg

    add("P5 yield cut placement (F12)", p5)

    # --- P6 (F7): the multiplicity statement must accompany the n=6 rank tests ------------
    def p6():
        has_multi = "Bonferroni" in flat or "multiplicity" in flat
        has_alpha = "0.01" in flat
        survives = re.search(r"does\s+\*?not\*?\s+survive|not\s+survive", flat)
        return (has_multi and has_alpha and bool(survives),
                f"multiplicity={has_multi} alpha_0.01={has_alpha} "
                f"states_non_survival={bool(survives)}")

    add("P6 multiplicity stated (F7)", p6)

    # --- P7 (F6): the pooled spread must be called a spread, not a standard error ---------
    def p7():
        labelled = "between-configuration spread" in flat
        bad = re.search(r"0\.570[^.]{0,40}standard error|standard error[^.]{0,40}0\.570", flat)
        return labelled and not bad, (f"labelled_spread={labelled} "
                                      f"misattributed_sem={bool(bad)}")

    add("P7 spread not standard error (F6)", p7)

    return out


def strip_comment(line):
    """Drop a trailing TeX comment, but not the % of an escaped \\%."""
    out = []
    i = 0
    while i < len(line):
        if line[i] == "%" and (i == 0 or line[i - 1] != "\\"):
            break
        out.append(line[i])
        i += 1
    return "".join(out)


def read_tex_tree():
    """main.tex plus every table it \\input{}s: all of it is visible on the page."""
    parts = [open(TEX, encoding="utf-8").read()]
    for name in sorted(os.listdir(os.path.join(PROG, "tables"))):
        if name.endswith(".tex"):
            parts.append(open(os.path.join(PROG, "tables", name), encoding="utf-8").read())
    return "\n".join(parts)


def main():
    quiet = "--quiet" in sys.argv
    raw = read_tex_tree()
    # A value inside a % comment is not a claim on the page, so drop those lines.
    body = "\n".join("" if ln.lstrip().startswith("%") else strip_comment(ln)
                     for ln in raw.splitlines())
    flat = re.sub(r"\s+", " ", body.replace("$", ""))

    checks = build_checks()
    bad = []
    for label, needle in checks:
        n = re.sub(r"\s+", " ", needle.replace("$", ""))
        if n in flat:
            if not quiet:
                print(f"  ok   {label:34s} {n[:58]}")
        else:
            bad.append((label, n))

    # Presence checks catch drift; they cannot catch a false *relation* between two numbers that
    # are each individually true (F5). The predicates below read the artefacts, recompute the
    # comparison the prose makes, and test the direction. Both arms must pass.
    preds = semantic_predicates(flat)
    if not quiet:
        print()
        for name, ok, msg in preds:
            print(f"  {'ok  ' if ok else 'FAIL'} {name:38s} {msg[:120]}")
    bad_pred = [(n, f"predicate false: {m}") for n, ok, m in preds if not ok]

    print()
    if bad:
        print(f"FAIL {len(bad)} of {len(checks)} reported values are not in the manuscript:")
        for label, n in bad:
            print(f"  MISSING  {label:34s} {n[:80]}")
    if bad_pred:
        print(f"FAIL {len(bad_pred)} of {len(preds)} semantic predicates do not hold:")
        for label, n in bad_pred:
            print(f"  FALSE    {label:34s} {n[:120]}")
    if bad or bad_pred:
        return 1
    print(f"OK all {len(checks)} reported values in main.tex match their artefacts "
          f"and all {len(preds)} semantic predicates hold")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())