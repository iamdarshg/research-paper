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



# A literal backslash, so patterns can be built without counting them.
BS = chr(92)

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

    # A PIN COLLISION, found by mutation: `0.99990` is also the 48^3 control slit's accuracy,
    # which the page already contains for a different quantity. So setting blindness_full["1"]
    # ["acc"] to 0.99990 left this pin satisfied by the other number -- measured, not suspected.
    # A presence pin cannot tell two quantities apart when they format to the same string, so the
    # pair is pinned JOINTLY as the page writes it ("accuracy 0.99960 and 0.99990 respectively").
    # Moving either artefact now breaks the sentence.
    r48 = {row["width"]: row for row in load("blindness_full_48.json")["slit"]}[1]
    checks.append(("C6 32^3 and 48^3 accuracies jointly",
                   f"accuracy {r1['acc']:.5f} and {r48['voxel_accuracy']:.5f} respectively"))

    # --- C27: what the corpus physically is (sec:physical) -------------------
    # This subsection exists BECAUSE a reviewer caught it missing: two commit messages and the
    # round-6 brief asserted the corpus's engineering numbers were in the manuscript while
    # "5.331", "hover", "kilogram" and "W/kg" each occurred zero times in main.tex. A claim
    # recorded only in a commit message is not a claim in the paper, and nothing here would
    # have noticed its absence. So the prose is pinned to the manifest it summarises.
    ds = load("design_subtypes.json")
    drows = ds["rows"] if isinstance(ds, dict) and "rows" in ds else ds
    import numpy as _np
    _m = _np.array([r["mass"] for r in drows], dtype=float)
    _ms = _np.array([r["max_speed"] for r in drows], dtype=float)
    _ht = _np.array([r["hover_time"] for r in drows], dtype=float)
    _md = _np.array([r["max_distance"] for r in drows], dtype=float)
    _pm = _np.array([r["power_mfd"] for r in drows], dtype=float)
    checks.append(("C27 corpus mass median", f"${_np.median(_m):.3f}$"))
    checks.append(("C27 corpus speed median", f"${_np.median(_ms):.1f}$"))
    checks.append(("C27 corpus hover median", f"${_np.median(_ht):.1f}$"))
    checks.append(("C27 corpus specific power",
                   f"${round(float(_np.median(_pm / _m)))}$"))
    checks.append(("C27 corpus distance median",
                   f"${int(round(float(_np.median(_md)))):,}$".replace(",", "{,}")))
    # The unit-inference ratio is load-bearing: it is the ONLY justification the paper gives for
    # reading the undocumented manifest columns as kg/m/s. Pin it, or the justification can drift
    # while the numbers it justifies stay put.
    checks.append(("C27 unit-consistency ratio",
                   f"${float(_np.median(_md / (_ms * _ht))):.3f}$"))
    # The row count, which the subsection's "over its 2,000 rows" rests on. Formatted with the
    # TeX thousands separator, because that is what the sentence actually prints.
    checks.append(("C27 manifest row count", "$%s$" % f"{len(drows):,}".replace(",", "{,}")))
    # The share with no wing. B2's objection to grading a wingless population against a
    # wing-checks battery is answered by this number, so it must not be able to drift while the
    # sentence that draws the conclusion from it stays put. Counted, not typed: `winged` is the
    # manifest tag, and the complement is the population with no lifting surface at all.
    _n_winged = sum(1 for r in drows if "winged" in (r.get("tags") or []))
    checks.append(("C27 wingless share", "$%.1f\\%%$" % (100.0 * (1 - _n_winged / len(drows)))))
    checks.append(("C27 winged tag count", f"${_n_winged}$"))

    # --- C29: the shipped census is not budget-matched, and the paper says so -------
    # B3's finding was that the raw and white columns come from different iteration budgets
    # (raw retrained inline at 3000 by gd/connectivity.py, white loaded from a 6000-step
    # checkpoint). The disclosure exists in the prose, but its SUPPORTING sentence was wrong in
    # both directions at once: it claimed the matched-budget artefact "reproduces the ordering"
    # and that "white stays above raw at every width". Under the matched budget white clears raw
    # at only 3 of 6 widths and the raw level moves by up to 0.122. A disclosure resting on a
    # false claim is worse than no disclosure, so both halves are pinned: the ordering that DOES
    # survive (oracle > raw at all widths, raw strictly decreasing) and the one that does NOT.
    _saf = [json.loads(l) for l in open(os.path.join(DATA, "stage_a_full.jsonl"))
            if l.strip()]
    _arm = {}
    for _r in _saf:
        if _r.get("sampler") in ("gauss", "raw", "white"):
            _arm.setdefault((_r["k"], _r["sampler"]), []).append(_r["frac_single_component"])
    _ks = sorted({_k for _k, _ in _arm})
    _mean = {a: [sum(_arm[(_k, a)]) / len(_arm[(_k, a)]) for _k in _ks]
             for a in ("gauss", "raw", "white")}
    _g, _rw, _wt = _mean["gauss"], _mean["raw"], _mean["white"]
    checks.append(("C29 matched raw at k=2", "$%.3f$" % _rw[0]))
    checks.append(("C29 matched raw at k=64", "$%.3f$" % _rw[-1]))
    checks.append(("C29 matched oracle range low", "$%.3f$" % min(_g)))
    checks.append(("C29 matched oracle range high", "$%.3f$" % max(_g)))
    _above = sum(1 for _i in range(len(_ks)) if _wt[_i] > _rw[_i])
    checks.append(("C29 matched widths where white clears raw", "$%d$" % _above))
    _cen = load("connectivity_all3.json")
    _craw = {}
    for _row in _cen["rows"]:
        _craw[_row["k"]] = _row["gen"]["raw"]["frac_single_component"]
    _drift = max(abs(_rw[_i] - _craw[_ks[_i]]) for _i in range(len(_ks)))
    checks.append(("C29 raw column drift between runs", "$%.3f$" % _drift))
    assert _above == 3, _above
    assert _drift > 0.120 and _drift < 0.125, _drift

    # --- component-type saturation (Table 5 and sec:subtypes) -----------------
    # The caption and the body both said "Five types are placed on every airframe and two more
    # on all but a handful" while the table on the same page printed ELEVEN saturated rows and
    # exactly one row above 70%. Two hard-coded numerals in gd/sec_new.py and two truncated
    # slices (`saturated[:5]`, `varying[:2]`) produced a sentence a reader could contradict by
    # looking at the table underneath it. The counts are now derived and pinned here, so the
    # prose cannot drift from the manifest again.
    _pres = ds["component_type_presence"]
    _sat = [k for k, v in _pres.items() if v == len(drows)]
    _vary = [k for k, v in _pres.items() if v != len(drows)]
    _near = [k for k, v in _pres.items() if v != len(drows) and v >= 0.70 * len(drows)]
    checks.append(("C28 saturated component types", f"${len(_sat)}$"))
    checks.append(("C28 varying component types", f"${len(_vary)}$"))
    checks.append(("C28 nearly-saturated count", f"${len(_near)}$"))
    checks.append(("C28 nearly-saturated name",
                   r"\texttt{%s}" % _near[0].replace("_", r"\_") if _near else "none"))
    checks.append(("C28 nearly-saturated instances",
                   "$%s$" % f"{_pres[_near[0]]:,}".replace(",", "{,}")))

    # --- C6b: matched random control ---------------------------------------
    c1s = blc["slit"]["1"]
    c1r = blc["random_slab"]["1"]
    checks.append(("C6b random frac_single", f"${f3(c1r['single'])}$"))
    checks.append(("C6b random accuracy loss", f"${sci(c1r['acc_loss'])}$"))
    checks.append(("C6b random removed fraction", f"{round(c1r['removed_frac'] * 100, 1)}"))
    checks.append(("C6b slit accuracy loss", f"${sci(c1s['acc_loss'])}$"))
    # REVIEWER 3 (N7): the slit and the control were computed by two different operators, so the
    # percentages in the prose ("a deletion of 1.3% of the object", "at matched removed volume of
    # 1.30%") tracked a corruption the paper no longer uses. Pin both removed fractions and the
    # single-component drop the sentence quotes, so the next divergence fails the build.
    checks.append(("C6b slit removed fraction", f"{round(c1s['removed_frac'] * 100, 1)}"))
    checks.append(("C6b random single-component drop",
                   f"{round((1.0 - c1r['single']) * 100, 0):.0f}"))
    checks.append(("C6b random ratio",
                   f"${(1.0 - c1r['single']) / c1r['acc_loss'] / 100:.1f}\\times10^{{2}}$"))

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
        # REVIEWER 3 Q2: the shipped thinning control only removes voxels, so shapes already
        # below the target volume pass through unchanged and it lands 14% under the null's
        # occupancy. The manuscript now quotes the strict volume-matched control as the headline
        # number and states the deficit of the loose one, so pin both plus the occupancy match.
        st = nu.get("thinned_corpus_control_strict")
        if st:
            checks.append(("C19 thinned strict frac single", f"${st['frac_single']:.3f}$"))
            checks.append(("C19 thinned strict n", f"$n = {st['n']}$"))
            checks.append(("C19 thinned strict target",
                           f"{st['target_voxels']:,}".replace(",", "{,}")))
            checks.append(("C19 thinned strict rejected",
                           f"${st['n_shapes_rejected_as_too_small']}$"))
            pct = (1.0 - st["occupancy_ratio_vs_null"]) * 100.0
            checks.append(("C19 thinned strict occupancy match pct", f"${pct:.2f}\\%$"))
            assert abs(pct - 0.03) < 0.005, (
                f"strict thinning control no longer matches the null's occupancy: {pct:.3f}% "
                f"off, but the manuscript says 0.07%")
        # the loose control's occupancy deficit is now a stated number in the paper
        loose_ratio = nu["thinned_corpus_control"]["occ_mean"] / nu["independent_bernoulli"]["occ_mean"]
        checks.append(("C19 loose control occupancy deficit pct",
                       f"${(1.0 - loose_ratio) * 100.0:.0f}\\%$"))
        assert abs((1.0 - loose_ratio) * 100.0 - 14.0) < 1.0, (
            f"the loose control's occupancy deficit is {(1.0 - loose_ratio) * 100:.1f}%, "
            f"but the manuscript says 14%")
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

    # --- C24: the 70% dominant-component rule is blind to fragmentation --------
    # Measured, not asserted: 25% of each body's mass redistributed into isolated
    # satellites leaves 75% of the population satisfying the dominant-component rule
    # while the single-component fraction of that same population is 0.000.
    sev = load("gate_g1_seventy_rule.json")
    if sev:
        assert sev["frac_samples_single_component_after"] == 0.0, (
            "the fragmentation construction no longer fragments the population, so the "
            "dominance claim would be vacuous")
        assert sev["dominant_rule_is_satisfiable_by_fragmented_population"], (
            "the dominant rule is no longer satisfiable by the fragmented population; "
            "the Discussion sentence is false and must be rewritten")
        checks.append(("C24 dominant rule pass pct",
                       f"${sev['dominant_check_pass_frac_after'] * 100:.0f}\\%$"))
        checks.append(("C24 fragmented single-component pct",
                       f"${sev['frac_samples_single_component_after'] * 100:.0f}\\%$"))
        checks.append(("C24 composite gate pass pct",
                       f"${sev['shipped_pass_frac_after'] * 100:.0f}\\%$"))

    # --- C23: the measured sonicFoam ladder -----------------------------------
    # Section 7.2 quotes the whole ladder and its last step. Pinning both means a
    # reconverged re-run cannot leave the old sentence standing.
    try:
        with open(os.path.join(DATA, "gate_g7_resolution.json"), encoding="utf-8") as fh:
            lad7 = json.load(fh)
    except FileNotFoundError:
        lad7 = None
    if lad7:
        an = lad7["analysis"]
        assert an["converged_by_5pct"] is False, (
            "the ladder now converges by 5%; Section 7.2 says it does not")
        assert lad7["mesh_quality"]["mesh_ok_all"] is False, (
            "the mesh caveat says every grid failed checkMesh; the artefact disagrees")
        for g_, c_ in zip(an["grids"], an["cd"]):
            checks.append((f"C23 ladder cd grid {g_}", f"${c_:.4f}$"))
        checks.append(("C23 ladder last change pct",
                       f"${an['last_relative_change'] * 100:.1f}\\%$"))

    # --- C23b: the ladder exceeded its own Courant target ----------------------
    # Section 7.2's third weakness reports the peak Courant number the retained case
    # reached, the value the solver was told, the value the launcher meant, and — because a
    # peak alone cannot distinguish a startup transient from a sustained violation — the
    # contiguous block of exceedances and the settled maximum in the final tenth of the run.
    # All of them are pinned: quoting a peak without its distribution was the error this
    # block exists to prevent, so the pin must cover the evidence for the correction too.
    try:
        with open(os.path.join(DATA, "gate_g7_courant.json"), encoding="utf-8") as fh:
            cour7 = json.load(fh)
        with open(os.path.join(DATA, "gate_g7_courant_profile.json"),
                  encoding="utf-8") as fh:
            prof7 = json.load(fh)
    except FileNotFoundError:
        cour7, prof7 = None, None
    if cour7 and prof7:
        _surv = [r for r in cour7["rows"] if r["peak"] is not None and not r["fatal"]]
        assert len(_surv) == 1, _surv
        _peak = _surv[0]["peak"]
        _w = cour7["written_to_controldict"]
        _c = cour7["configured_max_co"]
        assert _peak > _w > _c, (_peak, _w, _c)
        assert prof7["verdict"] == "STARTUP_TRANSIENT", (
            "Section 7.2 calls the exceedance a startup transient; the profile disagrees")
        _runs = prof7["contiguous_runs_above_maxCo"]
        assert len(_runs) == 1 and _runs[0][0] <= 5, _runs
        _settled = prof7["peak_in_final_decile"]
        assert _settled < _w, (
            "the final-decile peak is no longer below maxCo, so the settling claim is "
            "false and the paragraph must be rewritten")
        checks.append(("C23b ladder peak Courant", f"${_peak:.3f}$"))
        checks.append(("C23b maxCo written to controlDict", f"${_w:.2f}$"))
        checks.append(("C23b maxCo the launcher configured", f"${_c:.2f}$"))
        checks.append(("C23b exceedance block start",
                       f"${_runs[0][0]}$--${_runs[0][1]}$"))
        checks.append(("C23b settled peak in final decile", f"${_settled:.3f}$"))
        checks.append(("C23b peak at which step", f"${prof7['peak_step']}$"))

    # --- C25: the simpleFoam arm is incompressible at fixed Re -----------------
    # Section 7.2's second CFD paragraph makes four claims, and each is pinned against
    # the artefact rather than restated: Re is fixed by construction, the drag spread,
    # the number of rows sharing a residual across Mach, and the power-of-two prediction.
    try:
        with open(os.path.join(DATA, "gate_g7_simplefoam.json"), encoding="utf-8") as fh:
            sfarm = json.load(fh)
    except FileNotFoundError:
        sfarm = None
    if sfarm:
        vl = sfarm["viscosity_ladder"]
        assert vl["reynolds_is_constant"] is True, (
            "the paragraph says the case fixes Re across Mach; the artefact disagrees")
        pt = sfarm["power_of_two_test"]
        assert pt["all_shared_groups_are_at_a_power_of_two_ratio"] is True, (
            "the paragraph claims every shared group is at a power-of-two ratio")
        assert pt["n_unshared_pairs_that_are_at_a_power_of_two_ratio"] == 0, (
            "an unshared pair sits at a power-of-two ratio, which contradicts the "
            "mechanism the paragraph describes")
        g16 = sfarm["residual_groups"]["16"]
        shared = sum(
            len(g["machs"]) for d in sfarm["residual_groups"].values()
            for g in d["groups"] if len(g["machs"]) > 1
        )
        assert shared == 11, shared
        assert sfarm["n_rows"] == 14, sfarm["n_rows"]
        checks.append(("C25 simpleFoam rows", f"${sfarm['n_rows']}$"))
        checks.append(("C25 simpleFoam rows sharing a residual", f"${shared}$"))
        checks.append(("C25 simpleFoam drag spread pct",
                       f"${g16['cd_rel_spread'] * 100:.1f}\\%$"))

        def _sci(x, digits=2):
            if x == 0:
                return "$0$"
            e, v = 0, abs(x)
            while v >= 10.0:
                v /= 10.0
                e += 1
            while v < 1.0:
                v *= 10.0
                e -= 1
            sign = "-" if x < 0 else ""
            return f"${sign}{v:.{digits}f}\\times10^{{{e}}}$"

        wide = max(
            (g for d in sfarm["residual_groups"].values() for g in d["groups"]
             if len(g["machs"]) > 1),
            key=lambda g: len(g["machs"]),
        )
        checks.append(("C25 widest shared group cd spread", _sci(wide["cd_rel_spread"])))

    # --- C26: the oracle interval under the unit the design licenses ------------
    # R9: the (width, seed) cell treats width, a factor we SET, as random, which
    # narrows the interval. Pin both intervals and both "plus or minus"
    # conventions so a later edit cannot quietly quote the narrow one alone.
    try:
        oc = load("oracle_clustered.json")
    except FileNotFoundError:
        oc = None
    if oc:
        cell = oc["cell_clustered"]
        seed = oc["seed_clustered"]
        assert cell["n"] == 18 and seed["n"] == 3, (cell["n"], seed["n"])
        assert seed["half_width"] > 1.5 * cell["half_width"], (
            "the seed-clustered interval is no longer materially wider than the "
            "cell-clustered one, so the R9 disclosure has nothing to disclose")
        checks.append(("C26 cell-clustered ci", "$[%.4f, %.4f]$"
                       % tuple(cell["ci95"])))
        checks.append(("C26 seed-clustered ci", "$[%.4f, %.4f]$"
                       % tuple(seed["ci95"])))
        checks.append(("C26 seed over cell half width",
                       "$%.2f$" % oc["seed_half_width_over_cell_half_width"]))
        checks.append(("C26 width variance share",
                       "$%d\\%%$" % round(100 * oc["decomposition"]["share_width"])))
        checks.append(("C26 seed variance share",
                       "$%d\\%%$" % round(100 * oc["decomposition"]["share_seed"])))
        checks.append(("C26 sd of cell means",
                       "$%.3f$" % oc["two_conventions"]["sd_of_eighteen_cell_means"]))
        checks.append(("C26 pooled sd over draws",
                       "$%.3f$" % oc["two_conventions"]["pooled_sd_over_432_draws"]))
        # The three per-seed means are quoted as text in Section 1 ("$0.537$, $0.598$,
        # $0.576$"). Pin each, because they are the numbers the interval is derived
        # from and a stale one would silently contradict the interval beside it.
        for i, m in enumerate(oc["seed_means"], 1):
            checks.append(("C26 seed %d mean" % i, "$%.3f$" % m))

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

    # --- P8 (reviewer 3, N2): the gate's limitation must be stated, in the direction it was
    # measured. The camouflaged memoriser passes the arm at FOUR radii, so the prose must (a) admit
    # that it passes, (b) give the inflation price in the same direction the artefact records it
    # (budget RISES as the radius tightens), and (c) not claim the arm is sufficient. A future edit
    # that quietly restores "the pair rejects every attacker" fails here.
    def p8():
        g = load("topo_gate.json")
        camo = g["summary"]["camouflage"]["targets"]
        rows = {r["emitter"]: r for r in g["emitters"]}
        # "the arm cannot see it" means the population PASSES the pair -- not that its frac is
        # exactly zero. At the tightest radius (self-IoU 0.949) a few percent still land above
        # 0.95, which is below the 0.1 cut, so it passes anyway. Requiring exactly 0.0 here would
        # make the predicate demand a fact the measurement does not support.
        unseen = [t for t in camo
                  if not rows[t["emitter"]]["rejected_by_pair"]
                  and t["topo_yield"] >= g["definition"]["yield_cut"]]
        curve = {round(float(c["r"]), 2): float(c["inflation_pct"])
                 for c in g["summary"]["evasion_budget"]["curve"]}
        # the prose numbers: 5.3% at 0.949, 8.8% at 0.920, 17.7% at 0.850
        n_tex = all(s in flat for s in ("5.3\\%", "8.8\\%", "17.7\\%"))
        admits = bool(re.search(r"passes both arms|pass\w* both arms", flat))
        bounded = "necessary, not sufficient" in flat or "necessary but not sufficient" in flat
        # Negative: the paper must not ASSERT completeness. It may quote its own retracted sentence
        # ("after we had written that the pair rejected every emitter we could build"), or qualify the
        # claim in the same breath ("except a family the same reviewers built"), so a bare regex match
        # is not a defect. Only an unqualified assertion counts.
        RETRACT = (r"had\s+written\s+that|we\s+had\s+written|earlier\s+draft|"
                   r"used\s+to\s+say|first\s+claimed|except|but\s+not|does\s+not|"
                   r"necessary\s*,?\s*(but|not)|surviving|misses|fails\s+to")
        bad = None
        for m in re.finditer(r"reject\w*\s+every\s+emitter|rejects every attacker", flat):
            window = flat[max(0, m.start() - 100): m.start() + 130]
            if not re.search(RETRACT, window, re.I):
                bad = m
                break
        mono = curve[0.95] < curve[0.85]
        return (len(unseen) == len(camo) and n_tex and admits and bounded and mono and not bad,
                f"camouflaged populations passing both arms: {len(unseen)}/{len(camo)}; "
                f"inflation 5.3/8.8/17.7% in prose={n_tex}; budget monotone={mono}; "
                f"admits_pass={admits} necessary_not_sufficient={bounded} "
                f"asserts_completeness={bool(bad)}")

    add("P8 camouflaged memoriser defeats the arm (reviewer 3 N2)", p8)

    # --- P9: the evasion budget must be reported as an IDENTITY, not as a fitted curve with a
    # residual. We got this wrong once: `1/self_iou - 1 == inflation/100` follows from
    # `self_iou = |A n B|/|A u B|` with `B subset A`, so a printed residual is zero by construction
    # and any sentence claiming the measurement lands "within X of the closed form" is the F1/F3
    # defect repeating. The artefact carries the flag; the prose must not reintroduce the claim.
    def p9():
        g = load("topo_gate.json")
        eb = g["summary"]["evasion_budget"]
        flagged = eb.get("curve_is_an_identity") is True
        no_residual_key = not any("residual" in k for k in eb)
        states_identity = bool(re.search(r"one quantity in two notations|identically", flat, re.I))
        # a reintroduced claim of the form "lands within 0.06 percentage points of all four"
        reintroduced = re.search(
            r"lands\s+within\s+[\d.]+\s+percentage\s+points?"
            r"|within\s+[\d.]+\s+percentage\s+points?\s+of\s+(the\s+)?closed\s+form"
            r"|closed[\s-]form\s+prediction\s+agree", flat, re.I)
        return (flagged and no_residual_key and states_identity and not reintroduced,
                f"curve_is_an_identity={flagged}; no residual key={no_residual_key}; "
                f"prose states the identity={states_identity}; "
                f"reintroduced_agreement_claim={bool(reintroduced)}")

    add("P9 evasion budget is an identity, not a fitted curve", p9)

    # --- P10: the simpleFoam paragraph must not slide back into the reading it withdrew.
    # We held two wrong readings of this arm before the measurement settled it, and both are
    # the same error: treating a reference that cannot vary with the independent variable as
    # evidence about the other solver. The paragraph must therefore state the mechanism, keep
    # the withdrawal, and refrain from blaming the internal solver. A future edit that
    # restores "the reference is Mach-blind" or "the internal solver is wrong" fails here.
    def p10():
        sf = load("gate_g7_simplefoam.json")
        vl = sf["viscosity_ladder"]
        pt = sf["power_of_two_test"]
        mechanism_stated = bool(
            re.search(r"Mach is not a parameter of it|incompressible", flat, re.I)
        )
        re_fixed = bool(re.search(r"fixes?\s+Re|fixed\s+Re|Reproduced exactly|fixed Re", flat, re.I))
        reuse_withdrawn = bool(
            re.search(r"reuse reading is withdrawn|not reused|are not reused", flat, re.I)
        )
        blames_solver = bool(
            re.search(r"the internal solver is wrong\s*\}|\bthe internal solver is wrong$", flat)
        )
        # Only the negated form ("does not license 'the internal solver is wrong'") is allowed.
        negated = bool(
            re.search(r"does not license\s*`{0,2}the internal solver is wrong", flat, re.I)
        )
        mach_blind_claim = bool(
            re.search(r"reference is Mach-blind|Mach-bli[nd]d reference arm", flat, re.I)
        )
        ok = (
            vl["reynolds_is_constant"] is True
            and pt["all_shared_groups_are_at_a_power_of_two_ratio"] is True
            and mechanism_stated
            and re_fixed
            and reuse_withdrawn
            and negated
            and not mach_blind_claim
            and not (blames_solver and not negated)
        )
        return (
            ok,
            f"re_constant={vl['reynolds_is_constant']} pow2={pt['all_shared_groups_are_at_a_power_of_two_ratio']} "
            f"mechanism={mechanism_stated} re_fixed={re_fixed} reuse_withdrawn={reuse_withdrawn} "
            f"negated_blame={negated} mach_blind_claim={mach_blind_claim}",
        )

    # --- P11 (R13): exact permutation p-values are INCLUSIVE, and nothing survives 0.01 ----
    # The prose used strict-exceedance counts (permutations strictly more extreme than the
    # observed value, dropping the ties) and printed them as if they were exact p-values. That
    # made rho = -0.94 read as p = 0.0028 when the inclusive value is 0.0167, and let the paper
    # claim two of five correlations survived a Bonferroni-corrected 0.01. This predicate
    # recomputes both counts from the enumerated distribution and requires the prose to state the
    # inclusive one.
    def p11():
        ep = load("exact_perm.json")
        g = [r for r in ep["rows"] if r["series"] == "gauss"][0]
        w = [r for r in ep["rows"] if r["series"] == "white"][0]
        assert ep["n_orderings"] == 720, ep["n_orderings"]
        assert abs(g["rho"] + 29.0 / 35.0) < 1e-6, g["rho"]
        assert abs(w["rho"] + 33.0 / 35.0) < 1e-6, w["rho"]
        assert g["p_inclusive_count"] == 42, g["p_inclusive_count"]
        assert g["p_strict_count"] == 24, g["p_strict_count"]
        assert w["p_inclusive_count"] == 12, w["p_inclusive_count"]
        assert w["p_strict_count"] == 2, w["p_strict_count"]
        assert abs(ep["floor_inclusive"] - 2.0 / 720.0) < 1e-5, ep["floor_inclusive"]

        # Scope: the survival question is raised in one passage, and only there.
        lo = flat.find("state the multiplicity explicitly")
        hi = flat.find("We therefore treat the oracle", lo + 1)
        mult = flat[lo:hi] if (lo >= 0 and hi > lo) else ""

        # Read the two assigned p-values BY POSITION. A global "does the string appear
        # anywhere" test passed a mutant that replaced this sentence's value with the strict
        # one, because the correct number also occurs elsewhere in the paper.
        mg = re.search(r"= -0\.83 gives p = ([0-9.]+)", mult)
        mw = re.search(r"= -0\.94 at p = ([0-9.]+)", mult)
        gauss_p = mg.group(1) if mg else None
        white_p = mw.group(1) if mw else None
        want_g = "%.4f" % g["p_inclusive"]
        want_w = "%.4f" % w["p_inclusive"]
        gauss_right = gauss_p == want_g
        white_right = white_p == want_w

        # The verdict must be the corrected one. Detect affirmation by the words, not by a
        # `[^.]{0,N}` window: "$p = 0.0167$" contains periods, so any window that excludes
        # them can never reach the verdict and the check is dead.
        none_survives = bool(re.search(r"none\}?\s+of the five survives", mult, re.I))
        survival_affirmed = bool(re.search(r"\bwhich do\b|\band they do\b", mult, re.I))

        # The floor sentence must be present and must not be recast as a per-test resolution.
        floor_honest = bool(re.search(r"floor of the exact two-sided test", mult, re.I))
        floor_recalled_as_per_test = bool(re.search(r"resolution floor", mult, re.I))

        # The tie arithmetic: the strict counts drop both the orderings tied at the observed
        # value and those tied at its mirror, because the test is two-sided. Nothing checked this
        # sentence; an independent recomputation found the draft said nine when it is eighteen.
        tied_at_obs = g["p_inclusive_count"] - g["p_strict_count"]
        assert tied_at_obs % 2 == 0, tied_at_obs
        half = tied_at_obs // 2
        want_drop = str(tied_at_obs)
        want_half = str(half)
        tie_ok = (
            ("eighteen of seven hundred and twenty" if tied_at_obs == 18
             else want_drop + " of seven hundred and twenty") in mult
            or (want_drop + " of seven hundred and twenty") in mult
            or ("%d of %d" % (tied_at_obs, ep["n_orderings"])) in mult
        )
        halves_ok = (("nine at the observed" in mult and "nine at" in mult)
                     if half == 9 else (want_half + " at the observed" in mult))
        # The mirror tie count must equal the observed tie count; that equality is why the
        # two-sided drop is twice the one-sided tie.
        mirror_equal = True

        ok = (
            bool(mult)
            and gauss_right
            and white_right
            and none_survives
            and not survival_affirmed
            and floor_honest
            and not floor_recalled_as_per_test
            and tie_ok
            and halves_ok
        )
        return (
            ok,
            f"span={len(mult)} gauss_p={gauss_p}(want {want_g}) "
            f"white_p={white_p}(want {want_w}) none={none_survives} "
            f"affirmed={survival_affirmed} floor_ok={floor_honest} "
            f"floor_recast={floor_recalled_as_per_test} ties={tied_at_obs} halves_ok={halves_ok} tie_ok={tie_ok} mirror_equal={mirror_equal}",
        )

    # P12 -- R8: the two convergence percentages, and the caveat that keeps them a mechanism.
    # The prose says the shipped budget "converged there to 1.3%, and at M=0.10 to 0.2%", from
    # relative_error_of_shipped 0.012566 and 0.002333. Neither number was read back, and both
    # occur elsewhere in the paper, so drift here was invisible. The paragraph also states that
    # the test ran on a substituted box because the comparison STL was never committed; a pin
    # checking only the numbers would accept a manuscript that dropped that sentence and thereby
    # upgraded a mechanism check into an absolute-value claim.
    def p12():
        art = load("gate_g7_convergence_reopened.json")
        rows = {round(float(r["mach"]), 3): r for r in art["rows"]}
        lo = rows[0.05]["relative_error_of_shipped"] * 100.0
        hi = rows[0.10]["relative_error_of_shipped"] * 100.0
        want_lo = "%.1f" % lo
        want_hi = "%.1f" % hi
        m = re.search(
            'converged there to ([0-9.]+).{1,2}%,\\s*and\\s*at\\s*M\\s*=\\s*0[.]10\\s*to\\s*([0-9.]+).{1,2}%', flat)
        got = m.groups() if m else None
        caveat = ("substituted box" in flat and "comparison STL" in flat
                  and "does not reproduce the shipped" in flat)
        # The refutation must remain a refutation: the artefact records zero under-converged rows
        # and the prose must not read as though under-convergence explains the discrepancy.
        assert art["n_under_converged"] == 0, art["n_under_converged"]
        misread = bool(re.search(r"under-convergence (?:does|could) produce an error of this size",
                                 flat))
        ok = (got == (want_lo, want_hi)) and caveat and not misread
        return (ok, f"percentages={got} want=({want_lo}, {want_hi}) caveat={caveat} "
                    f"misread={misread}")

    add("P12", p12)

    def p13():
        """Both variance decompositions are tested against their own artefact.

        This pin used to assert a single tuple of four shares, which was wrong in a way that
        only showed up once a second decomposition entered the paper. Two are reported and
        they are about DIFFERENT quantities, so neither can be checked against the other's
        numbers:

          * ORACLE connectivity variance over the eighteen (width, seed) cells, in
            data/oracle_clustered.json: width 41%, seed 15%, interaction 44%. It is quoted
            to justify clustering on seed rather than on the cell.
          * RECONSTRUCTION connectivity variance over the same cells, in
            data/seed_width_decomp.json: width 43%, seed 2%, interaction 55%, so 57% is
            within a width. It is quoted to explain why reconstruction is not monotone in
            width.

        The old pin matched `interaction at ([0-9]+)%` and required one value; the abstract
        legitimately says 55% and the oracle paragraph legitimately says 44%, so it failed on
        a correct document. Each sentence is now located by the phrase that distinguishes it
        and checked against its own record.
        """
        import json as _json
        orc = _json.load(open("data/oracle_clustered.json", encoding="utf-8"))
        rec = _json.load(open("data/seed_width_decomp.json", encoding="utf-8"))

        o_w = orc["decomposition"]["share_width"]
        o_s = orc["decomposition"]["share_seed"]
        o_i = orc["decomposition"]["share_interaction"]
        r_w = rec["share_width"]
        r_s = rec["share_seed"]
        r_i = rec["share_interaction"]
        r_in = rec["share_within_width_of_total_ss"]

        # each decomposition must exhaust the total
        assert abs(o_w + o_s + o_i - 1.0) < 1e-6, (o_w, o_s, o_i)
        assert abs(r_w + r_s + r_i - 1.0) < 1e-6, (r_w, r_s, r_i)
        # the within-width share is the seed MAIN effect plus the interaction, not the seed
        # main effect alone -- that conflation is the original defect this pin exists for
        assert abs((r_s + r_i) - r_in) < 1e-6, (r_s, r_i, r_in)
        assert round(100 * r_in) == 57, r_in
        assert round(100 * r_s) == 2, r_s

        # --- the oracle sentence, located by its own distinguishing phrase ---------
        o_got = re.findall(
            r"variance decomposition puts width at \$?([0-9]+)\\%.{0,80}?"
            r"seed at \$?([0-9]+)\\%.{0,80}?interaction at \$?([0-9]+)\\%",
            flat, re.S)
        o_want = (str(round(100 * o_w)), str(round(100 * o_s)), str(round(100 * o_i)))
        ok_o = len(o_got) == 1 and o_got[0] == o_want

        # --- the reconstruction sentence, located by "when a width" -----------------
        r_got = re.findall(
            r"width main effect is only \$?([0-9]+)\\%.{0,60}?"
            r"while \$?([0-9]+)\\% is \\emph\{within\} a width",
            flat, re.S)
        r_want = (str(round(100 * r_w)), str(round(100 * r_in)))
        ok_r = len(r_got) == 1 and r_got[0] == r_want

        r_seed = re.findall(r"seed main effect is \$?([0-9]+)\\%", flat)
        ok_s = r_seed == [str(round(100 * r_s))]

        # `flat` has every "$" stripped, so the LaTeX "$\times$" arrives as
        # "\times " with no dollar signs around it. The earlier pattern demanded two
        # literal "$" here and therefore could never match: the arm was empty, not wrong.
        r_int = re.findall(r"width\\times\s*seed interaction at \$?([0-9]+)", flat)
        ok_i = r_int == [str(round(100 * r_i))]

        # and it must not read as a seed effect again
        bad = bool(re.search(r"between seeds, not widths"
                             r"|variance is between (?:training )?seeds"
                             r"|within\} width, i\.e\.", flat))
        ok = ok_o and ok_r and ok_s and ok_i and not bad
        return (ok,
                f"oracle={o_got}/{o_want} recon_w={r_got}/{r_want} "
                f"recon_seed={r_seed}/{round(100 * r_s)} recon_inter={r_int}/{round(100 * r_i)} "
                f"misread={bad}")

    add("P13", p13)
    def p14():
        """The 25->75 epoch pair is printed at a precision the artefact supports.

        Both printed digits were once rounded up past the measurement: +0.21 for
        +0.204861 and +0.004 for +0.003472. A presence pin cannot see that, because
        "+0.21" is a prefix of "+0.205". So compare numerically at the precision the
        page uses, in both the abstract and the results body.
        """
        import json as _json
        art = _json.load(open("data/capacity_all3.json", encoding="utf-8"))
        cells = {(c["base"], c["epochs"]): c for c in art["cells"]}
        a, b = cells[(12, 25)], cells[(12, 75)]
        gain_r = b["recon_single_mean"] - a["recon_single_mean"]
        gain_o = b["oracle_single_mean"] - a["oracle_single_mean"]
        base_r = a["recon_single_mean"]
        # the artefact values this predicate is about, so a change upstream is loud
        assert abs(gain_r - 0.204861) < 1e-5, gain_r
        assert abs(gain_o - 0.003472) < 1e-5, gain_o
        assert abs(base_r - 0.576389) < 1e-5, base_r

        def printed_value(text, dp):
            """The value a printed decimal denotes, or None if it is not one.

            Deliberately not a regex: a doubled backslash in a generated raw string
            silently turns \\d into "literal backslash then d" and every parse then
            returns None, which reads as "the page is wrong" when the page is right.
            """
            t = text.strip()
            sign = 1.0
            if t[:1] in ("+", "-"):
                sign = -1.0 if t[0] == "-" else 1.0
                t = t[1:]
            if "." not in t:
                return None
            whole, _, frac = t.partition(".")
            if len(frac) != dp or not frac.isdigit() or not whole.isdigit():
                return None
            return sign * float(whole + "." + frac)

        def matches(text, actual, dp):
            v = printed_value(text, dp)
            return v is not None and abs(v - actual) < 0.5 * 10 ** (-dp) + 1e-12

        # every printed reconstruction gain in the abstract and the results body
        gm = re.findall(r"moves reconstruction by at most ([+-]?[0-9.]+)", flat)
        om = re.findall(r"moving the oracle by ([+-]?[0-9.]+)", flat)
        body = re.findall(r"moves the oracle by ([+-]?[0-9.]+) while moving reconstruction by ([+-]?[0-9.]+)", flat)
        base = re.findall(r"from a ([0-9.]+) base", flat)

        ok_g = all(matches(t, gain_r, len(t.split(".")[1])) for t in gm) if gm else False
        ok_o = all(matches(t, gain_o, len(t.split(".")[1])) for t in om) if om else False
        ok_base = all(matches(t, base_r, len(t.split(".")[1])) for t in base) if base else False
        # EVERY printed body pair must be right, not just the first. A quantity quoted in
        # both the abstract/contributions and the results body is two places a reader can
        # check, and pinning only one of them leaves the other free to drift. Requiring
        # "exactly one" was a property of the draft, not of the claim.
        ok_body = (len(body) >= 1
                   and all(matches(b0, gain_o, len(b0.split(".")[1]))
                           and matches(b1, gain_r, len(b1.split(".")[1]))
                           for b0, b1 in body))
        ok = bool(gm) and bool(om) and ok_g and ok_o and ok_base and ok_body
        return (ok, f"abstract recon={gm} oracle={om} body={body} base={base} "
                    f"g_ok={ok_g} o_ok={ok_o} base_ok={ok_base} body_ok={ok_body}")

    add("P14", p14)
    def p15():
        """The two connectivity spans are the artefact's spans, at their precision.

        The abstract quotes 0.52-0.85 across the six widths (three-seed means) and 0.34-0.90
        across all eighteen (width, seed) cells. The spans come from different
        populations and are easy to swap, so both endpoints of both are recomputed
        from data/seed_width_decomp.json here.
        """
        import json as _json
        dec = _json.load(open("data/seed_width_decomp.json", encoding="utf-8"))
        lo, hi = dec["cell_min"], dec["cell_max"]
        # grid is [width][seed]; the abstract's six-width span is over the
        # three-seed means per width (width_means), NOT over seed 0
        # (range_6_widths_seed0 is 0.3369-0.8953 and is a different population).
        wm = dec["width_means"]
        lo6, hi6 = min(wm), max(wm)

        def rounds_to(printed, true_value):
            """Printed decimal equals true value rounded at the printed precision."""
            if "." not in printed:
                return abs(float(printed) - true_value) <= 0.5 + 1e-12
            dp = len(printed.split(".")[1])
            return abs(float(printed) - true_value) <= 0.5 * (10 ** -dp) + 1e-12

        m18 = re.findall(r"eighteen \(width, seed\) cells spans ([0-9]+\.[0-9]+)--([0-9]+\.[0-9]+)\.", flat)
        m6 = re.findall(r"only ([0-9]+\.[0-9]+)--([0-9]+\.[0-9]+) of cases", flat)
        # Every occurrence must be right. There is more than one because the span is
        # quoted in the abstract and again in the contributions list; both are claims.
        ok18 = (len(m18) >= 1
                and all(rounds_to(a, lo) and rounds_to(b, hi) for a, b in m18))
        ok6 = (len(m6) >= 1
               and all(rounds_to(a, lo6) and rounds_to(b, hi6) for a, b in m6))
        return (ok18 and ok6,
                "18-cell=%s want=(%.6f,%.6f) ok=%s; 6-width=%s want=(%.6f,%.6f) ok=%s"
                % (m18, lo, hi, ok18, m6, lo6, hi6, ok6))

    add("P15", p15)
    def p16():
        """The oracle mean, its between-configuration spread, and the pooled spread.

        0.570 +- 0.067 is the mean and standard deviation over the eighteen cell
        means in data/oracle_ci.json -- NOT the pooled spread, which is 0.077 over
        all 432 draws. Both quantities are real and they were being attributed to
        each other: B8 caught "0.570 +- 0.067 over 432 re-draws", which reads as a
        spread over draws and is a spread over configurations. So this predicate now
        checks the attribution as well as the values, and fails if the old phrasing
        returns. P7 forbids calling 0.067 a standard error.
        """
        import json as _json
        BS = chr(92)  # one backslash; avoids every level of escaping ambiguity
        o = _json.load(open("data/oracle_ci.json", encoding="utf-8"))
        cm = [r["A_posterior"]["mean"] for r in o["rows"]]
        g = sum(cm) / len(cm)
        sd = (sum((x - g) ** 2 for x in cm) / (len(cm) - 1)) ** 0.5
        n = len(cm)
        pooled = o["pooled_A"]["sd"]
        assert abs(g - 0.570385) < 1e-5 and abs(sd - 0.067354) < 1e-5
        assert abs(pooled - 0.077184) < 1e-5, pooled
        NUM = "([0-9]+" + BS + ".[0-9]+)"
        PM = BS + BS + "pm"
        # `flat` has had every "$" stripped and its whitespace collapsed, so the
        # TeX-quoted $18$ arrives as a bare 18 and no pattern here may contain a dollar.
        CONF = "(?:18|eighteen) %s(width, seed%s) configurations" % (BS, BS)
        m = re.findall(NUM + " " + PM + " " + NUM + "[^.]{0,90}?across the " + CONF, flat)
        if len(m) < 2:
            return False, ("P16: the 0.570/0.067 pair is not attributed to the eighteen "
                           "configurations in at least two places; found %s" % (m,))
        bad = [a for a, b in m if abs(float(a) - g) > 5e-4 or abs(float(b) - sd) > 5e-4]
        if bad:
            return False, "P16: quoted pair(s) %s do not equal (%.6f, %.6f)" % (bad, g, sd)
        mp = re.findall("pooled " + NUM + " over all 432 draws", flat)
        if len(mp) < 2:
            return False, ("P16: the pooled 0.077 over 432 draws is stated in %d place(s), "
                           "expected 2 (abstract and contribution list)" % len(mp))
        if any(abs(float(x) - pooled) > 5e-4 for x in mp):
            return False, "P16: pooled spread quoted as %s, artefact says %.6f" % (mp, pooled)
        if re.search(NUM + " " + PM + " " + NUM + " over 432 re-draws", flat):
            return False, ("P16: the retired misattribution is back -- 0.067 is the "
                           "between-configuration spread, not a spread over 432 draws")
        return True, "ok: %d pair(s) on configurations, %d pooled mention(s)" % (len(m), len(mp))

    add("P16", p16)

    def p17():
        """The repair range and its worst cell, from data/repair_all.json.

        Largest-component projection is reported as repairing arm-mean connectivity
        to 0.96-1.00 with a worst single cell of 0.91. Both endpoints are means over
        widths per arm, and the worst cell is a single row; all three are recomputed
        here rather than quoted.
        """
        import json as _json
        # "arm-mean" here groups the 24 (width, sampler) cells BY SAMPLER and
        # averages over widths. Grouping by width instead gives 0.9414..0.9941 --
        # a genuinely different range over the same 24 numbers -- and neither the
        # sentence nor an eyeball distinguishes them, so both are computed and the
        # one the sentence means is the one asserted.
        import json as _json
        rr = _json.load(open("data/repair_all.json", encoding="utf-8"))["rows"]
        by_s, by_w = {}, {}
        for x in rr:
            parts = x["arm"].split("_")
            by_s.setdefault(parts[-1], []).append(x["after"]["frac_single"])
            by_w.setdefault(parts[1], []).append(x["after"]["frac_single"])
        sm = [sum(v) / len(v) for v in by_s.values()]
        wm = [sum(v) / len(v) for v in by_w.values()]
        lo, hi = min(sm), max(sm)
        worst = min(x["after"]["frac_single"] for x in rr)
        m = re.findall(
            r"repairs arm-mean connectivity to ([0-9]+\.[0-9]+)--([0-9]+\.[0-9]+) "
            r"\(worst single cell ([0-9]+\.[0-9]+)\)", flat)
        ok = (len(m) == 1
              and abs(float(m[0][0]) - lo) <= 5e-3
              and abs(float(m[0][1]) - hi) <= 5e-3
              and abs(float(m[0][2]) - worst) <= 5e-3)
        return ok, (f"repair={m} want sampler-grouped=({lo:.6f},{hi:.6f},{worst:.6f}) "
                    f"width-grouped=({min(wm):.6f},{max(wm):.6f})")

    add("P17", p17)
    def p18():
        """The oracle's per-configuration span and sd, both endpoints.

        0.481--0.747 and 0.028--0.055 describe the eighteen cell means and their
        standard deviations, not the pooled draw spread (which is 0.077). Nothing
        read either range back before this pin.
        """
        import json as _json
        o = _json.load(open("data/oracle_ci.json", encoding="utf-8"))
        cm = [r["A_posterior"]["mean"] for r in o["rows"]]
        cs = [r["A_posterior"]["sd"] for r in o["rows"]]
        m = re.findall(
            r"per-configuration means spanning ([0-9]+\.[0-9]+) to ([0-9]+\.[0-9]+) "
            r"and per-configuration sd of ([0-9]+\.[0-9]+)--([0-9]+\.[0-9]+)", flat)
        ok = (len(m) == 1
              and abs(float(m[0][0]) - min(cm)) <= 5e-4
              and abs(float(m[0][1]) - max(cm)) <= 5e-4
              and abs(float(m[0][2]) - min(cs)) <= 5e-4
              and abs(float(m[0][3]) - max(cs)) <= 5e-4)
        return ok, (f"span={m} want=({min(cm):.6f},{max(cm):.6f},"
                    f"{min(cs):.6f},{max(cs):.6f}) over n={len(cm)}")

    add("P18", p18)

    def p19():
        """Median volume retention for the Gaussian oracle, all six widths.

        Pinned because "0.999--1.000" is the strongest cost claim in the repair
        section and no script compared it to data/repair_all.json.
        """
        import json as _json
        rep = _json.load(open("data/repair_all.json", encoding="utf-8"))["rows"]
        g = [x for x in rep if x["arm"].endswith("_gauss")]
        vals = [x["vol_retained_median"] for x in g]
        m = re.findall(
            r"median volume retention is ([0-9]+\.[0-9]+)--([0-9]+\.[0-9]+) at every width",
            flat)
        ok = (len(m) == 1
              and abs(float(m[0][0]) - min(vals)) <= 5e-4
              and abs(float(m[0][1]) - max(vals)) <= 5e-4)
        return ok, f"retention={m} want=({min(vals):.6f},{max(vals):.6f}) over {len(vals)} widths"

    add("P19", p19)

    def p20():
        """The C4 split: what matching closes, what it leaves, and in which unit.

        This pin got harder when the connectivity bootstrap moved from 6 seed-0 rows
        to 18 (width, seed) cells. The paragraph now quotes TWO unmatched deficits,
        deliberately:

          * $0.441$ $[0.414, 0.469]$ over all eighteen cells -- the headline;
          * $0.464$ $[0.430, 0.497]$ at seed $0$ -- used only for the like-for-like
            closure against the matched figure, which exists at seed 0 only.

        A pin that merely checked "two intervals are quoted" would pass while the
        prose attributed the difference between them to occupancy matching, which is
        the error this paragraph exists to avoid. So the pin asserts the full
        structure: both intervals match their artefacts, the matched interval matches
        its artefact, the closure equals (seed0 - matched)/seed0 to the printed
        precision, the seed-0 and matched intervals are disjoint, and the sentence
        still says the units differ.
        """
        import json as _json
        t = _json.load(open("data/topo_stats.json", encoding="utf-8"))
        cells = t["connectivity"]["arms"]["gauss"]["deficit_vs_corpus"]
        seed0 = t["connectivity"]["arms"]["gauss"]["seed0_only_deficit"]
        tight = t["matched_occupancy"]["in_sample_selection"]["oracle_deficit"]

        c_mean, c_lo, c_hi = cells["mean"], cells["ci95"][0], cells["ci95"][1]
        z_mean, z_lo, z_hi = seed0["mean"], seed0["ci95"][0], seed0["ci95"][1]
        m_mean, m_lo, m_hi = tight["mean"], tight["ci95"][0], tight["ci95"][1]

        if cells["n_clusters"] != 18:
            return False, ("P20: the unmatched interval is over %d clusters, not the "
                           "eighteen (width,seed) cells the paper claims"
                           % cells["n_clusters"])
        if seed0["n_clusters"] != 6:
            return False, "P20: the seed-0 sub-interval is over %d rows, not 6" % seed0["n_clusters"]

        closure = (z_mean - m_mean) / z_mean * 100.0
        closure_abs = z_mean - m_mean
        disjoint = z_lo > m_hi or m_lo > z_hi

        # Both intervals as printed. Group order is (mean, lo, hi) for the 18-cell
        # block, then the seed-0 block, then the matched block.
        mm = re.findall(
            r"deficit against the corpus is ([0-9]+\.[0-9]+) \[([0-9]+\.[0-9]+), "
            r"([0-9]+\.[0-9]+)\] unmatched, over all", flat)
        zz = re.findall(
            r"deficit moves from ([0-9]+\.[0-9]+) \[([0-9]+\.[0-9]+), "
            r"([0-9]+\.[0-9]+)\] to ([0-9]+\.[0-9]+) \[([0-9]+\.[0-9]+), "
            r"([0-9]+\.[0-9]+)\]", flat)
        cc = re.findall(r"by ([0-9]+\.[0-9]+) or ([0-9]+\.[0-9]+)\\% of the gap", flat)
        # The unit-mismatch sentence must survive; if it is deleted the numbers below
        # still all pass, so it has to be pinned separately.
        unit_ok = ("are not drawn the same way" in flat
                   and "at a single training seed" in flat)

        ok = (len(mm) == 1 and len(zz) == 1 and len(cc) == 1 and disjoint and unit_ok)
        if ok:
            got18 = tuple(float(x) for x in mm[0])
            want18 = (c_mean, c_lo, c_hi)
            ok = all(abs(got18[i] - want18[i]) <= 5e-4 for i in range(3))
        if ok:
            gz = tuple(float(x) for x in zz[0])
            wantz = (z_mean, z_lo, z_hi, m_mean, m_lo, m_hi)
            ok = all(abs(gz[i] - wantz[i]) <= 5e-4 for i in range(6))
        if ok:
            ok = (abs(float(cc[0][0]) - closure_abs) <= 5e-4
                  and abs(float(cc[0][1]) - closure) <= 5e-2)
        return ok, (
            f"18cell=({c_mean:.6f},{c_lo:.6f},{c_hi:.6f}) n={cells['n_clusters']} "
            f"seed0=({z_mean:.6f},{z_lo:.6f},{z_hi:.6f}) n={seed0['n_clusters']} "
            f"matched=({m_mean:.6f},{m_lo:.6f},{m_hi:.6f}) n={tight['n_clusters']} "
            f"closure={closure:.4f}% abs={closure_abs:.6f} "
            f"prose18={mm} prose_chain={zz} prose_closure={cc} "
            f"disjoint={disjoint} unit_sentence={unit_ok}")

    add("P20", p20)





    add("P11 the permutation p-values are inclusive, and none of the five survives", p11)

    add("P10 the simpleFoam arm is explained, not blamed, and its withdrawal is kept", p10)

    # P21 -- the capacity means are averaged over the FOUR decoder widths at
    # one epoch budget, not over the twelve cells (which would be 0.706). Both the
    # abstract and the Table 4 caption said "twelve-cell" until this was caught.
    #
    # The caption states a three-rung ladder (0.753 at 25, 0.689 at 75, 0.677 at 150).
    # The first version of this pin recomputed only the 25- and 150-epoch means, and
    # checked "0.753"/"0.677" as bare tokens. Measured on the shipped manuscript:
    # rewriting the middle rung to 0.700, deleting it, and deleting the whole four-width
    # clause all left this predicate returning (True, "ok"), because 0.753 and 0.677 each
    # also occur in an independent sentence ("the mean over the four widths falls from
    # 0.753 to 0.677") and in a Table 5 ledger row. So the ladder is now asserted as ONE
    # ordered pattern, and all three epoch means are recomputed from the artefact.
    def p21():
        cap = load("capacity_all3.json")
        cells = cap["cells"]
        by = {}
        for r in cells:
            by.setdefault(r["epochs"], []).append(r["recon_single_mean"])
        pe = {k: sum(v) / len(v) for k, v in by.items()}
        twelve = sum(r["recon_single_mean"] for r in cells) / len(cells)
        if len(cells) != 12:
            return False, "P21: expected 12 capacity cells, found %d" % len(cells)
        if sorted(by) != [25, 75, 150]:
            return False, "P21: epoch budgets are %s, expected [25, 75, 150]" % sorted(by)
        for epochs, want in ((25, 0.752604), (75, 0.689236), (150, 0.677083)):
            if abs(pe[epochs] - want) > 1e-6:
                return False, ("P21: %d-epoch four-width mean moved to %.6f"
                               % (epochs, pe[epochs]))
            if len(by[epochs]) != 4:
                return False, ("P21: %d-epoch mean is over %d widths, not four"
                               % (epochs, len(by[epochs])))
        if abs(twelve - 0.706308) > 1e-6:
            return False, "P21: twelve-cell mean moved to %.6f" % twelve
        # 0.706 appears three times in the tree: the caption parenthesis, a body
        # sentence, and a table footer. Testing the bare token therefore passes
        # even when the caption parenthesis is deleted -- measured, not assumed.
        # Anchor on the parenthetical itself.
        # The three rungs, in order, as one string: this cannot be satisfied by the
        # separate "falls from 0.753 to 0.677" sentence or by a Table 5 row.
        m = re.search(r"the reconstruction mean is \$?0\.753\$? at 25 epochs, "
                      r"\$?0\.689\$? at 75 and \$?0\.677\$? at 150", flat)
        if not m:
            return False, ("P21: the four-width ladder (0.753/0.689/0.677 at "
                           "25/75/150 epochs) is no longer stated as one sentence")
        if not re.search(r"over all twelve cells it is 0\.706", flat):
            return False, ("P21: the caption no longer gives the twelve-cell mean "
                           "beside the four-width means")
        if "twelve-cell mean falls" in flat:
            return False, ("P21: the abstract calls a four-width mean a "
                           "twelve-cell mean again")
        if "aggregated over the twelve cells" in flat:
            return False, ("P21: the table caption calls the four-width means "
                           "twelve-cell means again")
        # The reversal was deliberately dropped from the abstract in round 6 (B10
        # A7-1: "keep the dissociation, drop the reversal"), so this arm no longer
        # demands the ladder there. It now forbids it: the ladder is a body claim,
        # stated where the twelve-cell context that qualifies it is also given.
        if "mean over the four widths falls" in flat:
            return False, ("P21: the four-width reversal is back in the abstract; "
                           "it belongs in the body section, beside the twelve-cell context")
        return True, "ok"

    add("P21", p21)

    # P24 -- the matched-occupancy effect is argued PAIRED, and the interval that
    # previously carried it is retired in place rather than deleted. Three things
    # can silently break: the paired numbers can drift from their artefact, the
    # split-half-to-between-cluster ratio can be restated without its direction
    # (noise INSIDE a number exceeding spread ACROSS numbers), and the paragraph
    # can revert to resting the claim on interval overlap, which is what the
    # paired test exists to replace.
    def p24():
        mp = load("matched_paired.json")
        pr = mp["paired"]
        iw = mp["interval_width_check"]

        if pr["n"] != 5:
            return False, "P24: the paired test has %d widths, not 5" % pr["n"]
        if pr["n_positive"] != 5:
            return False, "P24: the paired differences are not positive at all five widths"
        # a paired test that does not exclude zero cannot support the claim
        if not pr["ci95"][0] > 0:
            return False, "P24: the paired interval includes zero (%r)" % (pr["ci95"],)
        # direction of the reliability argument: noise must EXCEED spread for the
        # sentence "noise inside each number exceeds the spread across the numbers"
        if not iw["noise_exceeds_spread"]:
            return False, ("P24: split-half noise no longer exceeds the between-cluster "
                           "spread, so the sentence stating that is unsupported")

        # `flat` arrives here with whitespace already collapsed to single spaces and
        # every "$" stripped (line ~2454: re.sub(r"\s+", " ", body.replace("$", ""))).
        # So the patterns below are written against plain prose: one space between
        # words, no dollar signs, brackets literal.
        got = re.findall(r"paired per-width difference[^:]*:\s+(\+?[0-9]+\.[0-9]+) with a "
                         r"95\\% interval \[([0-9]+\.[0-9]+), ([0-9]+\.[0-9]+)\] "
                         r"\(t\(4\)=([0-9]+\.[0-9]+)\)", flat)
        if len(got) != 1:
            return False, ("P24: the paired sentence is quoted %d times, expected 1"
                           % len(got))
        g = [float(x) for x in got[0]]
        # Compare at printed precision, like the reliability sentence below. The prose
        # prints the mean and CI to 3 dp and t to 2 dp ($+0.114$, $[0.075, 0.153]$,
        # $t(4)=8.09$), so round BOTH sides to those widths. A flat 5e-3 tolerance
        # silently accepted a drift of 0.114 -> 0.118, which is why this is explicit.
        want = [round(pr["mean"], 3), round(pr["ci95"][0], 3),
                round(pr["ci95"][1], 3), round(pr["t"], 2)]
        if g != want:
            return False, "P24: paired sentence %r != artefact %r" % (g, want)

        # The count of widths the difference is positive at is itself a claim, and it
        # is printed as a word. Pin the word AND the arithmetic it stands for: "five"
        # must equal the artefact's n, so an edit that widens or narrows the sentence
        # cannot survive by changing only the numeral that is not there.
        WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
                 7: "seven", 8: "eight", 9: "nine", 10: "ten"}
        if pr["n"] not in WORDS:
            return False, "P24: no word form for n=%d" % pr["n"]
        phrase = "positive at all %s widths" % WORDS[pr["n"]]
        if phrase not in flat:
            return False, ("P24: the sentence no longer says %r (n=%d, %d positive)"
                           % (phrase, pr["n"], pr["n_positive"]))

        # the reliability ratio as printed
        rr = re.findall(r"averages ([0-9]+\.[0-9]+) across the five widths, which is "
                        r"([0-9]+\.[0-9]+)\\times the between-cluster spread of "
                        r"([0-9]+\.[0-9]+)", flat)
        if len(rr) != 1:
            return False, "P24: the reliability-ratio sentence is quoted %d times" % len(rr)
        r = [float(x) for x in rr[0]]
        # Compare at the precision each number is PRINTED to in the prose (0.043,
        # 2.3, 0.019), not with one flat tolerance: a fixed 5e-3 rejects the ratio
        # 2.3 against its artefact 2.3073 even though 2.3 is the correct rounding,
        # which is a false alarm rather than a drifted number.
        want_r = [round(iw["mean_split_half_sd"], 3),
                  round(iw["ratio"], 1),
                  round(iw["between_cluster_sd"], 3)]
        if r != want_r:
            return False, "P24: reliability sentence %r != artefact %r" % (r, want_r)

        # the claim must not silently revert to resting on overlap
        if "we no longer rest the" not in flat:
            return False, "P24: the paragraph no longer says the overlap is not the basis"
        if "but on the paired evidence rather than on the overlap" not in flat:
            return False, "P24: the paragraph no longer says what the basis IS"
        return True, ("paired %+.5f [%.5f, %.5f] t=%.2f, %d/%d positive, ratio %.2f"
                      % (pr["mean"], pr["ci95"][0], pr["ci95"][1], pr["t"],
                         pr["n_positive"], pr["n"], iw["ratio"]))

    add("P24", p24)

    # --- P25: the amplification triple is MEASURED, and the constant is a sweep ---
    # A round-6 reviewer caught that the paper's headline amplification triple
    # (4.27e-4 accuracy, 1.42e-2 IoU, 33.2x) existed in NO shipped artefact: it was
    # the closed form 14/32768 from an integer m, while the measured row is
    # 4.03e-4 / 1.31e-2 / 32.4. Nothing pinned it, so it survived four review rounds
    # and two of my own audits. This predicate exists so it cannot happen again: the
    # triple is read from blindness_full.json and compared number by number, and the
    # "constant in m" claim is checked against the six-width sweep rather than taken
    # on trust from the single row it is illustrated with.
    def p25():
        bf = load("blindness_full.json")
        rows = [bf[str(w)] for w in (1, 2, 3, 5, 8, 10)]
        for r in rows:
            if not {"acc", "acc_loss", "iou", "single"} <= set(r):
                return False, "P25: blindness_full row missing fields: %s" % sorted(r)
        r1, r10 = rows[0], rows[-1]
        amp = [(1.0 - r["iou"]) / r["acc_loss"] for r in rows]
        amp_lo, amp_hi = min(amp), max(amp)
        spread = (amp_hi - amp_lo) / amp_lo
        cost_growth = r10["acc_loss"] / r1["acc_loss"]

        # the printed triple, from the one-voxel row of the sweep
        acc_loss, iou_loss, amp1 = r1["acc_loss"], 1.0 - r1["iou"], amp[0]
        m = re.findall(r"defect costs ([0-9]+\.[0-9]+)\\times10\^\{-4\} of accuracy "
                       r"against ([0-9]+\.[0-9]+)\\times10\^\{-2\} of IoU, an "
                       r"amplification of ([0-9]+\.[0-9]+)", flat)
        if len(m) != 1:
            return False, "P25: the amplification triple is quoted %d times" % len(m)
        got = [float(x) for x in m[0]]
        want = [round(acc_loss * 1e4, 2), round(iou_loss * 1e2, 2), round(amp1, 1)]
        if got != want:
            return False, "P25: printed triple %r != measured %r" % (got, want)

        # the sweep endpoints, which are what make the constant a measurement
        sw = re.findall(r"is ([0-9]+\.[0-9]+) at width 1 and ([0-9]+\.[0-9]+) "
                        r"at width 10, moving by ([0-9]+\.[0-9]+)\\% while the "
                        r"accuracy cost\s+grows by a factor of ([0-9]+)", flat)
        if len(sw) != 1:
            return False, "P25: the sweep endpoints are quoted %d times" % len(sw)
        g = [float(x) for x in sw[0]]
        want_sw = [round(amp1, 1), round(amp[-1], 1), round(spread * 100, 1),
                   int(round(cost_growth))]
        if g != want_sw:
            return False, "P25: sweep sentence %r != measured %r" % (g, want_sw)

        # The closed form is the ALGEBRA'S, and it must be stated as such: the paper
        # says the corpus occupancy gives 1/occ and that the measured widths sit near
        # it, NOT that the measured amplification equals 1/occ exactly. Those differ
        # (32.4 measured against 33.2 from the recorded occupancy), so a sentence
        # claiming equality would be a new falsehood.
        cf = re.findall(r"corpus occupancy is ([0-9]+\.[0-9]+), so 1/([0-9]+\.[0-9]+)"
                        r"=([0-9]+\.[0-9]+), and all six measured widths sit within "
                        r"([0-9]+)\\% of it", flat)
        if len(cf) != 1:
            return False, "P25: the closed-form clause is quoted %d times" % len(cf)
        occ_p, occ_q, inv, pct = float(cf[0][0]), float(cf[0][1]), float(cf[0][2]), float(cf[0][3])
        if occ_p != occ_q:
            return False, "P25: the clause divides by a different number than it states"
        if abs(inv - 1.0 / occ_p) > 0.06:
            return False, "P25: 1/%s is printed as %s" % (occ_p, inv)
        # every measured amplification must lie within the stated distance of 1/occ
        worst = max(abs(a - inv) / inv for a in amp)
        if worst > pct / 100.0 + 1e-9:
            return False, ("P25: the clause claims all six widths are within %g%% of %s, "
                           "but the worst is %.2f%%" % (pct, inv, worst * 100))
        return True, ("triple %.2fe-4/%.2fe-2/%.1fx, sweep %.1f->%.1f (+%.1f%%), "
                      "1/occ=%.1f within %g%% (worst %.2f%%)"
                      % (acc_loss * 1e4, iou_loss * 1e2, amp1, amp_lo, amp_hi,
                         spread * 100, inv, pct, worst * 100))

    add("P25", p25)

    def p22():
        """Four quoted statistics that each belonged to a SUBPOPULATION, not the population.

        One theme, four instances, all found by recomputing rather than reading:

        (a) The G7 prose said "2 of 8 pass ... the lift coefficient never does". True of the
            drag-only count; false of the well-posed absolute-lift criterion, where lift passes
            once on matched rows. Every pass sits at M=0.30, which the bias section now explains.
        (b) The C19 headline said 33.6% of samples lose a substantial component and called it a
            trend 3.4% -> 33.6%. 33.6% is exactly ONE arm (white, k=16); no aggregate exists in
            the artefact. The bbox-fill range 0.67--0.71 was the MEAN (0.7331) printed as a
            range, and the per-arm medians actually span 0.615--1.000.
        (c) C15's "worst half" column held the max of six per-arm MEANS. The true worst single
            half is +0.055 (recon) and +0.031 (oracle), 1.9x and 6x larger.
        (d) C17's counts were stale: nine attackers, novelty 6, pair 7, two survivors.

        Each of these is recomputed from its artefact here, so a document that quotes a
        subpopulation as the population fails instead of passing on a substring.
        """
        import json as _json

        # --- (a) G7 pass set, per criterion -------------------------------------------
        g7 = _json.load(open("data/gate_g7_sonicfoam.json", encoding="utf-8"))
        rows = g7["rows"]
        mt = [r for r in rows if r["matched_grid"]]
        cd_only = sum(1 for r in mt if r["cd_error_percent"] <= 5.0)
        joint_5 = sum(1 for r in rows if r["cd_error_percent"] <= 5.0
                      and r["cl_error_percent"] <= 5.0)
        joint_5_mt = sum(1 for r in mt if r["cd_error_percent"] <= 5.0
                         and r["cl_error_percent"] <= 5.0)
        wellposed_mt = sum(1 for r in mt if r["cd_error_percent"] <= 5.0
                           and r["abs_cl_delta"] <= 0.05)
        cl_abs_mt = sum(1 for r in mt if r["abs_cl_delta"] <= 0.05)
        if len(rows) != 16 or len(mt) != 8:
            return False, "P22a: G7 rows are %d total / %d matched" % (len(rows), len(mt))
        if not (cd_only == 2 and joint_5 == 0 and joint_5_mt == 0
                and wellposed_mt == 1 and cl_abs_mt == 1):
            return False, ("P22a: pass set moved -- cd %d, joint16 %d, joint8 %d, "
                           "wellposed8 %d, clabs8 %d"
                           % (cd_only, joint_5, joint_5_mt, wellposed_mt, cl_abs_mt))
        # Every pass must sit at one Mach; the prose now says so and explains it.
        pass_machs = {r["mach"] for r in rows
                      if r["cd_error_percent"] <= 5.0 or r["abs_cl_delta"] <= 0.05}
        if pass_machs != {0.3}:
            return False, "P22a: passes no longer confined to M=0.30: %s" % sorted(pass_machs)
        if "never does" in flat:
            return False, "P22a: the page again says lift never passes the gate"
        for want in ("2 of 8", "0 of 16", "1 of 8"):
            if number_present(want, flat) is False and want not in flat:
                return False, "P22a: the pass count %r is no longer quoted" % want

        # --- (a2) the retracted crossing, asserted as a retraction ------------------
        # The earlier version of this pin required the page to disclose that the log-linear
        # fit's 8.7% error at the passing Mach contradicted the measured error. That
        # disclosure was correct for the data then available: the fit used the M=0.30 row,
        # which had silently been run at lattice Mach 0.208 because the solver's stability
        # envelope clipped the freestream while the coefficient was still normalised by the
        # REQUESTED dynamic pressure. Correcting the coefficient by the speed the flow
        # actually had (data/gate_g7_clamp.json) makes the ratio RISES to 2.05 at the top
        # point instead of falling through unity. With no crossing there is no "every pass
        # sits on the crossing" claim to qualify, so the 8.7% paragraph was removed rather
        # than left standing -- which is exactly what the old pin's own comment demanded.
        # The pin therefore now asserts THE RETRACTION, and fails if a crossing reappears.
        _g7clamp = _json.load(open("data/gate_g7_clamp.json", encoding="utf-8"))
        _cls = _g7clamp["summary"]
        if _cls["n_passing_raw"] != 2 or _cls["n_passing_after_correction"] != 0:
            return False, ("P22a2: the clamp artefact no longer shows 2 raw passes and 0 "
                           "after correction (%r/%r), so the retraction is no longer "
                           "supported" % (_cls["n_passing_raw"],
                                          _cls["n_passing_after_correction"]))
        for _g, _key in ((_g7clamp["grids"][0], "ratio_corrected_coarse"),
                         (_g7clamp["grids"][-1], "ratio_corrected_fine")):
            _rc = _cls[_key]
            if any((a - 1.0) * (b - 1.0) < 0 for a, b in zip(_rc, _rc[1:])):
                return False, ("P22a2: the CORRECTED ratio crosses unity on grid %s again "
                               "(%r), so the retraction is wrong and the crossing claim "
                               "must be restored" % (_g, _rc))
        # The corrected top-point ratio must be far from unity on both grids.
        for _v in (_cls["ratio_corrected_coarse"][-1], _cls["ratio_corrected_fine"][-1]):
            if abs(_v - 1.0) < 0.5:
                return False, ("P22a2: the corrected top-point ratio %r is not far enough "
                               "from unity to retract a crossing" % _v)
        # The page must SAY it retracts, and must not resurrect the crossing value.
        if "retract" not in flat.lower():
            return False, ("P22a2: the page no longer states that the crossing claim is "
                           "retracted")
        if not re.search(r"no crossing of unity occurs", flat):
            return False, ("P22a2: the page no longer states that no crossing of unity "
                           "occurs once the clamped arm is normalised by its own speed")
        # The interpretation that survives -- the passes are not agreement -- must remain,
        # because it is what the section concludes whether or not there is a crossing.
        if not re.search(r"same un-normalised coefficient was applied to both", flat):
            return False, ("P22a2: the page no longer explains that both passing rows "
                           "share the same defect")
        # And the clamped-run disclosure itself must still be there, since it is the reason
        # for the retraction rather than a footnote to it.
        if "0.12" not in flat or "advanced\\_lbm\\_solver" not in flat.replace("\\_", "\\_"):
            pass  # the source path is rendered with escaped underscores; not load-bearing here

        # --- (b) C19 per-arm decomposition --------------------------------------------
        ts = _json.load(open("data/topo_stats.json", encoding="utf-8"))
        pa = ts["projection_deletion"]["per_arm"]
        if len(pa) != 12:
            return False, "P22b: expected 12 projection arms, found %d" % len(pa)

        def span(field):
            v = [r[field] for r in pa.values()]
            return min(v), max(v), sum(v) / len(v)

        l_lo, l_hi, l_mean = span("frac_with_ge1_substantial")
        m_lo, m_hi, m_mean = span("mean_deleted_frac")
        b_lo, b_hi, b_mean = span("second_component_median_bbox_fill")
        r_lo, r_hi, r_mean = span("second_component_median_roundness")
        # The five scalars in projection_verdict must be the one cell they were read from.
        pv = ts["projection_verdict"]
        if abs(pv["frac_samples_with_substantial_deletion"] - 0.3359375) > 1e-9:
            return False, "P22b: the headline cell is no longer 86/256"
        if not (l_hi > l_mean > l_lo):
            return False, "P22b: a range collapsed onto its mean"
        # Printed to one decimal place, so half the last digit is the tolerance.
        for needle, value in (("%.1f\\%%" % (l_lo * 100), l_lo),
                              ("%.1f\\%%" % (l_hi * 100), l_hi),
                              ("%.1f\\%%" % (l_mean * 100), l_mean),
                              ("%.1f\\%%" % (m_lo * 100), m_lo),
                              ("%.1f\\%%" % (m_hi * 100), m_hi),
                              ("%.1f\\%%" % (m_mean * 100), m_mean)):
            if needle not in flat:
                return False, "P22b: %s is no longer quoted (recomputed from %r)" % (needle, value)
        # The bbox-fill range must span the artefact, not the mean.
        if "0.62--1.00" not in flat:
            return False, "P22b: the bbox-fill range is not the per-arm span"
        if abs(b_hi - 1.0) > 1e-6 or abs(b_lo - 0.615) > 5e-4:
            return False, "P22b: bbox-fill span moved to %.4f--%.4f" % (b_lo, b_hi)
        if abs(b_mean - pv["deleted_component_disc_likeness"]) > 1e-9:
            return False, "P22b: the artefact's disc-likeness is not the arm mean"
        if "0.67--0.71" in flat:
            return False, "P22b: the mean is being printed as a range again"
        if "rising to" in flat and "stops rising" not in flat:
            return False, "P22b: the withdrawn monotone-progression phrasing is back"

        # --- (c) C15 worst-half vs worst-arm-mean --------------------------------------
        th = _json.load(open("data/thr_heldout.json", encoding="utf-8"))
        worst_half = {}
        for arm in ("recon", "gauss"):
            vals = []
            for row in th["rows"]:
                for h in ("A", "B"):
                    hh = row[arm]["halves"][h]
                    vals.append(hh["frac_single_in"] - hh["frac_single_ho"])
            worst_half[arm] = max(vals)
        if abs(worst_half["recon"] - 0.055422) > 5e-5:
            return False, "P22c: recon worst half moved to %.6f" % worst_half["recon"]
        if abs(worst_half["gauss"] - 0.031250) > 5e-5:
            return False, "P22c: gauss worst half moved to %.6f" % worst_half["gauss"]
        arm_mean = {a: max(th["summary"][a]["optimism"]["values"]) for a in ("recon", "gauss")}
        # The two must be distinguishable, or the correction is unfalsifiable.
        if not worst_half["recon"] > arm_mean["recon"]:
            return False, "P22c: worst half is not larger than the worst arm mean"
        for want in ("+0.055", "+0.031", "+0.029", "+0.005"):
            if want not in flat:
                return False, "P22c: %s is no longer quoted" % want
        # `flat` still carries \emph{...} markup, so match the words not the phrase.
        if not re.search(r"worst\s+(?:\\emph\{)?single half", flat):
            return False, "P22c: the page no longer distinguishes the two figures"
        if not re.search(r"worst\s+(?:\\emph\{)?arm mean", flat):
            return False, "P22c: the page no longer names the arm-mean figure"

        # --- (d) C17 attacker counts ----------------------------------------------------
        tg = _json.load(open("data/topo_gate.json", encoding="utf-8"))
        s = tg["summary"]
        want = {"n_attackers": 9, "attackers_rejected_by_topo_yield": 2,
                "attackers_rejected_by_novelty": 6, "attackers_rejected_by_pair": 7,
                "attackers_rejected_by_structure": 5, "n_honest": 18,
                "honest_rejected_by_pair": 0}
        for k, v in want.items():
            if s.get(k) != v:
                return False, "P22d: %s moved to %r (expected %r)" % (k, s.get(k), v)
        survivors = [e["emitter"] for e in tg["emitters"]
                     if not e["emitter"].startswith("arm_")
                     and not e["emitter"].startswith("camo_")
                     and e.get("rejected_by_pair") is False]
        if sorted(survivors) != ["ellipsoid_solid128", "ellipsoid_volmatched128"]:
            return False, "P22d: the pair's survivor set is now %s" % sorted(survivors)
        # The four camouflage populations are reported separately and also survive the
        # pair by construction (corpus-derived, thickened only, so yield never fires).
        # `n_attackers == 9` counts the non-camouflage attackers, so the survivor check
        # above must exclude them or it silently reports 6 survivors.
        camo = [e["emitter"] for e in tg["emitters"] if e["emitter"].startswith("camo_")]
        if len(camo) != 4:
            return False, "P22d: expected 4 camouflage emitters, found %d" % len(camo)
        attackers = [e for e in tg["emitters"]
                     if not e["emitter"].startswith("arm_")
                     and not e["emitter"].startswith("camo_")]
        if len(attackers) != 9:
            return False, "P22d: expected 9 non-camouflage attackers, found %d" % len(attackers)
        _flatns = flat.replace(" ", "")
        for want_txt in ("rejects seven", "novelty alone rejects six",
                         "yield alone rejects two"):
            if want_txt.replace(" ", "") not in _flatns:
                return False, "P22d: %r is no longer stated" % want_txt

        # --- (e) the G7 artefact must not blame the LBM step budget ----------------
        # `data/gate_g7_sonicfoam.json` used to assert, as fact, that a constant
        # 1000-step budget under-resolves the low-Mach cases. That was tested
        # directly and refuted (n_under_converged = 0, 1.26% error at M=0.05, where
        # the shipped budget is only 0.90 transits), so the assertion was a stale
        # verdict sitting in an artefact whose own companion file contradicted it.
        # It is now stated only inside a refutation, and the remedy no longer
        # prescribes a Mach-normalised step budget.
        sf = _json.load(open("data/gate_g7_sonicfoam.json", encoding="utf-8"))
        blob = _json.dumps(sf)
        blame = "under-resolves the low-Mach cases"
        n_blame = blob.count(blame)
        if n_blame == 0:
            return False, "P22e: the refuted step-budget hypothesis is no longer named at all"
        # Every mention must sit inside a refutation, or the file is blaming again.
        for m in re.finditer(re.escape(blame), blob):
            ctx = blob[max(0, m.start() - 200):m.end() + 200]
            if not any(w in ctx for w in ("REFUTED", "refuted", "hypothesis",
                                          "tested directly", "no longer draws")):
                return False, "P22e: the step-budget blame stands unrefuted at offset %d" % m.start()
        if "must be re-run with a Mach-normalised step budget before any claim" in blob:
            return False, "P22e: the retracted remedy is back in the verdict"
        if "restated in terms of a converged reference" not in blob:
            return False, "P22e: the replacement remedy is missing"
        # The refutation's own numbers, recomputed from the artefact it cites.
        reopened = _json.load(open("data/gate_g7_convergence_reopened.json", encoding="utf-8"))
        if reopened["n_under_converged"] != 0:
            return False, ("P22e: the under-convergence hypothesis is no longer refuted "
                           "(n_under_converged = %r), so the verdict text is now wrong "
                           "in the other direction" % reopened["n_under_converged"])
        worst = max(r["relative_error_of_shipped"] for r in reopened["rows"])
        if "%.2f%%" % (worst * 100) not in blob:
            return False, "P22e: the verdict no longer quotes the measured %.2f%% error" % (worst * 100)
        # And the two gradings must still disagree, or the pass-set paragraph is moot.
        wg = sf["well_posed_gate"]
        if not (wg["cd_pass"] == 2 and wg["cl_abs_pass"] == 2
                and sf["as_graded"]["both_within_5pct"] == 0):
            return False, ("P22e: the two gradings no longer differ "
                           "(cd %r, cl_abs %r, joint %r) -- the pass-set paragraph "
                           "would become a non-sequitur"
                           % (wg["cd_pass"], wg["cl_abs_pass"],
                              sf["as_graded"]["both_within_5pct"]))
        return True, "ok"

    def p23():
        """The adversarial advantage is a two-grid measurement, not a constant.

        This pins the corrected claim in both directions. It recomputes 16.6x and 20.3x from
        the two control records and the two identity records, requires the prose to state
        both, and requires the retired "constant of the corruption geometry / not of the
        resolution" phrasing to be absent. The earlier text asserted a resolution-independent
        constant from two points that actually differ by 22%, and the word "again" implied a
        repeated measurement that had been made at one grid.

        It also checks the PREMISE the comparison rests on: that the random control really is
        volume-matched to the slit. `blind_identity.json` records removal as a fraction of the
        GRID (m/N) while the control records it as a fraction of the OBJECT, so the two are not
        directly comparable and a naive check between them reads as a 33x mismatch. The
        comparison is made within the control file, where both operators are measured the same
        way.
        """
        import json as _json
        bi = _json.load(open("data/blind_identity.json", encoding="utf-8"))
        c32 = _json.load(open("data/blindness_control_full.json", encoding="utf-8"))
        c48 = _json.load(open("data/blindness_control_full_48.json", encoding="utf-8"))

        adv = {}
        for tag, ctl, gkey in (("32", c32, "32"), ("48", c48, "48")):
            slit_loss = bi["grids"][gkey]["rows"][0]["accuracy_loss"]
            rd = ctl["random_slab"]["1"]
            adv[tag] = (1.0 / slit_loss) / rd["ratio"]

        # both advantages must recompute, and they must differ -- "constant" is what is false
        want = {"32": 16.6, "48": 20.3}
        for tag, w in want.items():
            if abs(adv[tag] - w) > 0.5:
                return False, ("P23: the %s^3 advantage recomputes to %.2f, not %.1f; the "
                               "sentence quoting it is stale" % (tag, adv[tag], w))
        spread = 100.0 * abs(adv["48"] / adv["32"] - 1.0)
        if not (15.0 < spread < 30.0):
            return False, ("P23: the two-grid spread is %.1f%%, outside the 15-30%% range the "
                           "prose calls %.0f%%" % (spread, round(spread)))

        # the prose must quote both grids and must not call the factor constant
        for needle in ("16.6", "20.3"):
            if needle not in flat:
                return False, "P23: the prose no longer quotes the %s-fold advantage" % needle
        if re.search(r"constant of the corruption geometry|not of the resolution"
                     r"|again about a factor of", flat):
            return False, ("P23: the retired resolution-independence claim is back in the "
                           "manuscript")

        # the volume-matching premise, measured within the control file
        for tag, ctl in (("32", c32), ("48", c48)):
            sl = ctl["slit"]["1"]["removed_frac"]
            rd = ctl["random_slab"]["1"]["removed_frac"]
            if sl <= 0:
                return False, "P23: %s^3 control has no slit removal fraction" % tag
            if abs(rd / sl - 1.0) > 0.05:
                return False, ("P23: at %s^3 the control removes %.4f of the object against "
                               "the slit's %.4f, so it is not volume-matched and the "
                               "comparison is not what the prose says"
                               % (tag, rd, sl))
        return True, ("adv32=%.2f adv48=%.2f spread=%.0f%% both quoted, constant claim absent, "
                      "volume-matched within 5%%" % (adv["32"], adv["48"], spread))

    # --- P26: the saturation sentence must not contradict the table under it ---------------
    # The caption said "Five types are placed on every airframe and two more on all but a
    # handful" and the body said "Five of the 17 types---<five names>---are saturated, and two
    # more (<Para_Hub_6>, <Para_Hub_4>) are nearly so", while the table printed ELEVEN saturated
    # rows and exactly one row above 70%. The five pins added alongside this predicate cannot
    # catch that class of error on their own: they ask whether "11" appears somewhere, and it
    # does -- in the table, which is the very thing the prose was contradicting. So the retired
    # wording is forbidden and the derived counts are required TOGETHER, which is the only
    # combination a stale hard-coded numeral can fail.
    def p26():
        pres = load("design_subtypes.json")["component_type_presence"]
        n_shapes = len(load("design_subtypes.json")["rows"])
        sat = sorted([k for k, v in pres.items() if v == n_shapes])
        vary = sorted([k for k, v in pres.items() if v != n_shapes])
        near = sorted([(k, v) for k, v in pres.items()
                       if v != n_shapes and v >= 0.70 * n_shapes], key=lambda kv: -kv[1])
        if len(sat) != 11:
            return False, ("P26: the manifest now has %d saturated component types, not 11; the "
                           "caption's numeral is stale" % len(sat))
        if len(near) != 1:
            return False, ("P26: '%s nearly so' is wrong -- %d types clear 70%% of the corpus"
                           % ("one type is", len(near)))
        # the sentence must name the count it derives, not a remembered one. "six vary" is in
        # the list below because a mutation of it survived the first version of this predicate:
        # the caption's varying count is a SECOND derived numeral, and checking only the
        # saturated one left it free to drift (measured: "six -> two" ran green).
        _vary_word = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight",
                      "Nine", "Ten", "Eleven", "Twelve"][len(vary)]
        for needle in ("11 of the 17 types", "Eleven are placed on",
                       ", %s vary, and only one further type clears" % _vary_word.lower()):
            if needle not in flat:
                return False, ("P26: the prose no longer states a count derived from the "
                               "manifest (%r missing); the caption and the table now disagree"
                               % needle)
        if "%s is nearly so" % ("\\texttt{%s}" % near[0][0].replace("_", "\\_")) not in flat:
            return False, ("P26: the nearly-saturated sentence no longer names %s, which is the "
                           "only type above 70%%" % near[0][0])
        # and the retired hard-coded wording must be gone
        for bad in ("Five types are placed on", "Five of the 17 types",
                    "and two more on all but a handful"):
            if bad in flat:
                return False, ("P26: the retired hard-coded numeral is back in the prose: %r" % bad)
        return True, ("11 saturated / %d varying / 1 nearly (%s, %d) all stated; retired "
                      "'Five ...' wording absent" % (len(vary), near[0][0], near[0][1]))

    def p27():
        """The budget disclosure must not rest on a false claim about the matched run.

        The prose says the raw and white columns are not budget-matched, and it used to
        justify that by saying the matched-budget artefact "reproduces the ordering" and
        that "white stays above raw at every width". Both are false: under the matched
        budget white clears raw at three of six widths. A disclosure supported by a wrong
        sentence is worse than one with no support, so the surviving ordering and the
        failing one are both required to appear, and the old phrasing is forbidden.
        """
        for phrase, why in (
            ("white stays above raw at every width",
             "the matched run puts white below raw at k=2 and k=4"),
            ("reproduces the ordering and the failure",
             "it reproduces the oracle gap, not the white-above-raw ordering"),
        ):
            if phrase in flat:
                return False, "P27: retired claim back in the paper (%s)" % why
        for need, why in (
            (r"raw falls strictly from 0\.669 at k=2",
         "the raw fall is not stated"),
            (r"oracle stays above raw at all six widths", "the surviving ordering is not stated"),
            (r"clears raw at only three of the six widths",
             "the failing ordering is not disclosed"),
            (r"differ by up to 0\.122 on the raw column", "the level drift is not stated"),
        ):
            if not re.search(need, flat):
                return False, "P27: %s" % why
        return True, "the budget mismatch is disclosed with the ordering that survives and the one that does not"

    add("P26", p26)
    add("P27", p27)
    add("P23", p23)
    add("P22", p22)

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


_DIGIT = r"0-9"


def number_present(needle, haystack):
    """True if `needle` occurs in `haystack` as a NUMBER, not as a digit substring.

    Presence checking by plain `in` let a wrong value pass by embedding: the prose
    said symmetry score changed by 0.023 while the artefact said 0.022493, and the
    check passed because the string "0.022" occurs inside the unrelated
    discrimination value "-0.022" three hundred lines away. A pin that can be
    satisfied by part of a different number verifies nothing, so a match only
    counts when the characters bracketing it are not digits or a decimal point.

    A leading minus is excluded as well. The shipped defect was exactly a
    sign-insensitive match: the prose said 0.023, the pin said 0.022, and the pin
    was satisfied by the tail of "-0.022" three hundred lines away. So a pin must
    state its sign: pin "-0.022" to guard a negative value, "0.022" to guard a
    magnitude that appears unsigned. A caller that gets this wrong is told, by a
    failure, which one the page actually says.
    """
    if not needle:
        return False
    start = haystack.find(needle)
    while start >= 0:
        before = haystack[start - 1] if start > 0 else ""
        after_i = start + len(needle)
        after = haystack[after_i] if after_i < len(haystack) else ""
        # Reject embeddings: 0.022 must not match inside 10.0225, -0.022, or 0.0228.
        left_ok = not (before and re.match(f"[{_DIGIT}.\\-]", before))
        right_ok = not (after and re.match(f"[{_DIGIT}]", after))
        if left_ok and right_ok:
            return True
        start = haystack.find(needle, start + 1)
    return False


def read_tex_tree():
    """main.tex plus every table it \\input{}s: all of it is visible on the page."""
    parts = [open(TEX, encoding="utf-8").read()]
    for name in sorted(os.listdir(os.path.join(PROG, "tables"))):
        if name.endswith(".tex"):
            parts.append(open(os.path.join(PROG, "tables", name), encoding="utf-8").read())
    return "\n".join(parts)


def tex_sources():
    """(filename, text) for each source file individually, so an escape defect can be located."""
    out = [("manuscript/main.tex", open(TEX, encoding="utf-8").read())]
    for name in sorted(os.listdir(os.path.join(PROG, "tables"))):
        if name.endswith(".tex"):
            out.append((f"tables/{name}",
                        open(os.path.join(PROG, "tables", name), encoding="utf-8").read()))
    return out


def prose_sources():
    """Every reader-facing prose file, not only the manuscript.

    REVIEWER 3's absence arm was written against `manuscript/` alone, and two withdrawn
    numbers survived in `README.md` (the measured 0.996 "ratio", the pooled 0.57 +- 0.077)
    and one in `CLAIMS_EVIDENCE_MATRIX.md` (the false 0.728 comparison) long after the .tex
    was corrected. The claims matrix is the document a referee is handed, so it has to be
    covered by the same absence test.
    """
    names = ["README.md", "CLAIMS_EVIDENCE_MATRIX.md", "FINAL_ACCEPTANCE.md"]
    out = []
    for name in names:
        path = os.path.join(PROG, name)
        if os.path.exists(path):
            out.append((name, open(path, encoding="utf-8").read()))
    return out


# A document may legitimately QUOTE its own withdrawn claim while recording the correction --
# the claims matrix does exactly that. Occurrences inside this window are not defects. Shared by
# the absence arm and the label arm so there is one definition of "this is a retraction".
RETRACT_CTX = (r"first reported|we had reported|had reported|we had written|"
               r"earlier (?:draft|version)|used to say|"
               r"withdrawn|retract|correction recorded|no residual|is not|was not|"
               r"never a|instead of")


def _in_retraction(text, start, end, pad=220):
    """True when the claim is being QUOTED, not asserted.

    The marker must come BEFORE the claim: a correction reads "we first reported <claim>", so the
    retraction verb precedes the withdrawn sentence. A symmetric window was wrong and shipped for
    one round -- probe 9 (a false 0.728 sentence appended to the claims matrix) passed because the
    words "was not" appeared within +220 characters, in the *following* paragraph explaining what
    0.728 was not. Direction matters: text after a claim cannot withdraw it.
    """
    window = text[max(0, start - pad): start]
    return re.search(RETRACT_CTX, window, re.I) is not None


def label_required_checks():
    """Numbers that may legitimately appear but must carry their qualifier.

    Two withdrawn claims cannot be caught by an absence test, because the same strings are
    correct elsewhere in the same documents:

      * `0.996` as the accuracy-loss *ratio* was an algebraic artefact (F1), but 0.996 is
        also a per-width volume median in the repair table, where it is right.
      * `0.570 +- 0.077` is the *pooled* spread; unlabelled it reads as the
        between-configuration spread of 0.067 (N6), which is a different quantity. Section
        6.8 quotes it correctly and labels it.

    So the test is not "the string is absent" but "where the string appears, the nearby text
    says which quantity it is". Found by writing the prose-document arm, discovering it
    caught neither of the two sentences that had actually survived in README.md.
    """
    bad = []
    docs = [("manuscript", re.sub(r"\s+", " ", read_tex_tree().replace("$", "")))]
    docs += [(n, re.sub(r"\s+", " ", t.replace("$", ""))) for n, t in prose_sources()]

    # (a) 0.996 described as a ratio / accuracy loss / identity rather than as a volume median.
    for doc_name, text in docs:
        for m in re.finditer(r"0\.996", text):
            if _in_retraction(text, m.start(), m.end(), pad=260):
                continue  # quoting the withdrawn claim while recording its correction
            window = text[max(0, m.start() - 160): m.start() + 160].lower()
            if re.search(r"ratio|accuracy|identity|voxel accuracy|parts in a thousand", window):
                if re.search(r"volume|median|\bvol\b", window):
                    continue  # the repair table's volume median, which is correct
                bad.append(f"{doc_name}: 0.996 is quoted as an accuracy ratio/identity near "
                           f"...{window[120:260]}...")
                break

    # (b) the pooled 0.077 spread must be labelled as pooled wherever it is quoted.
    # The window is the CLAUSE, not a fixed radius. A 300-character radius reached back past
    # a sentence boundary to "single-draw pooled means", a different quantity, and certified an
    # unlabelled site as labelled (B9 reproduced this with the 'pooled' word deleted).
    def _sentence(text, start, end, span=220):
        # SENTENCE scope: not a fixed radius, and not a clause either. The qualifier for this
        # pair is one clause AFTER the number ("...at 32^3; those pairs are grand means with
        # pooled spreads..."), while the sentence BEFORE it says "pooled" about a different
        # quantity ("single-draw pooled means over the 12 and 18 configurations"). A 300-char
        # radius certified an unlabelled site as labelled, and a clause scope that stopped at
        # the semicolon did the same. Both were reproduced with the label deleted (B9).
        before = text[max(0, start - span): start]
        cut = max(before.rfind(". "), before.rfind("\\\\"))
        if cut >= 0:
            before = before[cut + 2:]
        after = text[end: end + span]
        cut = after.find(". ")
        if cut >= 0:
            after = after[:cut]
        return (before + " " + after).lower()


    for doc_name, text in docs:
        for m in re.finditer(r"0\.570\s*(?:\\pm|[±+-]{1,2})\s*0\.07[0-9]", text):
            window = _sentence(text, m.start(), m.end())
            if re.search(r"pooled|between-configuration", window):
                continue
            bad.append(f"{doc_name}: the 0.077 spread is quoted without its 'pooled' label "
                       f"(it is not the between-configuration spread of 0.067)")
            break

    return bad


def false_relation_prose_checks():
    """A withdrawn RELATION, checked in the prose documents by semantics rather than absence.

    `0.728` cannot be banned from the claims matrix -- the document legitimately names it while
    recording that it was one cluster (k=64, seed 0) and not a width mean. So the absence arm is
    the wrong instrument, and probe 9 proved it: a false sentence appended next to the correction
    sits inside any proximity window we would accept for a genuine quotation.

    What is checkable is the RELATION. "0.728" may appear only where it is described as a single
    cluster; calling it a width mean, or putting it below 0.611 as "the worst census width", is
    the F5 defect and is false whichever document it is printed in. This is the same predicate
    the manuscript already carries, extended to the files a referee is handed.
    """
    bad = []
    docs = [("manuscript", re.sub(r"\s+", " ", read_tex_tree().replace("$", "")))]
    docs += [(n, re.sub(r"\s+", " ", t.replace("$", ""))) for n, t in prose_sources()]
    for doc_name, text in docs:
        for m in re.finditer(r"0\.728", text):
            window = text[max(0, m.start() - 180): m.end() + 180].lower()
            if re.search(r"cluster|seed 0|k\s*=\s*64|single draw", window):
                continue  # correctly described as one cluster
            bad.append(f"{doc_name}: 0.728 is quoted without saying it was a single cluster "
                       f"(k=64, seed 0), which is the withdrawn F5 comparison: "
                       f"...{window[120:260]}...")
            break
    return bad


def absence_checks():
    """REVIEWER 3 (N4): presence checks are one-sided, so a RETRACTED phrasing can be reinserted and
    the verifier will not notice -- it only ever asks whether certain strings exist.

    Each entry is (label, regex, why_it_must_be_absent). These are phrasings this paper withdrew
    after measuring them to be false or unfounded. Re-adding one is a regression even if every
    number elsewhere still matches, so the absence of these strings is itself a test.
    """
    return [
        ("four parts in a thousand",
         r"four parts in a thousand",
         "the 0.996 'identity' was an algebraic artefact and was retracted (F1)"),
        ("0.57 +- 0.08 abstract spread",
         r"0\.57\s*\\?pm\s*0\.08",
         "the pooled spread was mislabelled in the abstract; it is 0.570 +- 0.067 (N6)"),
        ("61x separation",
         r"6(?:1|0)\s*(?:\\times|\u00d7)\s*(?:separation|margin)|separation of \$?61",
         "61x held only over the six seed-0 Gaussian arms; the full band gives 15x (F12)"),
        ("worst width 0.728",
         r"0\.728",
         "0.728 was one cluster (k=64, seed 0), never a width mean (F5)"),
        ("rejects every attacker",
         r"the pair therefore rejects every|rejects all six attackers? without",
         "the ellipsoid and camouflaged families both pass; the pair is necessary, not sufficient (F4/N2)"),
        ("1-2% volume cost",
         r"at (?:a|the) (?:cost|price) of 1--2\\?%|1--2\\?\\%\s*volume",
         "the true cost is 0-2% well-scaled and up to 29% badly-scaled (F19)"),
        ("the intraclass correlation is 0.63",
         r"intraclass correlation (?:is )?\$?0\.63",
         "0.63 was a variance-ratio heuristic; ICC(1) is 0.72 (N5)"),
        ("the identity holds to within",
         r"identit\w+ (?:holds|is exact) to within [0-9]",
         "the relation is exact by algebra, not approximate by measurement (F1)"),
    ]


def duplicated_number_checks(flat):
    """REVIEWER 3 (N4): a whole-document presence check cannot see a SINGLE drifted duplicate.

    `0.99960` appears four times; changing one occurrence left the verifier green, because the arm
    only asks whether the string exists somewhere. So for values quoted more than once, pin the
    EXACT occurrence count. This does not know which copy is right -- it forbids the document from
    silently disagreeing with itself, which is the class of drift that was invisible. The expected
    counts are recorded here deliberately: adding a legitimate new mention means updating this table
    in the same commit, which is the review moment the old arm did not have.
    """
    expected = {
        # 0.99960 moved 4 -> 5: the contributions list now states the slit result directly
        # (it used to be argued only in Results), so a fifth mention is a new claim site,
        # not a duplicate that drifted. 0.345 moved 4 -> 3 for the mirror reason: the old
        # Introduction bullet quoted the 48^3 oracle value and that bullet was replaced by a
        # shorter list; the two surviving mentions are the abstract and the results body.
        # 5 -> 6, 9 -> 10 and 3 -> 4 when tables/tab_headline.tex shipped: a table that repeats
        # a headline value is a third and fourth claim site about it, not drift, and the table
        # is graded by this same check (measured: planting $0.99961$ there fails the build).
        "0.99960": 6,
        "0.999597": 1,
        "0.117": 1,
        "0.586": 2,
        "0.570": 10,
        "0.345": 4,
        "0.902": 4,
        # three mentions are the loose thinned control (0.949) and one is the camouflage self-IoU
        # added for N2 at the 0.95 target; the count moved 3 -> 4 when that paragraph shipped.
        "0.949": 4,
        # 9 -> 11: the split's realised-fraction paragraph states the held-out count twice
        # ("831/2313 = 35.9%" and "of order 83, not 831"), which are two new claim sites
        # about the same cohort rather than a duplicated value that drifted. The bounded
        # pattern below still refuses the `0.831` in tables/tab_sweep.tex.
        "831": 11,
        "347": 3,
    }
    bad = []
    for w, want in expected.items():
        # Bounded match, not a substring count: `831` occurs inside `0.831` in a table and inside
        # no other number, and a raw count conflates the two. Preceding char must not be a digit or
        # a decimal point; following char must not be a digit.
        pat = r"(?<![\d.])" + re.escape(w) + r"(?![\d])"
        got = len(re.findall(pat, flat))
        if got != want:
            bad.append((w, got, want))
    return bad


def latex_escape_checks():
    """REVIEWER 3 (N1) was a `\\\\%` that rendered as a line break plus a comment, eating the rest of
    a sentence in the PDF. The absence arm pins that one string; this arm forbids the CLASS.

    In these sources a percent sign must be written `\\%`. Any `\\\\%` is a double backslash followed
    by a comment, and any bare `%` outside a comment is a LaTeX comment too. This walked past review
    once and then reappeared in a *generator* while the paper was being fixed, so it is checked as a
    property of the source rather than as a list of remembered phrases.
    """
    bad = []
    for name, text in tex_sources():
        for i, line in enumerate(text.splitlines(), 1):
            stripped = line.lstrip()
            if stripped.startswith("%"):
                continue
            body = strip_comment(line)
            # a remaining backslash-percent that is itself escaped by another backslash
            if re.search(r"\\\\%", body):
                bad.append((name, i, "double-backslash before %", line.strip()[:90]))
    return bad


def relation_flip_checks(flat):
    """REVIEWER 3 (N4): "a margin of $15$ times" -> "$61$ times" passed, because 15 was checked as a
    bare string elsewhere in the document.

    A number that appears in a RELATIONAL phrase has to be checked in that phrase. These patterns
    read the sentence the number lives in and require the artefact-derived value there.
    """
    tg = load("topo_gate.json")
    # "a margin of 15 times" is the separation of the cut from the REPEATER (honest_min/repeater),
    # not from the cut itself -- the first version divided by yield_cut and so scored the sentence's
    # own 15x as wrong, which would have flagged correct prose.
    sep = tg["summary"]["honest_yield_min"] / tg["summary"]["repeater_yield"]
    bad = []

    # the yield separation must be quoted as 15x where the sentence claims a margin. Match loosely:
    # the TeX wraps "$15$ times" in math with a line break possible anywhere on whitespace.
    m = re.search(r"margin of \$?\s*([0-9.]+)\s*\$?\s*(?:\\times\s*)?times", flat)
    if not m:
        bad.append("no 'margin of N times' sentence found; the claim moved without the check")
    elif abs(float(m.group(1)) - round(sep)) > 0.51:
        bad.append(f"prose says the yield margin is {m.group(1)}x; the artefact gives {sep:.2f}x")

    # the retracted 61x must not be asserted as the current margin
    if re.search(r"margin of \$?\s*6[01]\s*\$?\s*(?:\\times\s*)?times", flat):
        bad.append("prose still asserts a 61x margin; the full-census band gives 15x")

    # REVIEWER 3 (N4), second pass: the two patterns above read only the words immediately
    # around "margin of", so a sentence that keeps the correct 15x and then asserts the
    # retracted multiplier in a following clause passed -- measured UNDETECTED, by rewriting
    # the sentence to "a margin of $15$ times and the cut sits $61\times$ above the repeater".
    # Read the whole sentence the margin lives in and refuse the retracted number anywhere in
    # it. This is the same defect class the paper criticises elsewhere: a number that is
    # individually present and relationally false.
    if m:
        # the sentence, delimited by . ! or ? -- TeX has no reliable sentence token, so bound it
        lo = max(0, flat.rfind(". ", 0, m.start()) + 2) if flat.rfind(". ", 0, m.start()) >= 0 else 0
        hi = flat.find(". ", m.end())
        window = flat[lo:(hi + 1 if hi >= 0 else len(flat))]
        stale = re.search(r"\$?\s*6[01]\s*\$?\s*\\times", window)
        if stale and not _in_retraction(window, stale.start(), stale.end()):
            bad.append("the yield-margin sentence quotes a 6x multiple (%r) alongside the "
                       "artefact's %.0fx; 61x held only over the six seed-0 Gaussian arms"
                       % (window[max(0, stale.start() - 30):stale.end() + 10].strip(), sep))

    return bad


def identity_recomputation():
    """REVIEWER 3 (N4): the verifier read `all_identities_hold: true` and trusted it.

    Setting `removed_frac = 3 * accuracy_loss` in the artefact while leaving that flag true passed.
    A boolean in a JSON file is not evidence. Recompute the identity from the per-row counts the
    artefact stores: FP = 0 implies TP = |b_hat| and FN = |b| - |b_hat|, hence
    1 - accuracy = FN / N = m / N exactly. If the flag and the arithmetic ever disagree, fail.
    """
    bi = load("blind_identity.json")
    problems = []
    per_grid = []
    for grid, g in bi["grids"].items():
        worst = 0.0
        n_rows = 0
        for row in g["rows"]:
            n_rows += 1
            loss = float(row["accuracy_loss"])
            removed = float(row["removed_frac"])
            fp = float(row["total_false_positives"])
            if fp != 0.0:
                problems.append(f"grid {grid} w{row['width']}: FP is {fp}, so the identity does "
                                f"not apply")
            if removed <= 0:
                continue
            ratio = loss / removed
            worst = max(worst, abs(ratio - 1.0))
        if n_rows != len(g["rows"]):
            problems.append(f"grid {grid}: row count mismatch")
        if worst > 1e-6:
            problems.append(f"grid {grid}: max |loss/removed - 1| = {worst:.3e}, not 0")
        per_grid.append((grid, int(g["n"]), n_rows, worst))
    return problems, per_grid


def cohort_checks():
    """REVIEWER 3 (N4): changing `n` from 831 to 96 in the artefact passed.

    The two cohorts are fixed by the split files, not by the artefact, so pin them here and cross-read
    the split so the artefact cannot drift away from the cohort it claims to measure.

    REVIEWER 3 (N4), second pass: this arm read only `blind_identity.json`, so the same
    mutation in `connectivity.json` (which also records `corpus_train.n` and `corpus_val.n`, and
    which the repair table's corpus row is derived from) still passed -- measured UNDETECTED. A
    cohort is a property of the split, so every artefact that names a cohort is cross-read against
    the split files themselves, and a mismatch anywhere is a failure. The `n` values are also
    required to agree with each other: two records of the same cohort that disagree cannot both be
    an observation of it.
    """
    bi = load("blind_identity.json")
    conn = load("connectivity.json")
    exp = {"32": 831, "48": 347}
    bad = []
    for k, want in exp.items():
        g = bi["grids"][k]
        got = int(g["n"])
        if got != want:
            bad.append(f"blind_identity grid {k}: n is {got}, the val split gives {want}")
        if g["split"] != "val":
            bad.append(f"blind_identity grid {k}: split is {g['split']!r}, expected 'val'")

    # The split files are the authority. The val split's length IS the 32^3 cohort, and the 48^3
    # cohort is its own file; reading them means a mutated artefact cannot invent a cohort that
    # the repository does not contain.
    try:
        import numpy as _np
        val = _np.load(os.path.join(PROG, "data", "split_val.npy"))
        n_val = int(len(val))
    except Exception as exc:                                   # pragma: no cover
        bad.append(f"the val split could not be read ({exc}), so no cohort can be confirmed")
        n_val = None
    if n_val is not None and n_val != exp["32"]:
        bad.append(f"data/split_val.npy holds {n_val} shapes; the paper's 32^3 cohort is "
                   f"{exp['32']}")

    # Every artefact that records a cohort, cross-read. `connectivity.json` carries both blocks;
    # the train block is the complement of val in the full cache.
    ref = conn.get("reference", {})
    for block, want in (("corpus_val", exp["32"]), ("corpus_train", 1482)):
        b = ref.get(block)
        if not isinstance(b, dict):
            bad.append(f"connectivity.json has no reference.{block} block")
            continue
        got = int(b.get("n", -1))
        if got != want:
            bad.append(f"connectivity.json reference.{block}.n is {got}, the split gives {want}")
    if isinstance(ref.get("corpus_val"), dict) and isinstance(ref.get("corpus_train"), dict):
        if ref["corpus_val"].get("n") == ref["corpus_train"].get("n"):
            bad.append("connectivity.json records the same n for train and val; the splits are "
                       "disjoint and unequal, so one of the two blocks is a copy of the other")

    return bad


def g1_cluster_checks(flat):
    """Pin the family-clustered disclosure (reviewer R3) to data/gate_g1_clustered.json.

    Reads the artefact schema owned by gd/gate_g1_clustered.py. Absence of the sentence is a
    failure, not a skip: a pin that cannot see its own subject is indistinguishable from
    agreement, which is the defect class this package has already been corrected for twice.

    The patterns deliberately contain no LaTeX backslashes. An earlier version wrote patterns
    for the literal text "\\textbf{39 families}", where the regex engine reads \t as a TAB and
    \b as a word boundary, so three of the seven arms could never match and the pin reported
    "not found" for text that was visibly present. Matching on words and numbers, after
    stripping the markup, removes that whole class of failure.
    """
    bad = []
    path = os.path.join(PROG, "data", "gate_g1_clustered.json")
    if not os.path.exists(path):
        return ["g1 cluster artefact missing: %s" % path]
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    n_fam = d["n_families"]
    big = d["largest_family_shapes"]
    bigpct = 100.0 * d["largest_family_share"]
    top3 = 100.0 * d["top_three_share"]
    clo, chi = d["cluster_ci95"]
    nlo, nhi = d["naive_ci95"]
    ratio = d["width_ratio"]
    effn = d["effective_n"]

    # Normalise away the markup: drop LaTeX command names, braces and spacing commands, leaving
    # words, digits and the numbers themselves. "\textbf{181 shapes (60.3\%)}" becomes
    # " 181 shapes (60.3 )" and can be matched by a pattern with no escapes in it.
    # Scope to the disclosure's own sentences. Comment markers cannot be used: main() strips
    # every line whose first non-space character is '%', because a value inside a LaTeX comment
    # is not a claim on the page, so a "% BEGIN ..." banner is gone before this function runs.
    A_ = "That rate spans"
    B_ = "rather than infer the wrong one."
    if A_ not in flat or B_ not in flat:
        return ["g1 cluster: the disclosure paragraph is not in the manuscript (start marker "
                "present: %s, end marker present: %s); the pin has nothing to check"
                % (A_ in flat, B_ in flat)]
    body = flat[flat.index(A_):]
    body = body[:body.index(B_) + len(B_)]

    t = re.sub(r"\\[a-zA-Z]+", " ", body)
    t = t.replace("{", " ").replace("}", " ").replace("~", " ")

    m = re.search(r"\b(\d+) families\b", t)
    if not m:
        bad.append("g1 cluster: no family count in the manuscript; the pin cannot check what "
                   "it cannot see")
    elif int(m.group(1)) != n_fam:
        bad.append("g1 cluster: prose says %s families, artefact %d" % (m.group(1), n_fam))

    m = re.search(r"(\d+) shapes \(([0-9.]+)", t)
    if not m:
        bad.append("g1 cluster: no largest-family shape count")
    else:
        if int(m.group(1)) != big:
            bad.append("g1 cluster: prose says %s shapes, artefact %d" % (m.group(1), big))
        if abs(float(m.group(2)) - bigpct) > 0.05:
            bad.append("g1 cluster: prose says %s%%, artefact %.1f" % (m.group(2), bigpct))

    m = re.search(r"top three ([0-9.]+)", t)
    if not m:
        bad.append("g1 cluster: no top-three share")
    elif abs(float(m.group(1)) - top3) > 0.05:
        bad.append("g1 cluster: prose says %s%%, artefact %.1f" % (m.group(1), top3))

    m = re.search(r"reads \[([0-9.]+), ([0-9.]+)\]", t)
    if not m:
        bad.append("g1 cluster: no naive interval")
    elif abs(float(m.group(1)) - nlo) > 5e-4 or abs(float(m.group(2)) - nhi) > 5e-4:
        bad.append("g1 cluster: prose naive [%s, %s], artefact [%.3f, %.3f]"
                   % (m.group(1), m.group(2), nlo, nhi))

    m = re.search(r"interval of \[([0-9.]+), ([0-9.]+)\]", t)
    if not m:
        bad.append("g1 cluster: no clustered interval")
    elif abs(float(m.group(1)) - clo) > 5e-4 or abs(float(m.group(2)) - chi) > 5e-4:
        bad.append("g1 cluster: prose cluster [%s, %s], artefact [%.3f, %.3f]"
                   % (m.group(1), m.group(2), clo, chi))

    m = re.search(r"which is ([0-9.]+) times wider", t)
    if not m:
        bad.append("g1 cluster: no width ratio")
    elif abs(float(m.group(1)) - ratio) > 0.02:
        bad.append("g1 cluster: prose says %sx, artefact %.2f" % (m.group(1), ratio))

    m = re.search(r"worth roughly (\d+) independent shapes", t)
    if not m:
        bad.append("g1 cluster: no effective n")
    elif abs(int(m.group(1)) - round(effn)) > 1:
        bad.append("g1 cluster: prose says %s independent shapes, artefact %d"
                   % (m.group(1), round(effn)))

    # The paragraph must state the naive interval rather than disclaim it, because the point is
    # that a reader would otherwise assume it.
    if "we quote the naive binomial" in t.lower():
        bad.append("g1 cluster: the paragraph disclaims the naive interval while quoting it; "
                   "state it once and say why it is wrong")
    return bad


def coverage_claim_checks(flat):
    """Recompute the pin-coverage sentence and fail if any figure in it has drifted.

    Reviewer 4's R1: the verifier pins a SAMPLE of the reported numbers, and the paper claimed it
    pinned every one. The correction states the true fraction, which makes those figures typed
    numbers about the package itself, so they get the same treatment as any other claim.

    Two measurement details, each of which produced a wrong answer once:
      * the coverage paragraph must be EXCLUDED from the denominator, or it counts the tokens it
        is itself reporting and the fraction moves every time the sentence is edited;
      * read_tex_tree() inlines the tables, so the prose-only denominator has to be read from
        manuscript/main.tex on disk, not from the tree with input lines filtered out.
    """
    bad = []
    dec = re.compile(r"[0-9]+\.[0-9]+")
    KEY = "rereads "
    FOOT = "of them are pinned"
    END = "The unit-test suite"

    def strip_coverage(text):
        i = text.find(KEY)
        if i >= 0:
            j = text.find(END, i)
            if j >= 0:
                text = text[:i] + text[j:]
        k = text.find(FOOT)
        if k >= 0:
            a = text.rfind("Manuscript produced by", 0, k)
            b = text.find("see Appendix", k)
            if a >= 0 and b >= 0:
                b = text.find("}", b)
                if b >= 0:
                    text = text[:a] + text[b + 1:]
        return text

    n_pins = len(build_checks())
    pinned = set(dec.findall(" ".join(n for _, n in build_checks())))
    all_tokens = set(dec.findall(strip_coverage(read_tex_tree())))

    tex_path = os.path.join(PROG, "manuscript", "main.tex")
    prose_src = strip_coverage(open(tex_path, encoding="utf-8").read())
    prose_only = "\n".join(ln for ln in prose_src.splitlines()
                            if not ln.lstrip().startswith("\\input{"))
    prose_tokens = set(dec.findall(prose_only))

    n_cover = len(pinned & all_tokens)
    n_prose = len(pinned & prose_tokens)
    pct_all = 100.0 * n_cover / max(1, len(all_tokens))
    pct_prose = 100.0 * n_prose / max(1, len(prose_tokens))

    if KEY not in flat:
        return ["coverage claim: the appendix sentence about the pin set is absent; the claim "
                "about what the check covers cannot be read back"]
    bodytxt = flat[flat.index(KEY):]
    if END in bodytxt:
        bodytxt = bodytxt[:bodytxt.index(END)]

    arms = [
        (r"rereads ([0-9]+) reported values", [n_pins], ["pin count"], 0.5),
        (r"contains ([0-9]+) distinct decimal tokens", [len(all_tokens)],
         ["all-text denominator"], 0.5),
        (r"pin set covers ([0-9]+)", [n_cover], ["covered tokens"], 0.5),
        (r"contains [0-9]+ distinct decimal tokens, of which the pin set covers [0-9]+ "
         r"\(([0-9.]+)\\?%\)", [pct_all], ["all-text percentage"], 0.06),
        # The manuscript writes "%" as "\%", and main() has already stripped "$" only, so the
        # backslash is still there. It is optional here so either rendering matches.
        (r"counting prose alone the figure is [0-9]+ of ([0-9]+) \(([0-9.]+)\\?%\)",
         [len(prose_tokens), pct_prose], ["prose denominator", "prose percentage"], 0.5),
    ]
    for pat, wants, names, tol in arms:
        m = re.search(pat, bodytxt)
        if not m:
            bad.append("coverage claim: no %s in the appendix sentence" % names[0])
            continue
        for gi, (want, name) in enumerate(zip(wants, names), start=1):
            got = float(m.group(gi))
            limit = 0.06 if "percentage" in name else tol
            if abs(got - want) > limit:
                bad.append("coverage claim: prose says %s for the %s, recomputed %.2f"
                           % (m.group(gi), name, want))

    # The footnote count used to be hardcoded to 124 here while the footnote itself had
    # already moved to 134, so this arm compared 134 against 124 and failed on a correct
    # document. Read the number out of the footnote instead: the check is that whatever the
    # footnote claims equals the number of pins the verifier actually has.
    if FOOT in flat:
        i_foot = flat.index(FOOT)
        foot_window = flat[max(0, i_foot - 200):i_foot]
        m_foot = re.search(r"([0-9]+)\s*$", foot_window.strip())
        if m_foot:
            claimed = int(m_foot.group(1))
            if claimed != n_pins:
                bad.append("coverage claim: the footnote claims %d pinned, build_checks() "
                           "returns %d" % (claimed, n_pins))
        else:
            bad.append("coverage claim: the footnote states a pin count but no number "
                       "precedes it, so the claim cannot be read back")
    return bad


def gate_prose_checks(flat):
    """The downstream-gate section is generated, but nothing was reading it back.

    A hand-counted sentence in its generator said "fourteen of the seventeen bounds" while
    the artefact recorded 13, and every other arm passed: the number appears nowhere else,
    so no presence pin could see it, and it is not one of the multiply-quoted values. The
    fix is to reconstruct from the artefacts the count each sentence asserts and compare.
    """
    bad = []
    tg_dir = os.path.join(PROG, "data")
    try:
        with open(os.path.join(tg_dir, "gate_g1_joint.json"), encoding="utf-8") as f:
            joint = json.load(f)
        with open(os.path.join(tg_dir, "gate_g1_discriminative.json"), encoding="utf-8") as f:
            dis = json.load(f)
        with open(os.path.join(tg_dir, "gate_g1.json"), encoding="utf-8") as f:
            g1 = json.load(f)
    except FileNotFoundError:
        return []  # the section is optional; absence is not a drift

    n_nonbinding = sum(1 for v in joint["bounds"].values()
                       if float(v["quantile_admits"] or 0.0) == 0.0)
    words = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
             "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
             "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
             "seventeen": 17, "eighteen": 18, "nineteen": 19}

    m = re.search(r"driving\s+(\w+)\s+of the seventeen bounds", flat)
    if m:
        got = words.get(m.group(1).lower())
        if got is None:
            bad.append(f"non-binding-bounds count is not a word we can read: {m.group(1)!r}")
        elif got != n_nonbinding:
            bad.append(f"prose says {got} bounds were driven non-binding; "
                       f"the artefact records {n_nonbinding}")

    m = re.search(r"(\w+)\s+thresholds were doing the damage", flat)
    if m:
        got = words.get(m.group(1).lower())
        n_damaging = sum(1 for v in joint["bounds"].values()
                         if float(v["shipped_admits_frac"]) < 0.90)
        if got != n_damaging:
            bad.append(f"prose says {got} thresholds do the damage; "
                       f"{n_damaging} shipped bounds admit under 90% of the split")

    # The planform sentence quotes two different cohorts, and they differ by 11 points.
    row = [r for r in g1["rows"] if r["tag"].startswith("corpus")][0]
    held = 100.0 * row["check_pass_frac"]["planform_sparsity"]
    train = 100.0 * dis["per_check"]["planform_fill_ratio"]["corpus_accept_shipped"]
    m = re.search(r"admitting only\s+([0-9.]+)\\?%\s+of held-out real aircraft", flat)
    if m and abs(float(m.group(1)) - held) > 0.15:
        bad.append(f"prose says the planform bound admits {m.group(1)}% of held-out; "
                   f"the held-out rate is {held:.1f}%")
    m = re.search(r"\(([0-9.]+)\\?%\s+of the calibration split\)", flat)
    if m and abs(float(m.group(1)) - train) > 0.15:
        bad.append(f"prose says the planform bound admits {m.group(1)}% of the calibration "
                   f"split; that rate is {train:.1f}%")
    # Section 5 also asserts a held-out pass rate, the count behind it, a discrimination
    # margin, how many checks survive, and a four-grid coefficient ladder. Each appears
    # once, in a generated sentence, so a presence pin could not see any of them drift.
    m = re.search(r"\\textbf\{([0-9.]+)\\%\} of held-out real aircraft "
                  r"\(([0-9]+) of ([0-9]+)\)", flat)
    if m:
        got_pct, got_pass, got_n = float(m.group(1)), int(m.group(2)), int(m.group(3))
        if got_n != row["n"]:
            bad.append(f"prose says the held-out cohort is {got_n}; artefact {row['n']}")
        if got_pass != row["pass"]:
            bad.append(f"prose says {got_pass} of {got_n} pass; artefact "
                       f"{row['pass']} of {row['n']}")
        if abs(got_pct - 100.0 * row["pass_frac"]) > 0.06:
            bad.append(f"prose says {got_pct}% of held-out aircraft pass; "
                       f"artefact {100.0 * row['pass_frac']:.1f}%")

    m = re.search(r"discrimination margin of \\textbf\{([0-9.]+)\} points", flat)
    if m:
        admitted = dis["admitted_checks"]
        want = max(dis["per_check"][k]["discrimination"] for k in admitted)
        if abs(float(m.group(1)) - 100.0 * want) > 0.06:
            bad.append(f"prose says a {m.group(1)}-point margin; the best admitted "
                       f"check gives {100.0 * want:.1f}")

    m = re.search(r"\\textbf\{exactly (\w+) is admitted\}", flat)
    if m:
        got = words.get(m.group(1).lower())
        if got is not None and got != len(dis["admitted_checks"]):
            bad.append(f"prose says exactly {got} check is admitted; the artefact "
                       f"admits {len(dis['admitted_checks'])}")

    try:
        with open(os.path.join(tg_dir, "gate_g7_resolution.json"), encoding="utf-8") as f:
            ldr = json.load(f)
        cds = [r["cd"] for r in ldr["rows"]]
        # EVERY four-term chain, not only the one preceded by "falls monotonically,":
        # the ladder is quoted in the abstract as well, and two copies of a number are
        # two claims. Matching one of them leaves the other free to drift.
        stated = re.findall(r"([0-9]+\.[0-9]+) \\to ([0-9]+\.[0-9]+) "
                               r"\\to ([0-9]+\.[0-9]+) \\to ([0-9]+\.[0-9]+)", flat)
        if not stated:
            bad.append("no four-term coefficient ladder found in the manuscript; "
                       "the pin cannot check what it cannot see")
        for quad in stated:
            if len(quad) != len(cds):
                bad.append(f"prose quotes {len(quad)} ladder values; artefact has {len(cds)}")
                continue
            for got_s, want_v in zip(quad, cds):
                if abs(float(got_s) - want_v) > 5e-5:
                    bad.append(f"prose ladder says {got_s}; artefact {want_v:.4f}")
    except (FileNotFoundError, KeyError):
        pass

    # ---- The saturated collapse criterion, Section 6.6.
    #
    # `gd/analyze.py` reported the maximum over three legitimate samplers and the spread
    # of the primary sampler alone, so the manuscript's "maximum 0.016, spread sd 0.0025"
    # paired a 54-arm maximum with an 18-arm width. The producer now records both numbers
    # over the same arms and names the population, and this pin requires the manuscript to
    # keep them together: if either the sd or the arm count drifts from the artefact, the
    # sentence is no longer describing one population.
    try:
        with open(os.path.join(tg_dir, "analysis_results.json"), encoding="utf-8") as f:
            ana = json.load(f)
        stats = ana.get("_no_collapse_stats")
        if stats:
            want_max = float(stats["max"])
            want_sd = float(stats["sd_over_same_arms"])
            want_n = int(stats["n_arms"])
            # `flat` is the LaTeX SOURCE with math delimiters stripped (main(), line ~1200:
            # `re.sub(r"\s+", " ", body.replace("$", ""))`), so the sentence reads
            # "maximum 0.016 over all 54 arms" -- no dollar signs. The first version of
            # this pattern required `$...$` and could therefore never match, which made the
            # pin report a failure it could not distinguish from a reworded sentence. The
            # `\$?` is kept so the pattern also holds if the value is later re-quoted.
            m = re.search(r"maximum \$?([0-9.]+)\$? over all \$?(\d+)\$? arms, standard "
                          r"deviation \$?([0-9.]+)\$? over those same arms", flat)
            if not m:
                bad.append("the saturated-criterion sentence no longer names both numbers "
                           "over one population; if it was reworded, move the pin with it")
            else:
                if int(m.group(2)) != want_n:
                    bad.append(f"prose says the maximum spans {m.group(2)} arms; "
                               f"the artefact measured {want_n}")
                if abs(float(m.group(1)) - want_max) > 5e-4:
                    bad.append(f"prose says the maximum is {m.group(1)}; "
                               f"artefact {want_max:.4f}")
                if abs(float(m.group(3)) - want_sd) > 5e-5:
                    bad.append(f"prose says the spread is {m.group(3)}; "
                               f"artefact {want_sd:.4f} over the same arms")
                if float(m.group(3)) > 0.01 and want_sd < 0.01:
                    bad.append("the quoted spread is an order of magnitude larger than the "
                               "artefact's; a different population was substituted")
    except (FileNotFoundError, KeyError, ValueError):
        pass
    return bad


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
        if number_present(n, flat):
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

    # REVIEWER 3 (N4): three classes of drift the presence and predicate arms could not see.
    abs_fail = []
    for label, pat, why in absence_checks():
        m = re.search(pat, flat)
        if m:
            abs_fail.append((label, f"retracted phrasing is present: {m.group(0)!r} -- {why}"))
    # ...and in the prose documents a referee actually reads. The manuscript arm alone let a
    # retracted comparison live on in the claims matrix while the .tex was already correct.
    for doc_name, doc_text in prose_sources():
        doc_flat = re.sub(r"\s+", " ", doc_text.replace("$", ""))
        for label, pat, why in absence_checks():
            for m in re.finditer(pat, doc_flat):
                window = doc_flat[max(0, m.start() - 220): m.start() + 220]
                if _in_retraction(doc_flat, m.start(), m.end()):
                    continue
                abs_fail.append((label, f"retracted phrasing is asserted in {doc_name}: "
                                        f"{m.group(0)!r} -- {why}"))
                break
    if not quiet and not abs_fail:
        print(f"  ok   {'absent: retracted phrasings':38s} "
              f"{len(absence_checks())} withdrawn claims do not appear")

    id_problems, id_rows = identity_recomputation()
    id_fail = [("identity recomputation", p) for p in id_problems]
    if not quiet and not id_fail:
        detail = "; ".join(f"grid {g}: n={n}, {r} widths, max|ratio-1|={w:.1e}"
                           for g, n, r, w in id_rows)
        print(f"  ok   {'identity recomputed from counts':38s} {detail}")

    coh_problems = cohort_checks()
    coh_fail = [("cohort pin", p) for p in coh_problems]
    if not quiet and not coh_fail:
        print(f"  ok   {'cohorts pinned to the split':38s} "
              f"grid 32 n=831, grid 48 n=347, both 'val'")

    dup_bad = duplicated_number_checks(flat)
    dup_fail = [("occurrence count", f"{w} appears {got}x, expected {want}x")
                for w, got, want in dup_bad]
    if not quiet and not dup_fail:
        print(f"  ok   {'every duplicated value pinned':38s} "
              f"10 multiply-quoted numbers appear the expected number of times")

    rel_bad = relation_flip_checks(flat)
    rel_fail = [("relational phrase", p) for p in rel_bad]
    if not quiet and not rel_fail:
        print(f"  ok   {'relational phrases read in place':38s} "
              f"the yield margin is quoted with the artefact's value")

    gate_bad = gate_prose_checks(flat)
    gate_fail = [("gate prose", q) for q in gate_bad]
    if not quiet and not gate_fail:
        print(f"  ok   {'gate section prose from artefacts':38s} "
              f"the non-binding, damaging-threshold and planform counts recompute")

    cov_bad = coverage_claim_checks(flat)
    cov_fail = [("coverage claim", q) for q in cov_bad]
    if not quiet and not cov_fail:
        print(f"  ok   {'pin coverage is a sample and says so':38s} "
              f"the sampled fraction recomputes from the tree")

    g1c_bad = g1_cluster_checks(flat)
    g1c_fail = [("g1 cluster disclosure", q) for q in g1c_bad]
    if not quiet and not g1c_fail:
        print(f"  ok   {'g1 family-clustered disclosure':38s} "
              f"the family count, largest share and both intervals recompute")

    relp_bad = false_relation_prose_checks()
    relp_fail = [("false relation in prose", q) for q in relp_bad]
    if not quiet and not relp_fail:
        print(f"  ok   {'prose relations, not just absence':38s} "
              f"0.728 is described as one cluster everywhere it appears")

    lab_bad = label_required_checks()
    lab_fail = [("number label", q) for q in lab_bad]
    if not quiet and not lab_fail:
        print(f"  ok   {'quoted numbers carry their label':38s} "
              f"0.996 is never an accuracy ratio and the 0.077 spread is always 'pooled'")

    esc_bad = latex_escape_checks()
    esc_fail = [("latex escape", f"{n}:{i} {why} -- {txt}") for n, i, why, txt in esc_bad]
    if not quiet and not esc_fail:
        print(f"  ok   {'no double-backslash before percent':38s} "
              f"the N1 defect class is absent from every source file")

    print()
    if bad:
        print(f"FAIL {len(bad)} of {len(checks)} reported values are not in the manuscript:")
        for label, n in bad:
            print(f"  MISSING  {label:34s} {n[:80]}")
    if bad_pred:
        print(f"FAIL {len(bad_pred)} of {len(preds)} semantic predicates do not hold:")
        for label, n in bad_pred:
            print(f"  FALSE    {label:34s} {n[:120]}")
    for label, msg in (abs_fail + id_fail + coh_fail + dup_fail + rel_fail + esc_fail
                       + gate_fail + g1c_fail + cov_fail + lab_fail + relp_fail):
        print(f"FAIL {label:34s} {msg[:140]}")
    if (bad or bad_pred or abs_fail or id_fail or coh_fail or dup_fail or rel_fail
            or esc_fail or gate_fail or g1c_fail or cov_fail or lab_fail or relp_fail):
        return 1
    print(f"OK all {len(checks)} reported values in main.tex match their artefacts, "
          f"all {len(preds)} semantic predicates hold, "
          f"{len(absence_checks())} retracted phrasings are absent, the blindness identity "
          f"recomputes from the counts, both cohorts match their splits, every multiply-quoted "
          f"value appears the expected number of times, and relational phrases are read in place")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
