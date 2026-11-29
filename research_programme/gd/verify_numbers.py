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
    pt = dt["pooled"]
    cc = pt["corr_deleted_mass_vs_shift"]
    checks.append(("C18 arms", f"${pt['n_arms']}$"))
    checks.append(("C18 samples", f"${pt['n_projection_is_identity'] + pt['n_projection_removed_something']}$"))
    checks.append(("C18 identity cases", f"${pt['n_projection_is_identity']}$"))
    checks.append(("C18 removal cases", f"${pt['n_projection_removed_something']}$"))
    # The identity rate is zero by construction and the paper says so; verifying the
    # number while the prose calls it arithmetic would certify the wrong thing.  Check
    # that the disclaimer is present instead.
    checks.append(("C18 identity rate is labelled arithmetic",
                   "zero by construction"))
    checks.append(("C18 rate moved | removal",
                   f"${100.0 * pt['mean_rate_moved_when_removed']:.0f}\\%$"))
    checks.append(("C18 corr deleted vs entropy", f"${cc['corr_deleted_vs_entropy']:.2f}$"))
    checks.append(("C18 corr deleted vs ncomp", f"${cc['corr_deleted_vs_ncomp']:.2f}$"))
    checks.append(("C18 corr deleted vs fill", f"${cc['corr_deleted_vs_fill']:.2f}$"))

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

    print()
    if bad:
        print(f"FAIL {len(bad)} of {len(checks)} reported values are not in the manuscript:")
        for label, n in bad:
            print(f"  MISSING  {label:34s} {n[:80]}")
        return 1
    print(f"OK all {len(checks)} reported values in main.tex match their artefacts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())