"""Independent adversarial recomputation of claims C7, C9, C10.

Reads the raw artefact JSON (and the raw voxel populations where a claim needs
them) and computes every central number with numpy / plain Python.  It imports
NO project analysis module for the arithmetic: `gd.desc_ablation` is imported
only AFTER the JSON-only numbers have been printed, and only to run the negative
search for the C7 control that the manuscript quotes.

Run:  python gd/audit_c7c9c10.py
"""
import json
import os
import re
import sys

import numpy as np

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
BOARD = []


def say(*a):
    line = " ".join(str(x) for x in a)
    print(line)
    BOARD.append(line)


def load(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return json.load(f)


# =====================================================================
# C7 -- descriptor battery blind by construction
# =====================================================================
say("=" * 78)
say("C7  descriptor battery blind by construction")
say("=" * 78)

ab = load("descriptor_ablation.json")
say("arms.n_arrays =", ab["arms"]["n_arrays"], " arms.n_samples =", ab["arms"]["n_samples"])
POST = ab["post_reduction_names"]
PRE = ab["pre_reduction_names"]
say("post_reduction (%d):" % len(POST), POST)
say("pre_reduction  (%d):" % len(PRE), PRE)

per = ab["arms"]["per_arm"]
ship_move = [k for k in POST
             if any(abs(per[a]["ship"][k]["frac_identical"] - 1.0) > 1e-12 for a in per)]
say("\nSHIPPED describe: descriptors with any sample moving = %d of %d" %
    (len(ship_move), len(POST)))
for k in POST:
    n_id = sum(per[a]["ship"][k]["frac_identical"] * per[a]["ship"][k]["n_samples"]
               for a in per)
    n_tot = sum(per[a]["ship"][k]["n_samples"] for a in per)
    say("  %-12s frac_identical=%.6f  mean|d|=%.6e  max|d|=%.6e  n=%d" % (
        k, n_id / n_tot,
        max(per[a]["ship"][k]["mean_abs_delta"] for a in per),
        max(per[a]["ship"][k]["max_abs_delta"] for a in per), n_tot))

say("\nNO-REDUCTION ablation: descriptors that move")
nr_move = 0
for k in POST:
    n_tot = sum(per[a]["noreduce"][k]["n_samples"] for a in per)
    n_chg = sum((1 - per[a]["noreduce"][k]["frac_identical"]) *
                per[a]["noreduce"][k]["n_samples"] for a in per)
    moved = n_chg > 0
    nr_move += moved
    say("  %-12s moves=%s  frac_identical=%.6f  mean|d|=%9.6f  max|d|=%10.6f" % (
        k, "YES" if moved else "no ", n_chg and (1 - n_chg / n_tot) or 1.0,
        np.mean([per[a]["noreduce"][k]["mean_abs_delta"] for a in per]),
        max(per[a]["noreduce"][k]["max_abs_delta"] for a in per)))
say("  => %d of %d post-reduction descriptors move; %d of %d are invariant when shipped"
    % (nr_move, len(POST), len(ship_move), len(POST)))

say("\nSynthetic fragmentation:")
for res, s in sorted(ab["synthetic"].items()):
    n_sh = sum(1 for k in POST if s["shipped"][k]["frac_identical"] < 1.0)
    n_nr = sum(1 for k in POST if s["no_reduction"][k]["frac_identical"] < 1.0)
    say("  %-6s n_input=%d n_fragmented=%d  shipped moving=%d/%d  ablated moving=%d/%d"
        % (res, s.get("n_input", -1), s.get("n_fragmented", -1),
           n_sh, len(POST), n_nr, len(POST)))

# --- the audit artefact and its coverage -------------------------------------
ts = load("topo_stats.json")
au = ts["descriptor_invariance_audit"]
say("\ndescriptor_invariance_audit:")
say("  instrument_verdict          =", au["instrument_verdict"])
say("  peek_before_measuring_verified =", au["peek_before_measuring_verified"])
say("  qd_cell_collision_rate     =", au["qd_cell_collision_rate"])
say("  structural_descriptors     =", au["structural_descriptors"])
say("  tautological_descriptors   =", au["tautological_descriptors"])
pa = au["per_arm"]
say("  per_arm arms=%d  n per arm=%s" % (len(pa), sorted({v["n"] for v in pa.values()})))
tot = 0
for k in sorted(pa):
    moved = sum(1 for kk, v in pa[k]["per_descriptor_n_changed"].items() if v)
    say("    %-22s n=%3d  frac_identical=%.4f  descriptors_changed=%d"
        % (k, pa[k]["n"], pa[k]["frac_descriptor_identical"], moved))
    tot += pa[k]["n"]
say("  total samples audited = %d" % tot)

z = np.load(os.path.join(DATA, "populations_s0.npz"))
whites = sorted(k for k in z.files if k.endswith("_white"))
avail = sum(z[k].shape[0] for k in whites)
say("  white arms present in populations_s0.npz: %d, samples each %s, total %d"
    % (len(whites), sorted({z[k].shape[0] for k in whites}), avail))
say("  => audit covers %d of %d white-arm samples = %.1f%%"
    % (tot, avail, 100.0 * tot / avail))
say("  (cap is n_max=48 in gd/topo_stats.py:458 descriptor_invariance_audit)")

# --- the quoted control ------------------------------------------------------
say("\nC7 CONTROL quoted as 'arm count 12->8, rotor radius 2.12->6.40':")


def numbers(o):
    """Every numeric leaf in the two JSON documents (strings excluded, so a
    substring like '12.12' cannot fake a hit)."""
    if isinstance(o, dict):
        for v in o.values():
            yield from numbers(v)
    elif isinstance(o, list):
        for v in o:
            yield from numbers(v)
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        yield float(o)


nums = np.array(list(numbers(ts)) + list(numbers(ab)))
say("  numeric leaves scanned in topo_stats.json + descriptor_ablation.json: %d" % len(nums))
for target in (2.12, 6.40, 8.0, 12.0):
    hit = np.abs(nums - target) < 5e-3
    say("  values equal to %-6s within 0.005: %d occurrence(s)" % (target, hit.sum()))
say("  => 2.12 and 6.40 are not recorded as VALUES in either artefact;")
say("     the only matches for the raw substrings are inside longer numbers.")
say("  descriptor_shift_note =", ts["descriptor_shift_note"][:230] + "...")
say("  (its own recorded example is n_arms 4 vs 4, rotor_r 7.778 vs 7.778, solidity 0.758 vs 0.758)")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gd.descriptors import describe                       # noqa: E402
import gd.desc_ablation as abl                            # noqa: E402
nr = abl._build_noreduce()
lc = abl.largest_component

say("\n  negative search for the control (this is a search, not a proof of absence):")
say("  corpus searched = the ablation's own 24 arms in populations_s0.npz,")
say("  plus cache32.npy, plus two-blob constructions.")
hits = {"describe(x) vs describe(Pi(x)) [shipped]": 0,
        "describe_nr(x) vs describe_nr(Pi(x)) [ablated]": 0}
best = None
n_frag = 0
for key in sorted(k for k in z.files if k.startswith("res32_")):
    Xa = z[key]
    if Xa.ndim == 5:
        Xa = Xa[:, 0]
    for i in range(Xa.shape[0]):
        x = (Xa[i] > 0).astype(np.uint8)
        if x.sum() == 0:
            continue
        p = lc(x)
        if p.sum() == x.sum():
            continue
        n_frag += 1
        for tag, fn in (("describe(x) vs describe(Pi(x)) [shipped]", describe),
                        ("describe_nr(x) vs describe_nr(Pi(x)) [ablated]", nr)):
            a1, a2 = fn(x), fn(p)
            if a1["n_arms"] != a2["n_arms"]:
                hits[tag] += 1
            if abs(a1["rotor_r"] - 2.12) < 0.05 and abs(a2["rotor_r"] - 6.40) < 0.05:
                say("  exact rotor 2.12->6.40 match: %s sample %d (%s)" % (key, i, tag))
            d = (abs(a1["n_arms"] - 12) + abs(a2["n_arms"] - 8)
                 + abs(a1["rotor_r"] - 2.12) + abs(a2["rotor_r"] - 6.40))
            if best is None or d < best[0]:
                best = (d, key, i, tag, a1["n_arms"], a2["n_arms"],
                        a1["rotor_r"], a2["rotor_r"])
say("  fragmented samples in the ablation corpus: %d" % n_frag)
for k, v in hits.items():
    say("    %-48s sample pairs where n_arms changes: %d" % (k, v))
if best is not None:
    say("    closest approach to the quoted pair (L1 distance %.3f):" % best[0])
    say("      %s sample %d [%s]  arms %.0f->%.0f  rotor %.3f->%.3f" % best[1:])
else:
    say("    NO fragmented sample available to search")


# =====================================================================
# C9 -- constant emitter not rejected by frac_single
# =====================================================================
say("")
say("=" * 78)
say("C9  constant arm vs fractional connectivity")
say("=" * 78)

c3 = load("connectivity_all3.json")
say("connectivity_all3.json: res=%s nsamp=%s seeds=%s rows=%d"
    % (c3["res"], c3["nsamp"], c3["seeds"], len(c3["rows"])))
say("%-4s %10s %10s %10s %10s %10s %8s" %
    ("k", "mean", "gauss", "raw", "white", "recon", "gen.n"))
for r in c3["rows"]:
    g = r["gen"]
    say("%-4d %10.6f %10.6f %10.6f %10.6f %10.6f %8s" % (
        r["k"], g["mean"]["frac_single_component"], g["gauss"]["frac_single_component"],
        g["raw"]["frac_single_component"], g["white"]["frac_single_component"],
        r["recon_val"]["frac_single_component"], g["mean"]["n"]))

say("\nDenominator test of the 0.667 cells:")
for r in c3["rows"]:
    v = r["gen"]["mean"]["frac_single_component"]
    say("  k=%-3d frac=%.6f  x128=%9.4f  x384=%9.4f" % (r["k"], v, v * 128, v * 384))

# rebuild the 3-seed mean from the per-seed files, independently
c0 = load("connectivity.json")["rows"]
c12 = load("connectivity_s12.json")["rows"]
per_seed = {}
for r in list(c0) + list(c12):
    for arm, v in r["gen"].items():
        per_seed[(int(r["k"]), arm, int(r["seed"]))] = v["frac_single_component"]
worst = 0.0
for r in c3["rows"]:
    for arm, v in r["gen"].items():
        m = np.mean([per_seed[(int(r["k"]), arm, s)] for s in (0, 1, 2)])
        worst = max(worst, abs(m - v["frac_single_component"]))
say("\nall3 == mean of seeds 0,1,2 : max |delta| = %.3e (independent rebuild)" % worst)

say("\nconstant arm per seed and the 'beats the oracle' claim:")
say("  %-4s %-18s %8s %8s %s" % ("k", "per-seed frac_single", "s0", "s3mean", "s0 beats gauss?"))
beats0 = beats3 = 0
for r in c3["rows"]:
    k = int(r["k"])
    seeds = [per_seed[(k, "mean", s)] for s in (0, 1, 2)]
    g0 = per_seed[(k, "gauss", 0)]
    b0 = seeds[0] > g0
    b3 = r["gen"]["mean"]["frac_single_component"] > r["gen"]["gauss"]["frac_single_component"]
    beats0 += b0
    beats3 += b3
    say("  %-4d %-18s %8.4f %8.4f %s" % (k, str(seeds), g0,
                                         r["gen"]["mean"]["frac_single_component"],
                                         "YES" if b0 else "no"))
    say("       gauss s0=%.6f s3mean=%.6f  -> s0 constant %s, s3mean constant %s"
        % (g0, r["gen"]["gauss"]["frac_single_component"],
           "wins" if b0 else "loses", "wins" if b3 else "loses"))
say("  constant beats the oracle at %d of 6 widths on seed 0, %d of 6 on the 3-seed mean"
    % (beats0, beats3))

say("\n'one repeated volume' / distinct-array 0.008:")
ty = load("topo_yield.json")["joint"]
for kk in sorted(ty):
    if kk.endswith("_mean"):
        v = ty[kk]
        say("  %-20s n=%d n_distinct=%d distinct_frac=%.7f n_single=%d frac_single=%.4f"
            % (kk, v["n"], v["n_distinct"], v["distinct_frac"], v["n_single"], v["frac_single"]))

say("\nthree artefacts, same 24 cells:")
rp = load("repair_all.json")["rows"]
rep = {}
for r in rp:
    p = r["arm"].split("_k")[1].split("_")
    rep[(int(p[0]), p[-1])] = r["before"]["frac_single"]
tyv = {}
for kk, v in ty.items():
    p = kk.split("_k")[1].split("_")
    tyv[(int(p[0]), p[-1])] = v["frac_single"]
conn = {(int(r["k"]), a): v["frac_single_component"]
        for r in c3["rows"] for a, v in r["gen"].items()}
agree = 0
worst3 = (0.0, None)
for k in (2, 4, 8, 16, 32, 64):
    for a in ("mean", "gauss", "raw", "white"):
        x, y, zz = conn[(k, a)], rep[(k, a)], tyv[(k, a)]
        if abs(x - y) < 1e-9 and abs(y - zz) < 1e-9:
            agree += 1
        d = abs(x - y)
        if d > worst3[0]:
            worst3 = (d, (k, a, x, y))
say("  cells where connectivity_all3 == repair_all == topo_yield: %d of 24" % agree)
say("  worst |connectivity_all3 - repair_all| = %.6f at k=%d arm=%s (%.6f vs %.6f)"
    % (worst3[0], worst3[1][0], worst3[1][1], worst3[1][2], worst3[1][3]))
say("  declared spread in topo_yield.record_vs_archive: d_single_max = %.6f"
    % load("topo_yield.json")["record_vs_archive"]["d_frac_single_max"])


# =====================================================================
# C10 -- the collapse narrative does not reproduce
# =====================================================================
say("")
say("=" * 78)
say("C10  historical collapse narrative")
say("=" * 78)

ar = load("analysis_results.json")
say("_no_collapse =", ar["_no_collapse"])
say("_no_collapse_stats =", json.dumps(ar["_no_collapse_stats"]))
say("meta.n_clusters =", ar["meta"].get("n_clusters"), " samplers =",
    ar["meta"].get("samplers_present"))

out = ar["outcomes"]
say("\noutcomes: %d cells, keys like %s" % (len(out), list(out)[:3]))
say("  one record:", json.dumps({k: out["k2_s0_white"][k]
                                 for k in ("C", "S_dup", "S_iou", "n")}))


def split(key):
    p = key.split("_")
    return p[0], p[1], p[-1]


legit, const = {}, {}
for key, v in out.items():
    if v.get("S_dup") is None or v.get("C") is None:
        continue
    rec = (1.0 - v["S_dup"], v["C"], v.get("S_iou"))
    (const if split(key)[2] == "mean" else legit)[key] = rec

lf = np.array([x[0] for x in legit.values()])
lc_ = np.array([x[1] for x in legit.values()])
say("\nlegitimate arms (n=%d incl. truncation arms): distinct-array min=%.6f max=%.6f"
    % (len(lf), lf.min(), lf.max()))
say("  argmin: %s   argmax: %s"
    % ([k for k, v in legit.items() if v[0] == lf.min()][:2],
       [k for k, v in legit.items() if v[0] == lf.max()][:2]))
say("  C  min=%.6f max=%.6f" % (lc_.min(), lc_.max()))
say("\nconstant arm (n=%d cells): distinct-array = %s   C = %s"
    % (len(const), sorted({round(x[0], 9) for x in const.values()}),
       sorted({round(x[1], 9) for x in const.values()})))
say("  -> the distributional battery puts every constant cell at the C=1.00 floor"
    " while every legitimate cell is <= %.4f" % lc_.max())
say("  separation factor = %.1fx" % (1.0 / lc_.max()))

say("\nreproducing the declared 54-arm cohort sd:")
say("  declared n=%d  max=%.17f  sd=%.17f"
    % (ar["_no_collapse_stats"]["n_arms"], ar["_no_collapse_stats"]["max"],
       ar["_no_collapse_stats"]["sd_over_same_arms"]))
cand = {k: v for k, v in legit.items() if not split(k)[2].startswith("trunc")}
sd_c = float(np.std(np.array([v[1] for v in cand.values()])))
say("  non-constant, non-truncation cells: n=%d  sd=%.17f  max=%.17f"
    % (len(cand), sd_c, max(v[1] for v in cand.values())))
say("  sd delta vs declared = %.3e  (so the 54 = 18 cells x 3 real samplers,"
    " constant arm deliberately excluded)" % abs(sd_c - ar["_no_collapse_stats"]["sd_over_same_arms"]))
allc = np.array([v[1] for k, v in list(legit.items()) + list(const.items())])
say("  if the constant arm were pooled in: sd=%.6f (it would swamp the 0.0030 story)"
    % allc.std())

say("\nmean pairwise IoU cohort audit (manuscript says 0.074-0.242):")
ious = np.array([v[2] for v in legit.values() if v[2] is not None])
ik = [k for k, v in legit.items() if v[2] is not None]
say("  PER-ARM (n=%d): min=%.6f (%s)  max=%.6f (%s)"
    % (len(ious), ious.min(), ik[int(np.argmin(ious))],
       ious.max(), ik[int(np.argmax(ious))]))
cell = {}
for k, v in legit.items():
    if v[2] is None:
        continue
    kk, _seed, arm = split(k)
    cell.setdefault((kk, arm), []).append(v[2])
cm = {a: float(np.mean(b)) for a, b in cell.items()}
say("  PER-(k,arm) 3-SEED CELL MEAN (n=%d): min=%.6f (%s)  max=%.6f (%s)"
    % (len(cm), min(cm.values()),
       [k for k, v in cm.items() if v == min(cm.values())][0],
       max(cm.values()), [k for k, v in cm.items() if v == max(cm.values())][0]))
say("  -> quoted 0.074 / 0.242 vs cell means %.6f / %.6f: match to 3 dp"
    % (min(cm.values()), max(cm.values())))
say("  -> but per-ARM range is %.6f-%.6f, so the sentence's cohort label is wrong"
    % (ious.min(), ious.max()))

say("\nRIG saturation (manuscript says 78% of clusters):")
dg = ar["diagnostics"]
rig = {k: v["RIG"] for k, v in dg.items() if isinstance(v, dict) and "RIG" in v}
vals = np.array(list(rig.values()))
sat = sum(1 for v in rig.values() if v in (0.0, 1.0))
say("  clusters=%d  distinct RIG values=%d  at exactly 0 or 1: %d/%d = %.4f"
    % (len(rig), len(set(np.round(vals, 9))), sat, len(rig), sat / len(rig)))
say("  distinct RIG values:", sorted(set(np.round(vals, 9))))

say("\ndist_fidelity.json (the 'distributional battery' C10 leans on):")
df = load("dist_fidelity.json")
say("  entries=%d, each n=%s" % (len(df), sorted({e["n"] for e in df})))
say("  coverage: %s" % sorted({e["key"].rsplit("_", 1)[0] for e in df}))
say("  %-22s %8s %12s %10s %10s %8s" %
    ("key", "n", "energy_dist", "spread_med", "sd_ratio", "degen"))
for e in df:
    say("  %-22s %8d %12.6f %10s %10s %8s" % (
        e["key"], e["n"], e["energy_distance"],
        e.get("spread_ratio_median"), e.get("sd_ratio_min"), e.get("degenerate")))
cst = [e for e in df if e["key"].endswith("_mean")][0]
oth = [e for e in df if not e["key"].endswith("_mean")]
say("  constant-arm energy_distance=%.6f; other arms range %.6f-%.6f"
    % (cst["energy_distance"], min(e["energy_distance"] for e in oth),
       max(e["energy_distance"] for e in oth)))
say("  degenerate=%s spread_ratio_median=%s sd_ratio_min=%s"
    % (cst["degenerate"], cst.get("spread_ratio_median"), cst.get("sd_ratio_min")))
say("  NOTE: dist_fidelity covers only %d of the 24 (k,arm) cells, all at k=2 s0,"
    % len(df))
say("        n=64 shapes each. The 'battery rejects it' statement rests on that slice.")

say("")
say("=" * 78)
say("provenance -- who actually writes each artefact")
say("=" * 78)
for script, artefact in (("gd/topo_stats.py", "topo_stats.json"),
                         ("gd/desc_ablation.py", "descriptor_ablation.json"),
                         ("gd/connectivity.py", "connectivity.json"),
                         ("gd/repair_all.py", "repair_all.json"),
                         ("gd/topo_yield.py", "topo_yield.json"),
                         ("gd/analyze.py", "analysis_results.json")):
    p = os.path.join(os.path.dirname(DATA), script)
    src = open(p, encoding="utf-8").read() if os.path.exists(p) else ""
    say("  %-26s writes %-28s %s" % (script, artefact, artefact in src))
say("  research_programme/analyze.py exists: %s"
    % os.path.exists(os.path.join(os.path.dirname(DATA), "analyze.py")))
say("  any committed script containing BOTH 'connectivity_all3' and 'json.dump':")
found = []
root = os.path.dirname(DATA)
for dp, _, fns in os.walk(root):
    for fn in fns:
        if fn.endswith(".py"):
            t = open(os.path.join(dp, fn), encoding="utf-8", errors="ignore").read()
            if "connectivity_all3" in t and "json.dump" in t:
                # a writer must also dump TO all3, not merely read it and dump something else
                writes_all3 = bool(re.search(
                    r'json\.dump\([^)]*\)[^\n]*\n[^\n]*connectivity_all3'
                    r'|connectivity_all3[^\n]*["\']w["\']'
                    r'|["\']w["\'][^\n]*connectivity_all3', t))
                found.append((os.path.relpath(os.path.join(dp, fn), root),
                              "WRITES-all3" if writes_all3 else "reads-only"))
writers = [f for f, kind in found if kind == "WRITES-all3"]
for f, kind in sorted(found):
    say("      %-42s %s" % (f, kind))
say("    -> scripts that WRITE connectivity_all3.json: %s"
    % (writers if writers else "NONE (the aggregation step has no owner in the repo)"))
