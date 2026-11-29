"""Add the desc_topo stage to the build and pin its four numbers in the verifier."""

p = "gd/build_paper.py"
s = open(p, encoding="utf-8").read()
s = s.replace(
    'for g in ["sec_res48.py", "sec_blind_res.py"]:',
    'for g in ["sec_res48.py", "sec_blind_res.py", "sec_desc_topo.py"]:',
)
if "desc_topo.py" not in s.split("def main")[0]:
    s = s.replace(
        '    # 1. Regenerate every table that has a generator.',
        '    # 0. Recompute the descriptor-suite comparison.  It is a pure function of the\n'
        '    #    recorded populations and the source, so it is cheap and must precede the prose\n'
        '    #    regenerator that quotes it.\n'
        '    p = ROOT / "gd" / "desc_topo.py"\n'
        '    if p.exists():\n'
        '        r = run([sys.executable, str(p)])\n'
        '        print(f"desc_topo: rc={r.returncode} {r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""}")\n'
        '        if r.returncode != 0:\n'
        '            print(r.stderr[-2000:])\n'
        '            return 1\n'
        '\n'
        '    # 1. Regenerate every table that has a generator.',
    )
open(p, "w", encoding="utf-8").write(s)
print("build patched:", "sec_desc_topo.py" in s, "desc_topo.py" in s)

p = "gd/verify_numbers.py"
s = open(p, encoding="utf-8").read()
anchor = """    # --- C12: corpus census --------------------------------------------------"""
add = '''    # --- C18: topology-aware descriptor suite --------------------------------
    pt = dt["pooled"]
    cc = pt["corr_deleted_mass_vs_shift"]
    checks.append(("C18 arms", f"${pt['n_arms']}$"))
    checks.append(("C18 samples", f"${pt['n_projection_is_identity'] + pt['n_projection_removed_something']}$"))
    checks.append(("C18 identity cases", f"${pt['n_projection_is_identity']}$"))
    checks.append(("C18 removal cases", f"${pt['n_projection_removed_something']}$"))
    checks.append(("C18 rate moved | identity",
                   f"${100.0 * pt['mean_rate_moved_when_identity']:.0f}\\\\%$"))
    checks.append(("C18 rate moved | removal",
                   f"${100.0 * pt['mean_rate_moved_when_removed']:.0f}\\\\%$"))
    checks.append(("C18 corr deleted vs entropy", f"${cc['corr_deleted_vs_entropy']:.2f}$"))
    checks.append(("C18 corr deleted vs ncomp", f"${cc['corr_deleted_vs_ncomp']:.2f}$"))
    checks.append(("C18 corr deleted vs fill", f"${cc['corr_deleted_vs_fill']:.2f}$"))

'''
if "C18" not in s:
    s = s.replace(anchor, add + anchor)

# load desc_topo.json alongside the other artefacts
load_anchor = "def build_checks():"
if "desc_topo.json" not in s:
    s = s.replace(
        load_anchor,
        'def build_checks():\n'
        '    with open(os.path.join(PROG, "data", "desc_topo.json"), encoding="utf-8") as f:\n'
        '        dt = json.load(f)\n',
    )
open(p, "w", encoding="utf-8").write(s)
print("verifier patched:", "C18" in s, "desc_topo.json" in s)