p="gd/topo_figures.py"
s=open(p,encoding="utf-8").read()

old = """def _census_index(d):
    \"\"\"connectivity.json layout: {res, nsamp, reference:{corpus_train,corpus_val}, rows:[...]}
    rows carry {k, seed, recon_val, recon_train, gen:{mean,gauss,raw,white}}.
    Returns (ks, cells) where cells[k] = {arm: stats}, arm in recon/gauss/raw/white/mean.
    \"\"\"
    rows = d.get("rows") or []
    if not rows:
        return [], {}
    cells = {}
    for r in rows:
        k = int(r["k"])
        cur = cells.setdefault(k, {})
        cur["recon"] = r.get("recon_val", {})
        for a, v in (r.get("gen") or {}).items():
            cur[a] = v
    return sorted(cells), cells
"""

new = '''def _census_index(d):
    """Aggregate the connectivity census over training seeds.

    Layout: {res, nsamp, reference:{corpus_train,corpus_val}, rows:[{k, seed, recon_val,
    recon_train, gen:{mean,gauss,raw,white}}]}. Multiple rows may share a k (one per seed);
    we average the per-arm quantities over seeds and carry the seed-to-seed standard
    deviation so the figure can show it. Returns (ks, cells, stds) where cells[k][arm] is a
    dict of meaned scalar fields and stds[k][arm] maps field -> sd over seeds.
    """
    rows = d.get("rows") or []
    if not rows:
        return [], {}, {}
    buckets = {}
    for r in rows:
        k = int(r["k"])
        b = buckets.setdefault(k, {})
        b.setdefault("recon", []).append(r.get("recon_val", {}))
        for a, v in (r.get("gen") or {}).items():
            b.setdefault(a, []).append(v)
    cells, stds = {}, {}
    for k, b in buckets.items():
        cells[k], stds[k] = {}, {}
        for a, lst in b.items():
            keys = [kk for kk in lst[0] if isinstance(lst[0][kk], (int, float))]
            cells[k][a] = {kk: float(np.mean([x.get(kk, np.nan) for x in lst])) for kk in keys}
            stds[k][a] = {kk: float(np.std([x.get(kk, np.nan) for x in lst], ddof=1))
                          if len(lst) > 1 else 0.0 for kk in keys}
            cells[k][a]["_n_seeds"] = len(lst)
    return sorted(cells), cells, stds
'''
assert old in s
s = s.replace(old, new)

# fig_census: use aggregation + error bars + load the 3-seed file
old2 = """    d = load("connectivity.json")
    if not d:
        return
    ks, cells = _census_index(d)
    if not ks:
        print("  SKIP fig_topo_census: no rows")
        return"""
new2 = """    d = load("connectivity_all3.json") or load("connectivity.json")
    if not d:
        return
    ks, cells, stds = _census_index(d)
    if not ks:
        print("  SKIP fig_topo_census: no rows")
        return"""
assert old2 in s
s = s.replace(old2, new2)

old3 = """    for a in have:
        y = [cells[k][a]["frac_single_component"] for k in ks]
        ax[0].plot(ks, y, "o-", color=C[a], label=a, ms=3.5, lw=1.2)"""
new3 = """    nseed = max((cells[ks[0]][a].get("_n_seeds", 1) for a in have), default=1)
    for a in have:
        y = [cells[k][a]["frac_single_component"] for k in ks]
        e = [stds[k].get(a, {}).get("frac_single_component", 0.0) for k in ks]
        if any(e):
            ax[0].errorbar(ks, y, yerr=e, fmt="o-", color=C[a], label=a, ms=3.5, lw=1.2,
                           capsize=2, elinewidth=0.8)
        else:
            ax[0].plot(ks, y, "o-", color=C[a], label=a, ms=3.5, lw=1.2)"""
assert old3 in s
s = s.replace(old3, new3)
open(p,"w",encoding="utf-8").write(s)
print("patched topo_figures.py")
