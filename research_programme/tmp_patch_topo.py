import re

p = "gd/desc_topo.py"
s = open(p, encoding="utf-8").read()

s = s.replace(
    "        satellite_shift = []\n",
    "        entropy_shift = []\n        comp_shift = []\n        fill_shift = []\n",
)

s = s.replace(
    """            "satellite_shift_mean": float(np.mean(satellite_shift)) if satellite_shift else 0.0,
            "deleted_vs_shift_corr": (
                float(np.corrcoef(deleted_fracs, satellite_shift)[0, 1])
                if len(deleted_fracs) > 2 and np.std(satellite_shift) > 1e-12 else None
            ),""",
    """            "comp_entropy_shift_mean": float(np.mean(entropy_shift)) if entropy_shift else 0.0,
            "n_comp_shift_mean": float(np.mean(comp_shift)) if comp_shift else 0.0,
            "label_fill_shift_mean": float(np.mean(fill_shift)) if fill_shift else 0.0,
            "corr_deleted_vs_entropy": _corr(deleted_fracs, entropy_shift),
            "corr_deleted_vs_ncomp": _corr(deleted_fracs, comp_shift),
            "corr_deleted_vs_fill": _corr(deleted_fracs, fill_shift),""",
)

s = s.replace(
    """    corrs = [r["deleted_vs_shift_corr"] for r in rows.values()
             if r["deleted_vs_shift_corr"] is not None]
    mean_corr = float(np.mean(corrs)) if corrs else None""",
    """    corrs = {}
    for key in ("corr_deleted_vs_entropy", "corr_deleted_vs_ncomp", "corr_deleted_vs_fill"):
        vals = [r[key] for r in rows.values() if r[key] is not None]
        corrs[key] = float(np.mean(vals)) if vals else None""",
)

s = s.replace(
    '''            "mean_corr_deleted_mass_vs_shift": mean_corr,''',
    '''            "corr_deleted_mass_vs_shift": corrs,''',
)

s = s.replace(
    '''    print(f"  corr(deleted mass, shift)                : {mean_corr}")''',
    '''    for kk, vv in corrs.items():
        print(f"  {kk:40s}: {vv}")''',
)

s = s.replace(
    "def summarise_shifts(arms: dict) -> dict:",
    '''def _corr(a: list, b: list):
    """Pearson correlation, or None when either series is constant or too short."""
    if len(a) < 3 or len(a) != len(b):
        return None
    va, vb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if va.std() < 1e-12 or vb.std() < 1e-12:
        return None
    return float(np.corrcoef(va, vb)[0, 1])


def summarise_shifts(arms: dict) -> dict:''',
)

open(p, "w", encoding="utf-8").write(s)
print("patched ok")
for probe in ("satellite_shift", "mean_corr", "deleted_vs_shift_corr"):
    print(probe, "->", probe in s)