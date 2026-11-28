p="gd/connectivity.py"
s=open(p,encoding="utf-8").read()
old='''        "occ_mean": float(np.mean(total) / (vox.shape[1] ** 3)),'''
assert old in s, "occ_mean line not found"
new='''        # BUGFIX (reviewer M1/M9): decoder output arrives as (n, 1, r, r, r), so vox.shape[1]
        # is the CHANNEL count (1), not the grid edge -- the old denominator was 1 and this
        # column silently reported a voxel COUNT while the corpus reference beside it was a
        # fraction. Use the trailing three axes explicitly.
        "occ_mean": float(np.mean(total) / int(np.prod(vox.shape[-3:]))),'''
s=s.replace(old,new)
open(p,"w",encoding="utf-8").write(s)
print("connectivity.py occ_mean fixed")
