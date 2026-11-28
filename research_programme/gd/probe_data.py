import numpy as np, json, os, glob
d = r"D:\CodeProjects\research-paper\data\aircraftverse_2k\voxels"
fs = sorted(glob.glob(os.path.join(d,"*.npy")))
print("n files", len(fs))
a = np.load(fs[0])
print("shape", a.shape, "dtype", a.dtype, "min/max", a.min(), a.max())
print("unique vals (first 10)", np.unique(a)[:10], "n_unique", len(np.unique(a)))
# occupancy stats over a sample
rng = np.random.default_rng(0)
idx = rng.choice(len(fs), 200, replace=False)
occ=[]; uniq=[]
for i in idx:
    v = np.load(fs[i])
    occ.append(float(v.mean())); uniq.append(len(np.unique(v)))
occ=np.array(occ)
print("occ mean %.5f median %.5f min %.5f max %.5f" % (occ.mean(), np.median(occ), occ.min(), occ.max()))
print("n_unique distribution", np.unique(uniq, return_counts=True))
# check if any are >1 (non-binary)
vbig=[fs[i] for i in idx if len(np.unique(np.load(fs[i])))>2][:3]
print("non-binary examples", vbig)
