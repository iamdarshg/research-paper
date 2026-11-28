import numpy as np, os, glob, json
from PIL import Image
d = r"D:\CodeProjects\research-paper\data\aircraftverse_2k\voxels"
fs = sorted(glob.glob(os.path.join(d,"*.npy")))
out = r"D:\CodeProjects\research-paper\research_programme\figs"
os.makedirs(out, exist_ok=True)
idx = [0, 5, 20, 100, 400, 900]
tiles=[]
for i in idx:
    v = np.load(fs[i])
    # 3 orthographic max-projections
    pxy = v.max(axis=2).T   # top view (x-y)
    pxz = v.max(axis=1).T   # side
    pyz = v.max(axis=0).T   # front
    row = np.concatenate([pxy, np.ones((96,4)), pxz, np.ones((96,4)), pyz], axis=1)
    tiles.append(row); tiles.append(np.zeros((6, row.shape[1])))
img = np.concatenate(tiles, axis=0)
Image.fromarray((img*255).astype(np.uint8)).resize((img.shape[1]*2, img.shape[0]*2), Image.NEAREST).save(os.path.join(out,"corpus_orthographic.png"))
print("saved", img.shape)
# also print bounding boxes / descriptor stats
res=[]
for i in idx:
    v=np.load(fs[i]); nz=np.argwhere(v>0.5)
    lo=nz.min(0); hi=nz.max(0)
    res.append({"file":os.path.basename(fs[i]),"bbox":(hi-lo+1).tolist(),"n":int(v.sum())})
print(json.dumps(res,indent=1))
