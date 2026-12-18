"""Check whether the fixed synthetic scaffold explains the geometry-only pilot gain."""
from pathlib import Path
import json
# Reuse pilot definitions, not its top-level experiment.
source=Path('baseline-cpu/graft_ablation.py').read_text()
exec(source.split('train=[emmi(i)')[0].replace('import vtk\nfrom vtk.util.numpy_support import vtk_to_numpy\n', ''))

ids=(1426,13766,27240)
train=[emmi(i) for i in ids]
def raw(i):
    with np.load(Path('civil-graft-batch')/f'case-{i}'/'civilian_airframe_geometry_xyz.npz') as z:
        return z['scaffold'],z['occupancy']
scaffold,_=raw(ids[0])
assert all(np.array_equal(scaffold,raw(i)[0]) for i in (*ids,61))
_,full=raw(61)
f=np.argwhere(full);lo=f.min(0);hi=f.max(0);pitch=max(hi-lo)/(N-6)
q=np.stack(np.meshgrid(*[(np.arange(N)-(N-1)/2)*pitch+v for v in (lo+hi)/2.],indexing='ij'))
side=max(1,round(pitch))
shell=maximum_filter(scaffold&~binary_erosion(scaffold),size=side)
shell=torch.from_numpy(map_coordinates(shell,q,order=0,mode='constant'))[None,None]
_,hold,padded=emmi(61)
x,y,m=tensors([hold]); off=m*(1-torch.from_numpy(padded)[None,None])
assert not torch.any(shell&off.bool())
score=lambda logits: [float(loss(logits,y,z)) for z in (m,off)]
results=[]
for seed in (12,23,37):
    scores={}
    for arm,idx in [('wing_only',0),('grafted',1)]:
        xin,yin,min_=tensors([t[idx] for t in train])
        torch.manual_seed(seed); net=Pilot(); opt=torch.optim.AdamW(net.parameters(),lr=.01)
        for _ in range(28):
            opt.zero_grad();v=loss(net(xin),yin,min_);v.backward();opt.step()
        with torch.no_grad():
            p=net(x)
            scores[arm]=score(p)
            if arm=='wing_only':
                scores['wing_only_plus_fixed_scaffold']=score(torch.where(shell,torch.full_like(p,8.),p))
                assert scores[arm][1]==scores['wing_only_plus_fixed_scaffold'][1]
    results.append(dict(seed=seed,scores=scores))
mean={arm:np.mean([r['scores'][arm] for r in results],axis=0).tolist() for arm in results[0]['scores']}
out=dict(scope='geometry only; synthetic scaffold verified identical across cases; no equivalent scaffold for AeroVerse',metrics=['all masked','masked excluding scaffold'],scaffold_voxels=int(shell.sum()),results=results,mean=mean)
Path('baseline-cpu/graft_scaffold_control_receipt.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
