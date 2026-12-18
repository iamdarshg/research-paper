"""Frozen civilian geometry-only evaluation on the published CRM-HL native surface."""
from pathlib import Path
import json,hashlib
p=Path('../crmhl.stl')
digest=hashlib.sha256(p.read_bytes()).hexdigest()
assert digest=='ab0f59a9e20f792db86bc387ff67b672193b0804d875371bb12c6e2c4008e3ce'
src=Path('baseline-cpu/graft_ablation.py').read_text().split('train=[emmi(i)')[0]
exec(src.replace('vtk.vtkOBJReader();r.SetFileName','vtk.vtkSTLReader();r.SetFileName'))
r=vtk.vtkSTLReader();r.SetFileName(str(p));r.Update()
native=r.GetOutput()
assert r.GetErrorCode()==0 and native.GetNumberOfPolys()==668138
b=np.array(native.GetBounds()).reshape(3,2)
# Original XYZ, positive-Y semispan. Do not reflect or synthesize geometry.
assert abs(b[1,0])<1e-6 and b[1,1]>b[2,1]-b[2,0]
y3=aero(p)
assert np.linalg.matrix_rank(np.argwhere(y3)-np.argwhere(y3).mean(0))==3
x,y,m=tensors([y3])
root=Path('baseline-cpu/graft_extension')
origin=json.loads((root/'receipt_aligned.json').read_text())
# Same metrics and uniform log-space combination as the G99 experiment.
definitions=Path('baseline-cpu/graft_confidence.py').read_text()
exec(definitions[definitions.index('def metrics'):definitions.index('netstore={}')] )
logits={}
for row in origin['rows']:
    k=(row['step'],row['seed'])
    f=root/row['checkpoint']
    assert hashlib.sha256(f.read_bytes()).hexdigest()==row['sha256']
    model=Pilot();model.load_state_dict(torch.load(f,weights_only=True)['model']);model.eval()
    with torch.no_grad():logits[k]=model(x)
seeds=(12,23,37)
compare={}
for step in (28,112):
    compare[f'mean_single_{step}']=aggregate([metrics(logits[step,seed],y,m) for seed in seeds])
    compare[f'three_seed_{step}']=metrics(mean([logits[step,seed] for seed in seeds]),y,m)
compare['all_four_checkpoints']=metrics(mean(list(logits.values())),y,m)
# Sanity baseline: extrapolate 1 voxel from observed surface, no trained weights.
vox=x[0,0].numpy()>0
grown=maximum_filter(vox,size=3)
simple=torch.from_numpy(np.where(grown,1.,-1.).astype('float32'))[None,None]
compare['one_voxel_dilation']=metrics(simple,y,m)
out=dict(case='geo_LHC001_AoA_4',sha256=digest,dataset='https://huggingface.co/datasets/nvidia/HiLiftAeroML',bounds=b.tolist(),triangles=native.GetNumberOfPolys(),source_frame='XYZ; X length, Y semispan, Z height',grid_shape=list(y3.shape),positive_voxels=int(y3.sum()),masked_positive_voxels=int((y*m).sum()),family='NASA CRM-HL (not Emmi or G99; pilot never trained on this)',scope='Single native half-span surface geometry; no mirroring, CFD target, retraining or method selection on CRM-HL.',summary=compare)
(root/'crmhl_independent_family_receipt.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
