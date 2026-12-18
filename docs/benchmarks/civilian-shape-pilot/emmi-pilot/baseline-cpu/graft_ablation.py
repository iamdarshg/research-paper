"""Geometry-only civilian denoising ablation; no aerodynamic labels inherited."""
import json,hashlib
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_erosion,maximum_filter,map_coordinates
import vtk
from vtk.util.numpy_support import vtk_to_numpy
import torch
from torch import nn
import torch.nn.functional as F
from paper_metric_excerpt import balanced_voxel_bce_with_logits, soft_dice_loss_with_logits
from cfd_coefficient_loss import add_cfd_coefficient_loss
torch.set_num_threads(2)
N=32
def emmi(i):
    p=Path('civil-graft-batch')/f'case-{i}'/'civilian_airframe_geometry_xyz.npz'
    with np.load(p) as z:
        wing,full,scaffold=[z[k] for k in ('wing','occupancy','scaffold')]
    f=np.argwhere(full)
    lo=f.min(0);hi=f.max(0)
    center=(lo+hi)/2.; pitch=max(hi-lo)/(N-6)
    q=np.stack(np.meshgrid(*[(np.arange(N)-(N-1)/2)*pitch+v for v in center],indexing='ij'))
    side=max(1,round(pitch))
    out=[]
    for v in (wing,full,scaffold):
        shell=v&~binary_erosion(v) if v is not scaffold else maximum_filter(v,size=side*2)
        out.append(map_coordinates(maximum_filter(shell,size=side),q,order=0,mode='constant').astype('float32'))
    assert all(t.sum()>15 for t in out)
    return out
def aero(p):
    r=vtk.vtkOBJReader();r.SetFileName(str(p));r.Update();m=r.GetOutput()
    assert r.GetErrorCode()==0 and m.GetNumberOfPolys()>1000
    b=np.array(m.GetBounds()).reshape(3,2);scale=max(np.ptp(b,axis=1))/(N-6);o=b.mean(1)-scale*(N-1)/2
    triangle=vtk.vtkTriangleFilter(); triangle.SetInputData(m);triangle.Update()
    poly=triangle.GetOutput()
    vert=vtk_to_numpy(poly.GetPoints().GetData()).astype('float64')
    faces=vtk_to_numpy(poly.GetPolys().GetConnectivityArray()).reshape(-1,3)
    occ=np.zeros((N,N,N),dtype=bool)
    def paint(points):
        q=np.floor((points-o)/scale+.5).astype(int)
        assert np.all((q>=0)&(q<N))
        occ[tuple(q.T)]=1
    paint(vert)
    tri=vert[faces]
    sizes=np.max(np.linalg.norm(tri-np.roll(tri,1,axis=1),axis=-1),axis=1)
    for (a,b,c),d in zip(tri[sizes>scale*.45],sizes[sizes>scale*.45]):
        k=max(1,int(np.ceil(d/(scale*.38))))
        for i in range(k+1):
            j=np.arange(k-i+1)[:,None]
            paint(a+(b-a)*i/k+(c-a)*j/k)
    assert occ.sum()>15 and np.all(np.ptp(np.argwhere(occ),axis=0)>2)
    return occ.astype('float32')
def loss(logits,y,mask, *, cfd_prediction=None, cfd_identities=None, cfd_labels=None, cfd_weight=0.):
    keep=mask.bool()
    t=y[keep].view(1,-1); logits=logits[keep].view(1,-1)
    geometry=balanced_voxel_bce_with_logits(logits,t)+soft_dice_loss_with_logits(logits,t)
    return add_cfd_coefficient_loss(geometry,cfd_prediction,cfd_identities,cfd_labels,weight=cfd_weight)[0]
def tensors(vols):
    y=torch.tensor(np.stack(vols))[:,None]
    m=torch.zeros_like(y);m[:,:,5:28,4:28,6:26]=1
    # Deterministic block observation mask, same for both arms.
    zz,yy,xx=torch.meshgrid(*[torch.arange(N)]*3,indexing='ij')
    m*=((zz//3+yy//4+xx//4)%3!=0)
    return torch.cat([y*(1-m),m],dim=1),y,m
class Pilot(nn.Module):
    def __init__(self):
        super().__init__();self.e=nn.Sequential(nn.Conv3d(2,6,3,padding=1),nn.SiLU(),nn.Conv3d(6,6,3,padding=1),nn.SiLU());self.b=nn.Sequential(nn.AvgPool3d(2),nn.Conv3d(6,10,3,padding=1),nn.SiLU(),nn.ConvTranspose3d(10,6,2,2));self.o=nn.Conv3d(12,1,1)
    def forward(self,x):
        e=self.e(x);return self.o(torch.cat([e,self.b(e)],1))
train=[emmi(i) for i in (1426,13766,27240)]
_,hold,scaffold=emmi(61)
d=Path('../aeroversesources')
sample=json.loads((d/'sample_manifest.json').read_text())
avs=[]
for row in sample:
    p=d/row['local'];assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
    avs.append(aero(p))
    assert p.name.startswith("G99-"), "No verified orientation for this family"
from geometry_frames import to_training_frame
tests={'Emmi_case61_complete':tensors([hold]),'AeroVerse_civil_G99':tensors([to_training_frame(a,source_frame='aeroverse_g99_y_up') for a in avs])}
tests['Emmi_case61_off_scaffold']=(*tests['Emmi_case61_complete'],)
x,y,m=tests['Emmi_case61_off_scaffold']; tests['Emmi_case61_off_scaffold']=(x,y,m*(1-torch.from_numpy(scaffold)[None,None]))
results=[]
for seed in (12,23,37):
 for arm,idx in [('wing_only',0),('grafted',1)]:
    x,y,m=tensors([t[idx] for t in train])
    torch.manual_seed(seed); net=Pilot(); opt=torch.optim.AdamW(net.parameters(),lr=.01)
    for _ in range(28):
        opt.zero_grad();v=loss(net(x),y,m);v.backward();opt.step()
    with torch.no_grad(): row={key:float(loss(net(x),y,m)) for key,(x,y,m) in tests.items()}
    results.append(dict(seed=seed,arm=arm,train_loss=float(v.detach()),**row))
    print(results[-1],flush=True)
summary={k:{arm:float(np.mean([r[k] for r in results if r['arm']==arm])) for arm in ('wing_only','grafted')} for k in tests}
out=dict(scope='civilian geometry denoising smoke, uses the pinned paper balanced BCE + soft Dice metric helpers; no original research model or aerodynamic comparison',train_cases=[1426,13766,27240],held_out_emmi=[61],held_out_aeroverse=[r['path'] for r in sample],seeds=[12,23,37],results=results,summary=summary)
Path('baseline-cpu/graft_ablation_receipt_aligned.json').write_text(json.dumps(out,indent=2)+'\n')
print(summary)
