"""Geometry-only calibration; outer evaluation is constructed after selection."""
from pathlib import Path
import json
from geometry_frames import to_training_frame
source=Path('baseline-cpu/graft_ablation.py').read_text()
exec(source.split('train=[emmi(i)')[0].replace('import vtk\nfrom vtk.util.numpy_support import vtk_to_numpy\n',''))
ids=(1426,13766,27240)
steps=(28,112)
seeds=(12,23,37)
grid=(.5,.625,.8,1.,1.25,1.6,2.,2.5,3.2,4.)
root=Path('baseline-cpu/graft_extension')
single=[emmi(i)[1] for i in ids]
val={s:[] for s in steps}
# Each calibration prediction is from weights that never saw that geometry.
for i,case in enumerate(ids):
    xin,yin,min_=tensors([v for j,v in enumerate(single) if i!=j])
    xv,yv,mv=tensors([single[i]])
    for seed in seeds:
        torch.manual_seed(seed)
        net=Pilot()
        opt=torch.optim.AdamW(net.parameters(),lr=.01)
        for step in range(1,steps[-1]+1):
            opt.zero_grad()
            l=loss(net(xin),yin,min_)
            assert torch.isfinite(l)
            l.backward();opt.step()
            if step in steps:
                with torch.no_grad():val[step].append((net(xv),yv,mv))
    print('validation case',case,flush=True)
scores={s:{t:float(np.mean([float(loss(p/t,y,m)) for p,y,m in val[s]])) for t in grid} for s in steps}
T={s:min(scores[s],key=scores[s].get) for s in steps}
print('locked temperatures',T,flush=True)
(root/'calibration_selection.json').write_text(json.dumps(dict(selection='leave-one-geometry-out, training partition only',validation_cases=ids,temperature=T,validation_grid=scores),indent=2)+'\n')
# Neither outer evaluation domain participates in temperature choice.
import vtk
from vtk.util.numpy_support import vtk_to_numpy
d=Path('../aeroversesources')
manifest=json.loads((d/'sample_manifest.json').read_text())
external=[]
for row in manifest:
    p=d/row['local']
    assert p.name.startswith('G99-') and hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
    external.append(to_training_frame(aero(p),source_frame='aeroverse_g99_y_up'))
_,hold,_=emmi(61)
domains={'Emmi 61':tensors([hold]),'AeroVerse G99':tensors(external)}
existing=json.loads((root/'receipt_aligned.json').read_text())
report=[]
for row in existing['rows']:
    s=row['step']
    if s not in steps:continue
    p=root/row['checkpoint']
    assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
    n=Pilot();n.load_state_dict(torch.load(p,weights_only=True)['model'])
    for d,(x,y,m) in domains.items():
        with torch.no_grad():
            p=n(x)
            keep=m.bool()
            z=y.bool()
            pred=p>=0
            assert torch.equal(pred,(p/T[s])>=0)
            hits=(pred&z&keep).sum()
            union=((pred|z)&keep).sum()
            report.append(dict(domain=d,seed=row['seed'],step=s,raw=float(loss(p,y,m)),calibrated=float(loss(p/T[s],y,m)),iou=float(hits/union)))
summary={d:{s:{k:float(np.mean([r[k] for r in report if r['domain']==d and r['step']==s])) for k in ('raw','calibrated','iou')} for s in steps} for d in domains}
(root/'calibration_receipt.json').write_text(json.dumps(dict(temperature=T,frames={'Emmi 61':'emmi_z_up','AeroVerse G99':'aeroverse_g99_y_up'},summary=summary,rows=report),indent=2)+'\n')
print(json.dumps(summary),flush=True)
