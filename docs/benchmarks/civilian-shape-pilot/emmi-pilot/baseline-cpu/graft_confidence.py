"""Fixed probability ensembles for the civilian geometry-only reconstruction pilot."""
from pathlib import Path
import json,hashlib
src=Path('baseline-cpu/graft_ablation.py').read_text()
exec(src.split('results=[]')[0])
root=Path('baseline-cpu/graft_extension')
origin=json.loads((root/'receipt_aligned.json').read_text())
domains={'Emmi_case61_full':tests['Emmi_case61_complete'],
         'Emmi_case61_wing_region':tests['Emmi_case61_off_scaffold'],
         'AeroVerse_G99':tests['AeroVerse_civil_G99']}
steps=(28,56,84,112);seeds=(12,23,37)
def probs(net,x,mirror=False):
    if mirror:
        # Matched geometric view transform: reflect the visible input AND its mask.
        return net(x.flip((3,))).flip((3,))
    return net(x)
def metrics(l,y,m):
    p=l.sigmoid()
    q=m.bool(); real=y.bool()&q; empty=~y.bool()&q
    v=p>=.5; inter=int((v&real).sum());union=int(((v|y.bool())&q).sum())
    return dict(loss=float(loss(l,y,m)),positive_bce=float(F.softplus(-l[real]).mean()),negative_bce=float(F.softplus(l[empty]).mean()),iou=inter/union,high_confidence_misses=int((real&(p<.05)).sum()),extras=int((empty&v).sum()),positives=int(real.sum()))
def mean(v):
    logits=torch.stack(v)
    return torch.logsumexp(F.logsigmoid(logits),dim=0)-torch.logsumexp(F.logsigmoid(-logits),dim=0)
def aggregate(rows):
    return {k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
netstore={}
for row in origin['rows']:
    k=(row['step'],row['seed'])
    f=root/row['checkpoint'];assert hashlib.sha256(f.read_bytes()).hexdigest()==row['sha256']
    n=Pilot();n.load_state_dict(torch.load(f,weights_only=True)['model']);n.eval()
    netstore[k]=n
all_scores={};detail={}
with torch.no_grad():
  for d,(x,y,m) in domains.items():
    native={(s,b):probs(netstore[s,b],x) for s in steps for b in seeds}
    mirror={(s,b):probs(netstore[s,b],x,True) for s in steps for b in seeds}
    # All ensembles use fixed uniform weights, never fit to evaluation cases.
    raw={(i,b):metrics(native[i,b],y,m) for i in steps for b in seeds}
    row={}
    for i in (28,112):
        row[f'mean_single_{i}']=aggregate([raw[i,b] for b in seeds])
        row[f'three_seed_{i}']=metrics(mean([native[i,b] for b in seeds]),y,m)
        row[f'three_seed_mirror_{i}']=metrics(mean([a[i,b] for a in (native,mirror) for b in seeds]),y,m)
    row['all_four_checkpoints']=metrics(mean(list(native.values())),y,m)
    row['all_four_checkpoints_mirror']=metrics(mean([*native.values(),*mirror.values()]),y,m)
    if d=='AeroVerse_G99':
        detail[d]={}
        for k,rr in enumerate(sample):
            q=slice(k,k+1);name=rr['path']
            detail[d][name]={f'mean_single_{i}':aggregate([metrics(native[i,b][q],y[q],m[q]) for b in seeds]) for i in (28,112)}
            detail[d][name]['three_seed_112']=metrics(mean([native[112,b][q] for b in seeds]),y[q],m[q])
            detail[d][name]['three_seed_mirror_112']=metrics(mean([a[112,b][q] for a in (native,mirror) for b in seeds]),y[q],m[q])
            detail[d][name]['all_four_checkpoints']=metrics(mean([a[q] for a in native.values()]),y[q],m[q])
    all_scores[d]=row
# Compare the unchanged reference before interpreting the ensembles.
assert abs(all_scores['AeroVerse_G99']['mean_single_112']['loss']-1.033088)<1e-5
result={'scope':'geometry only; fixed uniform probability mixtures, no retraining or evaluation fitting; repeated exploratory benchmark, not a new independent family', 'metrics':all_scores,'aero_per_geometry':detail['AeroVerse_G99']}
(root/'confidence_ensemble_receipt.json').write_text(json.dumps(result,indent=2)+'\n')
for d,rr in all_scores.items():
    print(d,{k:tuple(round(v[z],5) for z in ('loss','iou','high_confidence_misses','positive_bce')) for k,v in rr.items()})
