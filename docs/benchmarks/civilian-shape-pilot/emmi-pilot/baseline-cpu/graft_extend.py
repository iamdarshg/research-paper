"""Continue the pinned civilian geometry-only pilot, with a resumable check."""
from pathlib import Path
import json, hashlib, os
source=Path('baseline-cpu/graft_ablation.py').read_text()
exec(source.split('results=[]')[0])
root=Path('baseline-cpu/graft_extension')
expected_aligned_28=0.8719518780708313
root.mkdir(exist_ok=True)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
old=json.loads(Path('baseline-cpu/graft_ablation_receipt.json').read_text())
xp,yp,mp=tensors([t[1] for t in train])
fixed=(28,56,84,112)
rows=[]
for seed in old['seeds']:
    torch.manual_seed(seed)
    net=Pilot()
    opt=torch.optim.AdamW(net.parameters(),lr=.01)
    start=0
    for step in fixed:
        name=root/f'seed-{seed}-step-{step}.pt'
        if name.exists():
            st=torch.load(name,weights_only=True);assert (st['seed'],st['step'])==(seed,step)
            net.load_state_dict(st['model']);opt.load_state_dict(st['optimizer'])
        else:
            for _ in range(start,step):
                opt.zero_grad()
                v=loss(net(xp),yp,mp)
                assert torch.isfinite(v)
                v.backward();opt.step()
            tmp=name.with_suffix('.tmp')
            torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),seed=seed,step=step),tmp)
            os.replace(tmp,name)
        start=step
        with torch.no_grad():
            val={key:float(loss(net(x),y,m)) for key,(x,y,m) in tests.items()}
            mask=tests['Emmi_case61_complete'][2].bool()&~tests['Emmi_case61_off_scaffold'][2].bool()
            x,y,_=tests['Emmi_case61_complete']
            val['Emmi_case61_scaffold_region']=float(loss(net(x),y,mask))
            assert all(np.isfinite(list(val.values())))
            if step==28:
                ref=next(r for r in old['results'] if r['seed']==seed and r['arm']=='grafted')
                assert all(abs(val[k]-ref[k])<2e-4 for k in tests if k!='AeroVerse_civil_G99'),(val,ref)
            pre=net(xp)
            witness=Pilot()
            witness.load_state_dict(torch.load(name,weights_only=True)['model'])
            assert torch.equal(pre,witness(xp))
        rows.append(dict(seed=seed,step=step,train=float(loss(pre,yp,mp)),checkpoint=name.name,sha256=sha(name),**val))
        print(json.dumps(rows[-1]),flush=True)
    (root/'partial.json').write_text(json.dumps(rows,indent=2))
means={i:{k:float(np.mean([r[k] for r in rows if r['step']==i])) for k in [*tests,'Emmi_case61_scaffold_region','train']} for i in fixed}
assert abs(means[28]['AeroVerse_civil_G99']-expected_aligned_28)<2e-4
(root/'receipt_aligned.json').write_text(json.dumps(dict(scope='unchanged grafted civilian geometry-only pilot, three training examples, original masks, no holdout used for model selection, no aerodynamics',steps=fixed,means=means,rows=rows),indent=2)+'\n')
print(json.dumps(means),flush=True)
