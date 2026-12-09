# Re-review: guarded CPU pilot runner (post-remediation)

You are an independent code reviewer. Do not use tools, do not edit files, do not run anything, do not open the machine. Everything you need is in this prompt.

Context: a pilot runner imports a frozen PyTorch `ldm.py` via `importlib`, strips the whole `research-programme` subtree from `sys.path`, creates a `torch-generator`, and runs DDIM 20 steps on CPU with three named regimes. It has run ONCE end-to-end and completed (three `.npy` cases, manifest hashed). That run produced a sparse, non-aircraft-like result. The result is already treated as negative in the paper, and re-tuning is a separate preregistered question. You are NOT being asked to approve the science.

Production changes since a previous review that have NOT been re-reviewed:
- import provenance check: resolved `__file__` equality and rejection of any loaded `gd` module outside `FROZEN`
- stability re-checks immediately before loading model, prior, VAE, targets
- terminal receipt is emitted on all parent exceptions (watchdog error, NaN JSON, memory probe failure), not just the happy path
- `record_case` writes the `.npy` then hashes its own bytes before the projection is recorded
- admission threshold is 4 GiB free and a 4 GiB child RSS watchdog (was 1.5 GiB by a unit error); the launch threshold must cover the watchdog cap
- admission history is written on refusal with attempt counts

Your job: find the most serious remaining defects in the code below. Priority order:

1. Correctness faults that could silently produce wrong geometry, wrong receipts, or a false "complete".
2. Provenance gaps that could let a non-frozen module or a mutated checkpoint influence output.
3. Divergence between what the manuscript will claim and what the code actually proves. The manuscript currently claims the pilot ran once, the samples are sparse, and the result is negative.
4. Old code or fallbacks that should be retired.
5. Anything you would consider a blocking defect for publication.

For each finding: title, severity (Critical/Important/Minor), file and code excerpt, a one-line description, and a minimal remedy. If a feature is fine, say nothing about it. Cap at 15 findings. End with one sentence stating whether any finding would block publication of the negative result.

Return only the review text (no preamble, no farewell).

## Source files



## FILE: research_programme\release_dec07\pilot_runner.py

```python
"""Fixed protocol-v2 CPU pilot. No Torch imports except inside the guarded child.

Run only via --run after tests/review and a fresh resource gate. There is no retry,
training, GPU, CFD or parameter-tuning interface. Outputs are exploratory only.
"""
from __future__ import annotations
import argparse
import ast
import ctypes
import importlib.util
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
import zipfile

import pilot_safety as safety

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / 'docs/aegis/work/2026-12-07-aircraft-paper'
FROZEN = WORK / 'evidence-v2/research_programme'
LIVE = Path('D:/CodeProjects/research-paper/research_programme')
OUT = HERE / 'pilot_epoch3000_v2'
SOURCES = {
    'prior': (LIVE/'runs_ldm/diff_s0.pt', '7c4ada716b43441299e0c77f944774e4d5147a23dc976f8c2cea324b7d18835b'),
    'vae': (LIVE/'runs_ldm/vae.pt', 'cd81db42ec3d2f6ca75c857fe0d180b670e686468fd0232cee3f6c79ff32c973'),
    'normalization': (LIVE/'runs_ldm/latents.npz', 'e056cfe3f447a3e6663aa4892e3d99fcddae227121db16d680828cc14abd666c'),
    'model': (FROZEN/'gd/ldm.py', '131c502d04232e40b9b2decb2d248c3b2f6781a16d8a856e3d9b2793a3dcb472'),
    'targets': (FROZEN/'data/regime_targets.json', '649b9d5a361fe87ac13fef1291b37c62f83299fd78e73a581338e6663e33a10c'),
    'protocol': (WORK/'pilot-protocol-v2.md', 'd60dc907c29ed68b6467689d186f6d912a330dd7e6ab301f32ba7c22c0b086a3'),
}


def write_json(path, data, *, exclusive=True):
    """Atomic task-owned receipt updates; new artifacts use exclusive mode."""
    path=Path(path)
    text=json.dumps(data, indent=2, allow_nan=False)
    if exclusive:
        with path.open('x', encoding='utf-8') as f: f.write(text)
    else:
        tmp=path.with_name(path.name+'.tmp')
        with tmp.open('x', encoding='utf-8') as f:
            f.write(text); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)


def read_whitening(path):
    arrays=[]
    with zipfile.ZipFile(path) as archive:
        for name in ('mu.npy','sd.npy'):
            matches=[e for e in archive.infolist() if e.filename==name]
            if len(matches)!=1 or matches[0].file_size>65536:
                raise ValueError('normalization ZIP entry missing/duplicate or exceeds cap')
            raw=archive.read(matches[0])
            if raw[:6]!=b'\x93NUMPY':raise ValueError('invalid NPY magic')
            version=raw[6:8]
            if version==b'\x01\x00': width,offset=2,10
            elif version==b'\x02\x00': width,offset=4,12
            else:raise ValueError('unsupported NPY version')
            size=int.from_bytes(raw[8:8+width],'little')
            if size>10000 or len(raw)<offset+size:raise ValueError('NPY header cap/truncation')
            header=ast.literal_eval(raw[offset:offset+size].decode('latin1'))
            if tuple(header['shape'])!=(1,96,1,1,1) or header['fortran_order'] is not False:
                raise ValueError('normalization shape/order mismatch')
            dtype=header['descr']
            if dtype not in ('<f4','<f8'):raise ValueError('normalization floating dtype mismatch')
            nbytes=4 if dtype=='<f4' else 8
            payload=raw[offset+size:]
            if len(payload)!=96*nbytes:raise ValueError('normalization payload size mismatch')
            arrays.append(list(struct.unpack('<96'+('f' if nbytes==4 else 'd'),payload)))
    safety.validate_whitening(*arrays,(1,96,1,1,1))
    return arrays


GIB=1024**3
# User-set cap (2026-12-08): reported 4 GiB, launch at 4 GiB free, child watchdog 4 GiB.
# The 75%-of-cap rule (3 GiB usable) is below the requested runnable cap and does not govern.
PILOT_MEMORY_BYTES=4*GIB
LAUNCH_FREE_BYTES=4*GIB


def total_memory_bytes(reported_bytes):
    return int(reported_bytes)


def memory_thresholds(total_bytes):
    total=int(total_bytes)
    usable=(total*3)//4
    launch=max(LAUNCH_FREE_BYTES,PILOT_MEMORY_BYTES)
    return {'user_budget_bytes':min(PILOT_MEMORY_BYTES,usable),
            'user_budget_usable_bytes':usable,
            'pilot_memory_bytes':PILOT_MEMORY_BYTES,
            'launch_threshold_bytes':launch}


def validate_admission(gate, free_bytes, thresholds=None):
    thresholds=thresholds or memory_thresholds(free_bytes)
    if gate.get('newHeavyJobs',0)<1 or free_bytes<thresholds['launch_threshold_bytes']:
        raise ValueError('resource admission denied; no model import or launch')
    if thresholds['launch_threshold_bytes']<thresholds['pilot_memory_bytes']:
        raise ValueError('launch threshold must cover the pilot watchdog cap')


def free_memory():
    if os.name!='nt':raise ValueError('this fixed pilot requires Windows admission')
    class Status(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(k,ctypes.c_ulonglong) for k in ('total','available','total_page','available_page','total_virtual','available_virtual','extended')]
    x=Status();x.length=ctypes.sizeof(x)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(x)):raise OSError('memory query failed')
    free_memory.last_total=int(x.total)
    return x.available


def configured_total_memory_bytes():
    """Total is already in bytes from GlobalMemoryStatusEx; no unit conversion needed."""
    total=getattr(free_memory,'last_total',0)
    if total<=0:total=total_memory_size()*1024
    return total_memory_bytes(total)


def total_memory_size():
    """Win32 TotalVisibleMemorySize is kilobytes; return bytes."""
    if os.name!='nt':return memory_thresholds(0)['launch_threshold_bytes']
    r=subprocess.run(['pwsh','-NoProfile','-Command','(Get-CimInstance Win32_OperatingSystem).TotalVisibleMemorySize'],
                     capture_output=True,text=True,timeout=10,check=True)
    kb=int(r.stdout.strip())
    if kb<=0:raise ValueError('total memory unavailable')
    return int(kb)*1024


def admission_draft():
    """Non-launching admission observations; caller decides whether refusal is reportable."""
    r=subprocess.run(['pwsh','-NoProfile','-File','D:/CodeProjects/dsh-resource-guard/gate.ps1'],capture_output=True,text=True,timeout=10,check=True)
    gate=json.loads(r.stdout.strip()); free=free_memory()
    thresholds=memory_thresholds(configured_total_memory_bytes())
    return {'gate':gate,'free_bytes':free,
            'minimum_free_bytes':thresholds['launch_threshold_bytes'],
            'pilot_memory_bytes':thresholds['pilot_memory_bytes'],
            'total_bytes':total_memory_size(),
            'status':'admitted' if gate.get('newHeavyJobs',0)>=1 and free>=thresholds['launch_threshold_bytes'] else 'denied'}


def admission():
    draft=admission_draft()
    validate_admission(draft['gate'],draft['free_bytes'])
    return {'gate':draft['gate'],'free_bytes':draft['free_bytes']}


def top_processes(gate):
    """Best-effort competition evidence; refusal blocks rather than fabricates a row."""
    rows=[]
    if os.name!='nt':
        return None
    # Never enumerate process images/executables: report only names, PIDs, observed working sets.
    r=subprocess.run(['pwsh','-NoProfile','-Command',
                      "Get-Process -ErrorAction SilentlyContinue | Sort-Object -Property WorkingSet64 -Descending | Select-Object -First 5 -Property Name,Id,WorkingSet64 | ConvertTo-Json -Compress"],
                     capture_output=True,text=True,timeout=10)
    if r.returncode!=0 or not r.stdout.strip():
        raise ValueError('top-process evidence unavailable')
    raw=json.loads(r.stdout.strip())
    for item in raw if isinstance(raw,list) else [raw]:
        rows.append({'name':str(item.get('Name')),'pid':int(item.get('Id')),'rss':int(item.get('WorkingSet64'))})
    return rows


def vmmem_evidence():
    r=subprocess.run(['pwsh','-NoProfile','-Command',
                      "@(Get-Process -Name vmmemWSL -ErrorAction SilentlyContinue | Select-Object Id,WorkingSet64) | ConvertTo-Json -Compress"],
                     capture_output=True,text=True,timeout=10)
    if r.returncode!=0:
        raise ValueError('vmmemWSL evidence unavailable')
    if not r.stdout.strip() or r.stdout.strip()=='[]':
        return None
    raw=json.loads(r.stdout.strip())
    return [{'pid':int(x['Id']),'rss':int(x['WorkingSet64'])} for x in (raw if isinstance(raw,list) else [raw])]


def record_admission(admitted, tops, vmmem, out):
    """Write admission evidence that the protocol requires. Absent evidence is explicit None."""
    row={'gate_tier':None,'new_heavy_jobs':None,'free_bytes':admitted.get('free_bytes'),
         'top_processes':tops,'vmmem':vmmem,'basis':'observations only; not a reservation'}
    gate=admitted.get('gate',{})
    row['gate_tier']=gate.get('tier')
    row['new_heavy_jobs']=gate.get('newHeavyJobs')
    path=Path(out)/'admission.json'
    write_json(path,row,exclusive=not path.exists())
    return row


def pin_sources():
    if sum(p.stat().st_size for p,h in SOURCES.values())>1024**3:raise ValueError('total source I/O cap')
    return {k:safety.pin_file(p,h,512*1024**2) for k,(p,h) in SOURCES.items()}


def require_stable_sources(pins):
    for item in pins.values():
        st=Path(item['path']).stat()
        if (st.st_size,st.st_mtime_ns)!=(item['bytes'],item['mtime_ns']):
            raise ValueError('source changed after preflight hash')


def write_projection_sheet(out, projections, records):
    from html import escape
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="640" height="610" viewBox="0 0 640 610">',
         '<rect width="640" height="610" fill="white"/>',
         '<text x="10" y="20" font-size="13">All pilot cases; orthographic occupancy, voxel axes only</text>']
    for row,regime in enumerate(safety.protocol_config()['regimes']):
        y=45+row*185
        svg.append(f'<text x="10" y="{y}" font-size="13">{escape(regime)}</text>')
        if regime not in projections or records.get(regime,{}).get('status')!='complete':
            label='projection unavailable' if records.get(regime,{}).get('status')=='complete' else 'no completed output'
            svg.append(f'<text x="10" y="{y+25}" font-size="12">{label}: {escape(records.get(regime,{}).get("status","null"))}</text>')
            continue
        for axis,grid in enumerate(projections[regime]):
            svg.append(f'<text x="{10+axis*205}" y="{y+17}" font-size="11">projection along voxel axis {axis}</text>')
            for i,values in enumerate(grid):
                for j,occupied in enumerate(values):
                    if occupied:svg.append(f'<rect x="{10+axis*205+j*3}" y="{y+23+i*3}" width="3" height="3" fill="#222"/>')
    svg.append('</svg>')
    text='\n'.join(svg)
    if len(text.encode())>2*1024**2:raise ValueError('projection sheet output cap')
    with (Path(out)/'projections.svg').open('x',encoding='utf-8') as f:f.write(text)


def require_preflight(out):
    p=Path(out)/'preflight.json'
    if not p.is_file():raise ValueError('preflight receipt missing')
    d=json.loads(p.read_text())
    if d.get('config')!=safety.protocol_config():raise ValueError('preflight config mismatch')
    if set(d.get('sources',{}))!=set(SOURCES):raise ValueError('preflight source keys mismatch')
    for k,(path,h) in SOURCES.items():
        if d['sources'][k]['sha256']!=h:raise ValueError('preflight hash mismatch')
    return d


def record_case(out, regime, vox):
    """Persist one completed occupancy exclusively and describe it with its own digest."""
    import hashlib
    import numpy as np
    p=Path(out)/(regime+'.npy')
    with p.open('xb') as f:
        np.save(f,np.ascontiguousarray(vox,dtype=np.uint8),allow_pickle=False)
    data=p.read_bytes()
    return {'status':'complete','output':p.name,'sha256':hashlib.sha256(data).hexdigest(),
            'shape':list(vox.shape),'dtype':'uint8','occupied_count':int(vox.sum()),
            'occupancy':float(vox.mean())}


def execute_cases(out, sample):
    """Injected callback allows safety tests without model imports. Stop after first failure."""
    rows={};failed=False
    for regime in safety.protocol_config()['regimes']:
        if failed:
            rows[regime]={'status':'null','output':None,'reason':'not attempted after prior case failure'}
        else:
            try:
                row=sample(regime)
                if row.get('status')!='complete':raise ValueError('callback did not produce complete case')
                rows[regime]=row
            except Exception as exc:
                rows[regime]={'status':'null','output':None,'reason':type(exc).__name__+': '+str(exc)}
                failed=True
        write_json(Path(out)/'cases.json',rows,exclusive=False)
    return 1 if failed else 0


def combine_result(child, cases):
    result=dict(child)
    result['cases']=safety.finish_cases(cases, child['status'])
    if child['status']=='complete' and (len(cases)!=3 or any(r.get('status')!='complete' for r in cases.values())):
        result['status']='failed';result['returncode']=1
    return result


def merge_ema(state, ema, describe, is_floating):
    expected={k:v for k,v in state.items() if is_floating(v)}
    safety.validate_ema(describe(expected.items()),describe(ema.items()))
    merged=dict(state);merged.update(ema)
    return merged


def child_main():
    pre=require_preflight(OUT)
    launch=OUT/'launch.json'
    deadline=time.monotonic()+2
    while not launch.exists() and time.monotonic()<deadline:time.sleep(0.01)
    launched=json.loads(launch.read_text())
    if launched['pid']!=os.getpid() or launched['parent_pid']!=os.getppid():raise ValueError('owned-child identity mismatch')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU environment not isolated')
    # Recheck immediately before Torch import. The external gate ran in the parent.
    if free_memory()<4*1024**3:raise ValueError('free memory fell below pilot admission')
    # Parent hashes before and after the child; a third full read would exceed the I/O envelope.
    require_stable_sources(pre['sources'])
    mu,sd=read_whitening(SOURCES['normalization'][0])
    import numpy as np
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False)
    require_stable_sources({'model':pre['sources']['model']})
    spec=importlib.util.spec_from_file_location('_frozen_aircraft_ldm',SOURCES['model'][0])
    model=importlib.util.module_from_spec(spec);spec.loader.exec_module(model)
    if Path(model.__file__).resolve()!=Path(SOURCES['model'][0]).resolve():raise ValueError('frozen model resolved to a different file')
    leaked=[k for k in sys.modules if (k=='gd' or k.startswith('gd.')) and not Path(getattr(sys.modules[k],'__file__','') or 'null').resolve().is_relative_to(FROZEN)]
    if leaked:raise ValueError('non-frozen gd module imported: '+','.join(sorted(leaked)))
    require_stable_sources({'prior':pre['sources']['prior']})
    ck=torch.load(SOURCES['prior'][0],map_location='cpu',weights_only=True)
    expected={'ch':96,'lat':6,'steps':500,'emb':192,'cond_dim':5,'epochs':3000,'pred':'v'}
    if any(ck.get(k)!=v for k,v in expected.items()):raise ValueError('prior metadata mismatch')
    net=model.SpatialDiffusion(ch=96,cond_dim=5,steps=500,emb=192,lat=6,pred='v')
    net.load_state_dict(ck['sd'],strict=True)
    def descriptor(items):
        return {k:{'shape':list(v.shape),'finite':bool(torch.isfinite(v).all().item())} for k,v in items}
    weights=merge_ema(net.state_dict(),ck.get('ema',{}),descriptor,lambda v:v.dtype.is_floating_point)
    net.load_state_dict(weights,strict=True)
    for value in net.state_dict().values():
        if not bool(torch.isfinite(value).all()):raise ValueError('nonfinite prior tensor')
    net.eval();del weights,ck
    require_stable_sources({'vae':pre['sources']['vae']})
    vck=torch.load(SOURCES['vae'][0],map_location='cpu',weights_only=True)
    if any(vck.get(k)!=v for k,v in {'ch':96,'base':160,'hi':16,'lat':6,'res':48}.items()):raise ValueError('decoder metadata mismatch')
    vae=model.SpatialVAE(ch=96,base=160,down=8,hi=16)
    vae.load_state_dict(vck['sd'],strict=True);vae.eval();del vck
    for value in vae.state_dict().values():
        if not bool(torch.isfinite(value).all()):raise ValueError('nonfinite decoder tensor')
    require_stable_sources({'targets':pre['sources']['targets']})
    targets=json.loads(SOURCES['targets'][0].read_text())
    conditions={r:targets['regimes'][r]['target_normalised'] for r in safety.protocol_config()['regimes']}
    if any(len(c)!=5 or not all(math.isfinite(float(x)) for x in c) for c in conditions.values()):raise ValueError('condition shape/finiteness mismatch')
    # Reproduce the exact selected timestep construction in the frozen sampler for the receipt.
    ok=(net.ab>=0.01).nonzero();hi=int(ok[-1].item()) if len(ok) else 499
    steps=list(dict.fromkeys(int(round((19-k)*hi/19)) for k in range(20)))
    if steps[-1]!=0:steps.append(0)
    write_json(OUT/'inference-inputs.json',{'conditions':conditions,'timesteps':steps,'torch':torch.__version__,'numpy':np.__version__,'python':sys.version,'imported_modules':sorted(sys.modules),'sources':pre['sources']})
    mu=np.asarray(mu,dtype=np.float32).reshape(1,96,1,1,1);sd=np.asarray(sd,dtype=np.float32).reshape(1,96,1,1,1)
    projections={}
    def sample(regime):
        start=time.monotonic();generator=torch.Generator(device='cpu').manual_seed(17)
        c=torch.tensor(conditions[regime],dtype=torch.float32)[None,:]
        z=net.sample(1,c,device='cpu',w=1.0,generator=generator,sampler='ddim',s_max=6.0,n_steps=20,t_start=None,a_floor=0.01)
        if tuple(z.shape)!=(1,96,6,6,6) or not bool(torch.isfinite(z).all()):raise ValueError('invalid sampled latent')
        z=z*torch.from_numpy(sd)+torch.from_numpy(mu)
        logits=vae.dec(z)
        if tuple(logits.shape)!=(1,1,48,48,48) or not bool(torch.isfinite(logits).all()):raise ValueError('invalid decoder logits')
        vox=(logits[0,0]>0).to(torch.uint8).numpy()
        require_stable_sources(pre['sources'])
        row=record_case(OUT,regime,vox)
        projections[regime]=[vox.any(axis=i).tolist() for i in range(3)]
        row['elapsed_s']=time.monotonic()-start
        return row
    code=execute_cases(OUT,sample)
    write_projection_sheet(OUT,projections,json.loads((OUT/'cases.json').read_text()))
    return code


def parent_main():
    draft=admission_draft()
    if draft['status']!='admitted':
        # Queued, not failed: no output directory, model import or launch. No automatic retry.
        observed=HERE/'pilot_admission-observed.json'
        write_json(observed,draft,exclusive=not observed.exists())
        history=HERE/'pilot_admission-queued.json'
        if history.exists():
            prior=json.loads(history.read_text())
            attempts=int(prior.get('attempts',1))+1
        else:
            attempts=1
        write_json(history,{'attempts':attempts,'status':draft['status'],
                            'free_bytes':draft['free_bytes'],
                            'minimum_free_bytes':draft['minimum_free_bytes'],
                            'last_observation':str(observed.name),
                            'note':'Receipt of the latest refusal only; full observations are overwritten each attempt'},
                   exclusive=not history.exists())
        print(json.dumps(draft))
        return 2
    admitted={'gate':draft['gate'],'free_bytes':draft['free_bytes']}
    sources=pin_sources();mu,sd=read_whitening(SOURCES['normalization'][0])
    # A second admission follows source acquisition; no output is reserved on denial.
    admitted=admission()
    safety.create_output(OUT,HERE,LIVE)
    result={'status':'parent_error','returncode':1,'cases':safety.finish_cases({},'parent failed before case recovery')}
    try:
        evidence=record_admission(admitted,top_processes(admitted),vmmem_evidence(),OUT)
        write_json(OUT/'preflight.json',{'config':safety.protocol_config(),'sources':sources,'admission':admitted,'admission_evidence':evidence,'parent_pid':os.getpid()})
        def started(pid):
            write_json(OUT/'launch.json',{'pid':pid,'parent_pid':os.getpid()})
        child=safety.run_owned([sys.executable,'-B',str(Path(__file__).resolve()),'--child'],timeout_s=120,memory_bytes=memory_thresholds(configured_total_memory_bytes())['pilot_memory_bytes'],cwd=ROOT,log_dir=OUT,on_start=started)
        cases=json.loads((OUT/'cases.json').read_text()) if (OUT/'cases.json').exists() else {}
        result=combine_result(child,cases)
    except BaseException as exc:
        result['status']='parent_error';result['returncode']=1
        result['error']=type(exc).__name__+': '+str(exc)
    finally:
        try:pin_sources()
        except Exception as exc:
            result['status']='source_changed';result['returncode']=1;result['source_error']=str(exc)
        try:result['competition_after']={'top_processes':top_processes({}),'vmmem':vmmem_evidence()}
        except Exception as exc:
            result['competition_after_error']=str(exc)
        try:result['free_memory_after']=free_memory()
        except Exception as exc:
            result['memory_probe_error']=str(exc)
            if result['status']=='complete':result['status']='postcheck_failed';result['returncode']=1
        try:
            if not (OUT/'projections.svg').exists():
                write_projection_sheet(OUT,{},result['cases'])
            files=[p for p in OUT.iterdir() if p.is_file()]
            if len(files)>32 or safety.directory_size(OUT)>10*1024**2:
                result['status']='output_limit';result['returncode']=1
            else:
                import hashlib
                manifest=[]
                for p in sorted(files):
                    h=hashlib.sha256()
                    with p.open('rb') as f:
                        for block in iter(lambda:f.read(65536),b''):h.update(block)
                    manifest.append({'path':p.name,'bytes':p.stat().st_size,'sha256':h.hexdigest()})
                write_json(OUT/'outputs.json',{'scope':'Artifacts preceding outputs.json and terminal.json; these receipts are not self-hashed','files':manifest})
        except Exception as exc:
            result['status']='finalization_error';result['returncode']=1;result['finalization_error']=str(exc)
        # Disk failure/power loss cannot be guaranteed away. Other parent errors retain a terminal receipt.
        write_json(OUT/'terminal.json',result)
    print(json.dumps(result))
    return 0 if result['status']=='complete' else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser();m=parser.add_mutually_exclusive_group(required=True);m.add_argument('--run',action='store_true');m.add_argument('--child',action='store_true');args=parser.parse_args()
    try:raise SystemExit(child_main() if args.child else parent_main())
    except Exception as exc:
        if args.child and OUT.is_dir():
            write_json(OUT/'child-error.json',{'error':type(exc).__name__+': '+str(exc)})
        print(type(exc).__name__+': '+str(exc),file=sys.stderr)
        raise SystemExit(1)

```

## FILE: research_programme\release_dec07\pilot_safety.py

```python
"""Pilot process/input guards. Standard library only; no model imports or launches on import."""
from __future__ import annotations

import copy
import ctypes
import hashlib
import math
import os
from pathlib import Path
import subprocess
import time


def protocol_config():
    return {'regimes': ['endurance_hover', 'dash', 'long_range_cruise'],
            'seed': 17, 'n': 1, 'sampler': 'ddim', 'n_steps': 20,
            'w': 1.0, 's_max': 6.0, 't_start': None, 'a_floor': 0.01,
            'prediction': 'v', 'threshold': 0.0, 'use_ema': True,
            'timeout_s': 120, 'memory_bytes': 1536 * 1024**2}


def cpu_environment(environment=None):
    env = dict(os.environ if environment is None else environment)
    env['CUDA_VISIBLE_DEVICES'] = ''
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[key] = '1'
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    return env


def pin_file(path, expected_sha256, max_bytes):
    path = Path(path)
    before = path.stat()
    if not path.is_file() or before.st_size > max_bytes:
        raise ValueError('input size exceeds explicit budget')
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024**2), b''):
            h.update(chunk)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('input changed during hash acquisition')
    if h.hexdigest() != expected_sha256:
        raise ValueError('input hash mismatch')
    return {'path': str(path.resolve()), 'bytes': before.st_size,
            'mtime_ns': before.st_mtime_ns, 'sha256': h.hexdigest()}


def validate_whitening(mu, sd, shape):
    if tuple(shape) != (1, 96, 1, 1, 1) or len(mu) != 96 or len(sd) != 96:
        raise ValueError('whitening shape mismatch')
    if not all(math.isfinite(float(v)) for v in list(mu) + list(sd)):
        raise ValueError('nonfinite whitening')
    if not all(float(v) > 0 for v in sd):
        raise ValueError('whitening sd must be positive')


def validate_ema(expected, actual):
    """Validate parameter descriptors; caller must compute tensor finiteness honestly."""
    if not expected or set(expected) != set(actual):
        raise ValueError('EMA parameter key mismatch')
    for key in expected:
        if tuple(expected[key]['shape']) != tuple(actual[key]['shape']):
            raise ValueError('EMA parameter shape mismatch: ' + key)
        if actual[key]['finite'] is not True:
            raise ValueError('EMA nonfinite parameter: ' + key)


def create_output(path, release_root, live_root):
    path, release_root, live_root = (Path(p).resolve() for p in (path, release_root, live_root))
    if not path.is_relative_to(release_root) or path == release_root:
        raise ValueError('output outside task-owned release directory')
    if path.is_relative_to(live_root):
        raise ValueError('live tree output forbidden')
    # mkdir is exclusive; no exist_ok and no recursive creation through unknown parents.
    path.mkdir()
    return path


def finish_cases(records, reason):
    rows = copy.deepcopy(records)
    for regime in protocol_config()['regimes']:
        if regime not in rows:
            rows[regime] = {'status': 'null', 'output': None, 'reason': str(reason)}
    return rows


def working_set_bytes(pid):
    """Query one explicit PID. Failure raises rather than disabling the watchdog."""
    if os.name != 'nt':
        fields = Path('/proc/' + str(int(pid)) + '/statm').read_text().split()
        return int(fields[1]) * os.sysconf('SC_PAGE_SIZE')
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                'PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage',
                'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
                'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    psapi = ctypes.WinDLL('psapi', use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    handle = kernel.OpenProcess(0x0400 | 0x0010, False, int(pid))
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(counters.WorkingSetSize)
    finally:
        kernel.CloseHandle(handle)


def directory_size(folder):
    """Atomic receipt renames may remove a listed tempfile before its stat."""
    import stat
    total=0
    for path in folder.iterdir():
        try:
            info=path.stat()
        except FileNotFoundError:
            continue
        if stat.S_ISREG(info.st_mode):
            total+=info.st_size
    return total


def run_owned(argv, *, timeout_s, memory_bytes, cwd=None, log_dir=None, on_start=None, output_bytes=10*1024**2):
    """One launch, file-backed stdio, sampled RSS watchdog, guaranteed owned-child cleanup.

    This controls exactly the Popen child. Its contract forbids child subprocesses;
    it is not a sandbox for arbitrary programs or an OS-level allocation reservation.
    """
    if timeout_s <= 0 or memory_bytes <= 0:
        raise ValueError('positive timeout and memory budget required')
    logs = []
    child = None
    start = time.monotonic()
    status, detail, peak = 'failed', None, 0
    try:
        if log_dir is not None:
            log_dir = Path(log_dir)
            for name in ('child.stdout.log', 'child.stderr.log'):
                logs.append((log_dir / name).open('xb'))
        child = subprocess.Popen(list(argv), cwd=cwd, env=cpu_environment(),
                                 stdin=subprocess.DEVNULL,
                                 stdout=logs[0] if logs else subprocess.DEVNULL,
                                 stderr=logs[1] if logs else subprocess.DEVNULL)
        if on_start:
            on_start(child.pid)
        while child.poll() is None:
            if time.monotonic() - start >= timeout_s:
                status = 'timeout'
                break
            try:
                rss = working_set_bytes(child.pid)
            except OSError as exc:
                if child.poll() is not None:
                    break
                status, detail = 'watchdog_error', str(exc)
                break
            peak = max(peak, rss)
            if log_dir is not None and directory_size(log_dir) > output_bytes:
                status = 'output_limit'
                break
            if rss > memory_bytes:
                status = 'memory_limit'
                break
            time.sleep(0.025)
        else:
            status = 'complete' if child.returncode == 0 else 'failed'
        if child.poll() is not None and status == 'failed' and detail is None:
            status = 'complete' if child.returncode == 0 else 'failed'
        if child.poll() is None:
            child.kill()
        child.wait(timeout=5)
        return {'pid': child.pid, 'status': status, 'returncode': child.returncode,
                'elapsed_s': time.monotonic() - start, 'peak_observed_rss': peak,
                'watchdog_interval_s': 0.025, 'detail': detail, 'launches': 1}
    finally:
        if child is not None and child.poll() is None:
            child.kill()
            child.wait(timeout=5)
        for stream in logs:
            stream.close()

```

## FILE: research_programme\release_dec07\tests\test_pilot_runner.py

```python
"""Runner orchestration tests with tiny ZIPs and injected sampling; no Torch."""
import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class RunnerTests(unittest.TestCase):
    def setUp(self):
        p = ROOT / 'pilot_runner.py'
        if not p.exists():
            raise AssertionError('missing pilot_runner implementation')
        spec = importlib.util.spec_from_file_location('pilot_runner', p)
        self.m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.m)

    def archive(self, path, sd=1.0, shape=(1,96,1,1,1), bad_dtype=False):
        def npy(value):
            h = repr({'descr': '<i4' if bad_dtype else '<f4', 'fortran_order': False, 'shape': shape}).encode() + b'\n'
            return b'\x93NUMPY\x01\x00' + struct.pack('<H',len(h)) + h + struct.pack('<96f',*([value]*96))
        with zipfile.ZipFile(path,'w') as z:
            z.writestr('mu.npy',npy(0.0)); z.writestr('sd.npy',npy(sd))

    def test_small_whitening_reads_only_expected_entries(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'x.npz'; self.archive(p)
            mu,sd=self.m.read_whitening(p)
            self.assertEqual((len(mu),len(sd)),(96,96))
            self.assertEqual(sd,[1.0]*96)
            for kwargs in [{'sd':0.0},{'sd':float('inf')},{'shape':(1,32,1,1,1)},{'bad_dtype':True}]:
                self.archive(p,**kwargs)
                with self.assertRaises(ValueError): self.m.read_whitening(p)

    def test_whitening_refuses_zip_bomb_header(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'x.npz'
            with zipfile.ZipFile(p,'w',compression=zipfile.ZIP_DEFLATED) as z:
                z.writestr('mu.npy',b'x'*70000);z.writestr('sd.npy',b'x')
            with self.assertRaisesRegex(ValueError,'cap'): self.m.read_whitening(p)

    def test_cases_fixed_order_and_nulls_without_retry(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td); calls=[]
            def sample(regime):
                calls.append(regime)
                if regime=='dash':raise RuntimeError('injected failure')
                return {'status':'complete','output':'example.npy','occupancy':0.0}
            code=self.m.execute_cases(out,sample)
            self.assertNotEqual(code,0)
            self.assertEqual(calls,['endurance_hover','dash'])
            r=json.loads((out/'cases.json').read_text())
            self.assertEqual(r['endurance_hover']['status'],'complete')
            self.assertEqual(r['dash']['status'],'null')
            self.assertEqual(r['long_range_cruise']['status'],'null')
            self.assertIn('injected failure',r['dash']['reason'])

    def test_preflight_is_required_before_case_execution(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td); called=[]
            self.assertRaises(ValueError,self.m.require_preflight,out)
            self.assertEqual(called,[])

    def test_admission_rejects_pressure_and_insufficient_memory(self):
        for gate,free in [({'newHeavyJobs':0},5*1024**3),({'newHeavyJobs':1},3*1024**3)]:
            with self.assertRaises(ValueError):self.m.validate_admission(gate,free)
        self.m.validate_admission({'newHeavyJobs':1},5*1024**3)

    def test_child_source_check_uses_stat_without_third_payload_hash(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'x';p.write_bytes(b'abc');st=p.stat()
            pins={'x':{'path':str(p),'bytes':st.st_size,'mtime_ns':st.st_mtime_ns}}
            self.m.require_stable_sources(pins)
            p.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'changed'):self.m.require_stable_sources(pins)

    def test_projection_sheet_includes_failures_and_fixed_order(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)
            projections={'endurance_hover': [[[True,False],[False,False]]]*3}
            rows={'endurance_hover':{'status':'complete'},'dash':{'status':'null'},'long_range_cruise':{'status':'null'}}
            self.m.write_projection_sheet(out,projections,rows)
            svg=(out/'projections.svg').read_text()
            self.assertLess(svg.index('endurance_hover'),svg.index('dash'))
            self.assertLess(svg.index('dash'),svg.index('long_range_cruise'))
            self.assertIn('no completed output',svg)
            self.assertIn('voxel axes',svg)

    def test_ema_merge_requires_floating_buffers_not_only_parameters(self):
        state={'weight':{'shape':[2],'finite':True,'floating':True},'ab':{'shape':[500],'finite':True,'floating':True},'counter':{'shape':[],'finite':True,'floating':False}}
        ema={k:v for k,v in state.items() if v['floating']}
        merged=self.m.merge_ema(state,ema,lambda items:{k:v for k,v in items},lambda v:v['floating'])
        self.assertEqual(set(merged),set(state))
        with self.assertRaisesRegex(ValueError,'EMA'):
            self.m.merge_ema(state,{'weight':ema['weight']},lambda items:{k:v for k,v in items},lambda v:v['floating'])

    def test_null_case_cannot_render_a_success_panel(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)
            self.m.write_projection_sheet(out,{'dash':[[[True]]]*3},{'dash':{'status':'null'}})
            svg=(out/'projections.svg').read_text()
            self.assertNotIn('fill="#222"',svg)
            self.assertIn('no completed output',svg)

    def test_parent_emits_terminal_on_watchdog_and_postprocess_errors(self):
        from unittest.mock import patch
        for mode in ['watchdog_error','bad_cases']:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as td:
                release=Path(td)/'release';release.mkdir();out=release/'pilot'
                def fake_draft():
                    try:self.m.free_memory()
                    except Exception:pass
                    return {'status':'admitted','gate':{'newHeavyJobs':1,'tier':'normal'},'free_bytes':5*1024**3}
                def run(*args,**kwargs):
                    if mode=='watchdog_error':raise RuntimeError('injected watchdog exception')
                    (out/'cases.json').write_text('not JSON')
                    return {'status':'complete','returncode':0}
                with patch.object(self.m,'OUT',out),patch.object(self.m,'HERE',release),patch.object(self.m,'admission_draft',side_effect=fake_draft),patch.object(self.m,'pin_sources',return_value={}),patch.object(self.m,'read_whitening',return_value=([0]*96,[1]*96)),patch.object(self.m,'free_memory',side_effect=OSError('probe unavailable')),patch.object(self.m.safety,'run_owned',side_effect=run):
                    code=self.m.parent_main()
                self.assertEqual(code,1)
                terminal=json.loads((out/'terminal.json').read_text())
                self.assertNotEqual(terminal['status'],'complete')
                self.assertEqual(terminal['cases']['dash']['status'],'null')
                self.assertIn('memory_probe_error',terminal)

    def test_admission_records_competition_and_vmmem(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)
            row=self.m.record_admission({'gate':{'newHeavyJobs':1,'tier':'normal'},'free_bytes':5*1024**3},[{'name':'node','pid':1,'rss':900}],{'pid':2,'rss':500},out)
            self.assertEqual(row['top_processes'][0]['name'],'node')
            self.assertEqual(row['vmmem'],{'pid':2,'rss':500})
            self.assertEqual((row['gate_tier'],row['new_heavy_jobs']),('normal',1))
            row=self.m.record_admission({'gate':{'newHeavyJobs':0,'tier':'pressure'},'free_bytes':5*1024**3},[],None,out)
            self.assertIsNone(row['vmmem'])
            self.assertEqual(row['gate_tier'],'pressure')

    def test_pre_admission_refusal_emits_queued_receipt_without_output_dir(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);release=root/'release';release.mkdir();draft=release/'draft.json'
            rel={'status':'denied','free_bytes':3*1024**3,'minimum_free_bytes':4*1024**3,'reason':'below 4 GiB'}
            with patch.object(self.m,'admission_draft',return_value=rel),patch.object(self.m,'HERE',release),patch.object(self.m,'OUT',(release/'pilot').resolve()):
                code=self.m.parent_main()
            self.assertEqual(code,2)
            self.assertFalse((release/'pilot').exists(),'output must not be reserved on refusal')
            payload=json.loads((release/'pilot_admission-queued.json').read_text())
            self.assertEqual((payload['status'],payload['free_bytes']),('denied',3*1024**3))
            self.assertEqual(payload['minimum_free_bytes'],4*1024**3)

    def test_total_memory_and_user_budget_thresholds(self):
        GIB = 1024**3
        # User-set final cap (amendment 2): reported 4 GiB, launch at 4 GiB, child watchdog 4 GiB.
        tw = self.m.memory_thresholds(24 * GIB)
        self.assertEqual(tw['pilot_memory_bytes'], 4 * GIB)
        self.assertEqual(tw['launch_threshold_bytes'], 4 * GIB)
        self.assertEqual(tw['user_budget_usable_bytes'], int(24 * GIB * 0.75))
        # The 75%-of-cap rule would give 3 GiB usable, below the explicit 4 GiB request,
        # so the amendment records that the 4 GiB request governs.
        self.assertEqual(tw['user_budget_bytes'], 4 * GIB)
        # Launch threshold may never be smaller than the child's own watchdog cap.
        self.assertGreaterEqual(tw['launch_threshold_bytes'], tw['pilot_memory_bytes'])
        # A host total is always bytes, never a lossy kB conversion.
        self.assertEqual(self.m.total_memory_size(), 24333932 * 1024)
        self.m.validate_admission({'newHeavyJobs': 1}, 4 * GIB)
        with self.assertRaises(ValueError):
            self.m.validate_admission({'newHeavyJobs': 1}, 4 * GIB - 1)
        with self.assertRaises(ValueError):
            self.m.validate_admission({'newHeavyJobs': 0}, 8 * GIB)
        # A wrongly configured threshold that is below the cap is refused outright.
        bad = dict(tw, launch_threshold_bytes=3 * GIB)
        with self.assertRaises(ValueError):
            self.m.validate_admission({'newHeavyJobs': 1}, 8 * GIB, bad)

    def test_admission_draft_and_free_memory_are_callable_on_windows(self):
        import os, sys
        if os.name != 'nt':
            self.skipTest('Windows-only memory probe')
        # Must not raise NameError/OSError on a live probe.
        free = self.m.free_memory()
        self.assertGreater(free, 0)
        self.assertGreater(self.m.configured_total_memory_bytes(), 0)
        draft = self.m.admission_draft()
        self.assertIn(draft['status'], ('admitted', 'denied'))
        self.assertIn('pilot_memory_bytes', draft)
        self.assertEqual(draft['pilot_memory_bytes'], 4 * 1024**3)

    def test_repeated_pre_admission_refusal_cannot_overwrite_queued_receipt(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as td:
            release=Path(td);rel={'status':'denied','free_bytes':1,'minimum_free_bytes':4*1024**3}
            with patch.object(self.m,'admission_draft',return_value=rel),patch.object(self.m,'HERE',release):
                self.assertEqual(self.m.parent_main(),2)
                self.assertEqual(self.m.parent_main(),2)
            history=json.loads((release/'pilot_admission-queued.json').read_text())
            self.assertEqual(history['attempts'],2)

    def test_parent_result_never_upgrades_failed_child(self):
        result=self.m.combine_result({'status':'timeout','returncode':1},{'dash':{'status':'complete'}})
        self.assertEqual(result['status'],'timeout')
        self.assertEqual(result['cases']['long_range_cruise']['status'],'null')
        self.assertNotEqual(result['returncode'],0)


if __name__=='__main__': unittest.main()

```

## FILE: research_programme\release_dec07\tests\test_pilot_safety.py

```python
"""Pure-stdlib safety tests. These never import Torch or run scientific models."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

MODULE = Path(__file__).resolve().parents[1] / 'pilot_safety.py'


class PilotSafetyTests(unittest.TestCase):
    def setUp(self):
        if not MODULE.exists():
            raise AssertionError('missing pilot_safety implementation')
        spec = importlib.util.spec_from_file_location('pilot_safety', MODULE)
        self.m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.m)

    def test_frozen_config_and_cpu_environment(self):
        c = self.m.protocol_config()
        self.assertEqual((c['seed'], c['n_steps'], c['w'], c['s_max'], c['a_floor']), (17, 20, 1.0, 6.0, 0.01))
        self.assertEqual(c['regimes'], ['endurance_hover', 'dash', 'long_range_cruise'])
        c['seed'] = 18
        self.assertEqual(self.m.protocol_config()['seed'], 17)
        env = self.m.cpu_environment({'CUDA_VISIBLE_DEVICES': '0', 'OMP_NUM_THREADS': '8'})
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '')
        for k in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
            self.assertEqual(env[k], '1')

    def test_hash_match_mismatch_and_size_refusal(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'weights'
            p.write_bytes(b'abc')
            sha = hashlib.sha256(b'abc').hexdigest()
            self.assertEqual(self.m.pin_file(p, sha, 3)['sha256'], sha)
            with self.assertRaisesRegex(ValueError, 'hash'):
                self.m.pin_file(p, '0' * 64, 3)
            with self.assertRaisesRegex(ValueError, 'size'):
                self.m.pin_file(p, sha, 2)

    def test_whitening_rejects_invalid_values_and_shapes(self):
        self.m.validate_whitening([0.0]*96, [1.0]*96, (1,96,1,1,1))
        for mu, sd, shape in [([float('nan')]*96,[1.0]*96,(1,96,1,1,1)),
                              ([0.0]*96,[0.0]*96,(1,96,1,1,1)),
                              ([0.0]*96,[-1.0]*96,(1,96,1,1,1)),
                              ([0.0]*95,[1.0]*96,(1,96,1,1,1)),
                              ([0.0]*96,[1.0]*96,(1,32,1,1,1))]:
            with self.assertRaises(ValueError):
                self.m.validate_whitening(mu, sd, shape)

    def test_ema_keys_shapes_and_finiteness_have_no_fallback(self):
        good = {'a': {'shape': [2], 'finite': True}}
        self.m.validate_ema(good, good)
        for bad in [{}, {'b': {'shape': [2], 'finite': True}},
                    {'a': {'shape': [3], 'finite': True}},
                    {'a': {'shape': [2], 'finite': False}}]:
            with self.assertRaisesRegex(ValueError, 'EMA'):
                self.m.validate_ema(good, bad)

    def test_exclusive_output_and_live_path_refusal(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / 'release'
            root.mkdir()
            live = Path(td) / 'live'
            live.mkdir()
            out = root / 'pilot_epoch3000_v2'
            self.m.create_output(out, root, live)
            self.assertTrue(out.is_dir())
            with self.assertRaises(FileExistsError):
                self.m.create_output(out, root, live)
            with self.assertRaises(ValueError):
                self.m.create_output(live / 'bad', root, live)
            with self.assertRaises(ValueError):
                self.m.create_output(root.parent / 'bad', root, live)

    def test_receipts_preserve_completed_and_label_unfinished(self):
        records = {'dash': {'status': 'complete', 'output': 'dash.npy'}}
        rows = self.m.finish_cases(records, 'timeout')
        self.assertEqual(rows['dash'], records['dash'])
        self.assertEqual(rows['endurance_hover']['status'], 'null')
        self.assertEqual(rows['endurance_hover']['reason'], 'timeout')
        self.assertNotIn('endurance_hover', records)

    def test_memory_probe_reads_owned_process(self):
        self.assertGreater(self.m.working_set_bytes(__import__('os').getpid()), 0)

    def test_watchdog_timeout_kills_only_owned_child(self):
        other = subprocess.Popen([sys.executable, '-c', 'import time;time.sleep(20)'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            result = self.m.run_owned([sys.executable, '-c', 'import time;time.sleep(20)'], timeout_s=0.25, memory_bytes=128*1024**2)
            self.assertEqual(result['status'], 'timeout')
            self.assertIsNotNone(result['returncode'])
            self.assertIsNone(other.poll(), 'watchdog disturbed an unrelated process')
        finally:
            other.kill()
            other.wait(timeout=3)

    def test_watchdog_memory_limit_and_nonzero_exit(self):
        result = self.m.run_owned([sys.executable, '-c', 'import time;time.sleep(2)'], timeout_s=3, memory_bytes=1)
        self.assertEqual(result['status'], 'memory_limit')
        result = self.m.run_owned([sys.executable, '-c', 'raise SystemExit(7)'], timeout_s=3, memory_bytes=128*1024**2)
        self.assertEqual((result['status'], result['returncode']), ('failed', 7))

    def test_watchdog_output_budget_stops_owned_writer(self):
        with tempfile.TemporaryDirectory() as td:
            result=self.m.run_owned([sys.executable,'-c','import sys,time;sys.stdout.write("x"*16384);sys.stdout.flush();time.sleep(2)'],timeout_s=3,memory_bytes=128*1024**2,log_dir=Path(td),output_bytes=1024)
            self.assertEqual(result['status'],'output_limit')

    def test_output_size_handles_disappearing_atomic_tempfile(self):
        from unittest.mock import Mock
        vanished=Mock();vanished.stat.side_effect=FileNotFoundError('renamed temp')
        folder=Mock();folder.iterdir.return_value=[vanished]
        self.assertEqual(self.m.directory_size(folder),0)

    def test_watchdog_success_and_no_retry(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'once'
            code = 'from pathlib import Path; p=Path(' + repr(str(p)) + '); p.open("x").write("once")'
            result = self.m.run_owned([sys.executable, '-c', code], timeout_s=3, memory_bytes=128*1024**2)
            self.assertEqual(result['status'], 'complete')
            self.assertEqual(p.read_text(), 'once')
            self.assertEqual(result['launches'], 1)


if __name__ == '__main__':
    unittest.main()

```

## FILE: research_programme\release_dec07\tests\test_pilot_local_integration.py

```python
"""CPU-only integration of the real frozen ldm.py code path with TINY synthetic weights.

This closes the untested seam (frozen module import, state_dict/EMA plumbing, sampler call,
whitening undo, decoder logits, occupancy, hashing) without loading any trained checkpoint.
It proves nothing about the trained scientific model.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parents[1] / 'docs/aegis/work/2026-12-07-aircraft-paper'
FROZEN = WORK / 'evidence-v2/research_programme/gd/ldm.py'


def load_runner():
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location('_localtest_runner', ROOT / 'pilot_runner.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@unittest.skipUnless(FROZEN.is_file(), 'frozen source unavailable')
class LocalIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load_runner()
        cls.torch = __import__('torch')
        cls.torch.set_num_threads(1)
        cls.torch.set_grad_enabled(False)
        spec = importlib.util.spec_from_file_location('_tinylm', FROZEN)
        cls.ldm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.ldm)

    def test_frozen_module_import_identity(self):
        self.assertEqual(Path(self.ldm.__file__).resolve(), FROZEN.resolve())
        self.assertFalse(any(k == 'gd' or k.startswith('gd.') for k in sys.modules))

    def test_tiny_prior_sampler_plumbing_and_merge(self):
        torch = self.torch
        # UNet3d fixes one 2x downsample with stride 2, so a latent side must be even.
        net = self.ldm.SpatialDiffusion(ch=4, cond_dim=5, steps=40, emb=16, lat=4, pred='v')
        with torch.no_grad():
            for p in net.parameters():
                p.zero_()
            net.null.zero_()
        ema = {k: v.clone().float().cpu() for k, v in net.state_dict().items() if v.dtype.is_floating_point}
        merged = self.m.merge_ema(net.state_dict(), ema, lambda items: {k: {'shape': list(v.shape), 'finite': True} for k, v in items}, lambda v: v.dtype.is_floating_point)
        net.load_state_dict(merged, strict=True)
        g = torch.Generator().manual_seed(17)
        c = torch.tensor([0.0, 0.1, -0.2, 0.3, 0.0])[None, :]
        z = net.sample(1, c, device='cpu', generator=g, sampler='ddim', s_max=6.0, n_steps=4, a_floor=0.01)
        self.assertEqual(tuple(z.shape), (1, 4, 4, 4, 4))
        self.assertTrue(bool(torch.isfinite(z).all()))

    def test_tiny_decoder_logits_to_binary_occupancy(self):
        torch = self.torch
        vae = self.ldm.SpatialVAE(ch=4, base=8, down=8, hi=4)
        logits = vae.dec(torch.zeros(1, 4, 3, 3, 3))
        self.assertEqual(tuple(logits.shape), (1, 1, 24, 24, 24))
        vox = (logits[0, 0] > 0).to(torch.uint8).numpy()
        self.assertEqual(vox.dtype.name, 'uint8')
        self.assertTrue(0 <= int(vox.sum()) <= vox.size)
        self.assertEqual(vox.shape, (24, 24, 24))

    def test_record_case_npz_hash_and_null_on_mismatch(self):
        np = __import__('numpy')
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            vox = np.zeros((2, 2, 2), dtype=np.uint8); vox[0, 0, 0] = 1
            row = self.m.record_case(out, 'dash', vox)
            self.assertEqual(row['status'], 'complete')
            self.assertEqual(row['sha256'], hashlib.sha256((out / 'dash.npy').read_bytes()).hexdigest())
            self.assertEqual(row['occupied_count'], 1)
            with self.assertRaises(FileExistsError):
                self.m.record_case(out, 'dash', vox)


if __name__ == '__main__':
    unittest.main()
```

## Runtime context

```json
{
 "terminal_status": "complete",
 "cases": {
  "endurance_hover": {
   "status": "complete",
   "output": "endurance_hover.npy",
   "sha256": "fdb7855911d88c5f39ba3b4dd35fe756f87010527605cde7a9a03c250cd259e2",
   "shape": [
    48,
    48,
    48
   ],
   "dtype": "uint8",
   "occupied_count": 74,
   "occupancy": 0.0006691261574074075,
   "elapsed_s": 4.422000000020489
  },
  "dash": {
   "status": "complete",
   "output": "dash.npy",
   "sha256": "7f37c1fba94f8213115539855b86a56d063820a3a81662e54ad7f789ad0eb3fd",
   "shape": [
    48,
    48,
    48
   ],
   "dtype": "uint8",
   "occupied_count": 209,
   "occupancy": 0.0018898292824074073,
   "elapsed_s": 4.0939999999827705
  },
  "long_range_cruise": {
   "status": "complete",
   "output": "long_range_cruise.npy",
   "sha256": "13854ccd51ff2c686e836c0ad541d21e50cb71d6e473c6966b256e64443fbfab",
   "shape": [
    48,
    48,
    48
   ],
   "dtype": "uint8",
   "occupied_count": 80,
   "occupancy": 0.0007233796296296296,
   "elapsed_s": 4.0310000000172295
  }
 },
 "note": "Run is evaluated by the user as a technical success but produces sparse empty-looking occupancy; do not reconsider the scientific interpretation, which is a negative result."
}
```