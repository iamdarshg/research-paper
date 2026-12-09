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
    d=json.loads(p.read_text(encoding='utf-8'))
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
    with p.open('xb', encoding='utf-8') as f:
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
    launched=json.loads(launch.read_text(encoding='utf-8'))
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
    targets=json.loads(SOURCES['targets'][0].read_text(encoding='utf-8'))
    conditions={r:targets['regimes'][r]['target_normalised'] for r in safety.protocol_config()['regimes']}
    if any(len(c)!=5 or not all(math.isfinite(float(x)) for x in c) for c in conditions.values()):raise ValueError('condition shape/finiteness mismatch')
    cfg=safety.protocol_config()
    # Every sampling argument is taken from the declared config. Hard-coding them here
    # (previous behaviour) meant editing protocol_config() changed the receipt but not
    # the run, and silently locked guidance at w=1.0, which disables classifier-free
    # guidance on a prior that was trained for it.
    timestep_count=int(cfg['n_steps'])
    ok=(net.ab>=float(cfg['a_floor'])).nonzero();hi=int(ok[-1].item()) if len(ok) else net.steps-1
    steps=list(dict.fromkeys(int(round((timestep_count-1-k)*hi/max(timestep_count-1,1))) for k in range(timestep_count)))
    if steps[-1]!=0:steps.append(0)
    write_json(OUT/'inference-inputs.json',{'conditions':conditions,'timesteps':steps,'config':cfg,'torch':torch.__version__,'numpy':np.__version__,'python':sys.version,'imported_modules':sorted(sys.modules),'sources':pre['sources']})
    mu=np.asarray(mu,dtype=np.float32).reshape(1,96,1,1,1);sd=np.asarray(sd,dtype=np.float32).reshape(1,96,1,1,1)
    projections={}
    def sample(regime):
        start=time.monotonic();generator=torch.Generator(device='cpu').manual_seed(int(cfg['seed']))
        c=torch.tensor(conditions[regime],dtype=torch.float32)[None,:]
        z=net.sample(1,c,device='cpu',w=float(cfg['w']),generator=generator,sampler=str(cfg['sampler']),s_max=float(cfg['s_max']),n_steps=int(cfg['n_steps']),t_start=cfg['t_start'],a_floor=float(cfg['a_floor']))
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
    write_projection_sheet(OUT,projections,json.loads((OUT/'cases.json').read_text(encoding='utf-8')))
    return code


def parent_main():
    draft=admission_draft()
    if draft['status']!='admitted':
        # Queued, not failed: no output directory, model import or launch. No automatic retry.
        observed=HERE/'pilot_admission-observed.json'
        write_json(observed,draft,exclusive=not observed.exists())
        history=HERE/'pilot_admission-queued.json'
        if history.exists():
            prior=json.loads(history.read_text(encoding='utf-8'))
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
        cases=json.loads((OUT/'cases.json').read_text(encoding='utf-8')) if (OUT/'cases.json').exists() else {}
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
