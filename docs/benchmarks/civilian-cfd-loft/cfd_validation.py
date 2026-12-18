"""Common civilian validation for native-point pressure/velocity predictions."""
import argparse,hashlib,json,zipfile
from pathlib import Path
import numpy as np
from tensor_reader import read_tensor

HERE=Path(__file__).resolve().parent
CASES=json.loads((HERE/'civilian_reference_cases.json').read_text())['cases']
SPEED_BINS=(0.,175.,200.,float("inf"))
ALTITUDE_BINS=(-float("inf"),0.,1000.,3000.,6000.,float("inf"))

def file_sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def coordinate_sha(xyz):
    x=np.asarray(xyz,dtype='<f4',order='C')
    return hashlib.sha256(x.tobytes()).hexdigest()

def summaries(pressure,velocity,weights=None):
    p,u=np.asarray(pressure),np.asarray(velocity)
    if p.ndim!=1 or u.shape!=(len(p),3) or not len(p):raise ValueError('native field shape mismatch')
    if not np.isfinite(p).all() or not np.isfinite(u).all():raise ValueError('nonfinite CFD field')
    if weights is not None:
        w=np.asarray(weights)
        if w.shape!=p.shape or not np.isfinite(w).all() or np.any(w<=0):raise ValueError('invalid cell-volume weights')
    else:w=None
    s=np.linalg.norm(u,axis=1)
    def mean(z):return float(np.mean(z,dtype=np.float64) if w is None else np.average(z,weights=w.astype(np.float64)))
    return {'point_count':len(p),'averaging':'unweighted point sample; not a volume mean' if w is None else 'cell-volume weighted',
            'mean_pressure_pa':mean(p),'mean_speed_mps':mean(s),'std_pressure_pa':mean((p-mean(p))**2)**.5,
            'std_speed_mps':mean((s-mean(s))**2)**.5}

def load_case(path,spec):
    if file_sha(path)!=spec['source_archive_sha256']:raise ValueError('unpinned CFD source archive')
    with zipfile.ZipFile(path) as z:
        if hashlib.sha256(z.read('wing.stl')).hexdigest()!=spec['geometry_sha256']:
            raise ValueError('native geometry mismatches the published fields')
        xyz=read_tensor(z,'volume_position.pt')
        p=read_tensor(z,'volume_pressure.pt')
        u=read_tensor(z,'volume_velocity.pt')
    if xyz.shape!=(len(p),3) or not np.isfinite(xyz).all():raise ValueError('invalid native coordinate support')
    return xyz,p,u

def score(reference,prediction,identity,declared):
    if identity!=declared:raise ValueError('case, geometry, operating condition or coordinate support mismatch')
    xyz,p,u=reference
    px,pp,pu=prediction
    if coordinate_sha(px)!=coordinate_sha(xyz) or coordinate_sha(xyz)!=identity['coordinate_sha256']:
        raise ValueError('prediction is not on identical ordered native coordinate support')
    summaries(p,u); summaries(pp,pu)
    if pp.shape!=p.shape or pu.shape!=u.shape:raise ValueError('field lengths differ')
    return {'pressure_mae_pa':float(np.abs(pp-p).mean(dtype=np.float64)),
            'velocity_vector_mean_abs_error_mps':float(np.linalg.norm(pu-u,axis=1).mean(dtype=np.float64))}

def mapped_bins(records,key,edges,metric_keys):
    data={}; missing=[]
    for r in records:
        v=r['condition'].get(key)
        if v is None or not np.isfinite(v):
            missing.append(r['case']);continue
        k=int(np.searchsorted(edges,v,side='right')-1)
        if not 0<=k<len(edges)-1:continue
        data.setdefault(k,[]).append(r)
    fmt=lambda x: float(x) if np.isfinite(x) else None
    return {'unknown_case_ids':missing,'bins':[
        {'lower_inclusive':fmt(edges[i]),'upper_exclusive':fmt(edges[i+1]),'case_ids':[r['case'] for r in data.get(i,[])],
         'case_count':len(data.get(i,[])),
         'metrics':{k:float(np.mean([r['values'][k] for r in data[i]])) if i in data else None for k in metric_keys}}
        for i in range(len(edges)-1)]}

def temporal_average(values):
    """Same-case ordered solver samples only; never apply to across-condition data."""
    x=np.asarray(values,dtype=float)
    if x.ndim!=1 or len(x)<8 or not np.isfinite(x).all():
        raise ValueError('need at least eight ordered same-case samples')
    tail=x[len(x)//2:]
    a,b=np.array_split(tail,2)
    return dict(tail_samples=len(tail),mean=float(tail.mean()),
                sample_std=float(tail.std(ddof=1)),last_half_mean_shift=float(b.mean()-a.mean()),
                status='descriptive check only; iterations are not independent')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--archives',type=Path,required=True,help='directory of exact run_ID.zip files')
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    rows=[]
    for r in CASES:
        case=r['case']; path=a.archives/f'run_{case}.zip'
        if not path.exists():continue
        x,p,u=load_case(path,r)
        cond=dict(r['operating_conditions'],altitude_m=None)
        ident={'case':case,'geometry_sha256':r['geometry_sha256'],'condition':cond,'coordinate_sha256':coordinate_sha(x)}
        v=summaries(p,u)
        for k in ('CL','CD'):v[k]=r['aerodynamic_conditions'][k]
        # Instrument control only, not a model prediction.
        native_control=score((x,p,u),(x,p,u),ident,ident)
        rows.append(dict(case=case,split=r['publisher_split'],condition=cond,values=v,identity=ident,identity_control=native_control))
    if not rows:raise SystemExit('no exact publisher archives available')
    keys=('mean_pressure_pa','mean_speed_mps','CD')
    report={'scope':'published reference replay only; no new CFD solve, no prediction quality claim',
            'cases':rows,'by_speed_mps':mapped_bins(rows,'speed_mps',SPEED_BINS,keys),
            'by_altitude_m':mapped_bins(rows,'altitude_m',ALTITUDE_BINS,keys),
            'temporal':'not available: no same-case ordered solver history in the verified inputs',
            'payload':'not evaluated: no validated mass/structure/payload model'}
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(f"{len(rows)} reference cases replayed on {sum(r['values']['point_count'] for r in rows):,} native points")
    print('speed bin counts:',[r['case_count'] for r in report['by_speed_mps']['bins']])
    print('known altitude cases:',len(rows)-len(report['by_altitude_m']['unknown_case_ids']))

if __name__=='__main__':main()
