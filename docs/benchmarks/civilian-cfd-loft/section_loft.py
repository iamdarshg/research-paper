"""Civilian reference-mesh section reconstruction, no voxel input or solver claims."""
import argparse,hashlib,json,tempfile,zipfile
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree
from cfd_validation import CASES,file_sha

def training_objective(geometry_loss,*,cfd_prediction=None,cfd_identities=None,cfd_labels=None,cfd_weight=0.):
    """Shared masked CL/CD head for a learned procedural adapter; replay stays geometry-only."""
    if not cfd_weight or cfd_prediction is None or cfd_labels is None:
        return geometry_loss
    import sys
    baseline=Path(__file__).resolve().parent.parent/'civilian-shape-pilot'/'emmi-pilot'/'baseline-cpu'
    sys.path.insert(0,str(baseline))
    try:
        from cfd_coefficient_loss import add_cfd_coefficient_loss
        return add_cfd_coefficient_loss(geometry_loss,cfd_prediction,cfd_identities,cfd_labels,weight=cfd_weight)[0]
    finally:
        sys.path.remove(str(baseline))

def closed_curve(poly,y,n=128):
    import vtk
    plane=vtk.vtkPlane();plane.SetOrigin(0.,float(y),0.);plane.SetNormal(0.,1.,0.)
    c=vtk.vtkCutter();c.SetInputData(poly);c.SetCutFunction(plane)
    s=vtk.vtkStripper();s.SetInputConnection(c.GetOutputPort());s.JoinContiguousSegmentsOn();s.Update()
    mesh=s.GetOutput()
    cells=mesh.GetLines();cells.InitTraversal()
    ids=vtk.vtkIdList();curves=[]
    while cells.GetNextCell(ids):
        pts=np.array([mesh.GetPoint(ids.GetId(i)) for i in range(ids.GetNumberOfIds())])
        if len(pts)>8 and np.linalg.norm(pts[0]-pts[-1])<1e-5:curves.append(pts[:-1])
    if len(curves)!=1:raise ValueError(f"Expected one closed contour; observed {len(curves)}")
    pts=curves[0]
    x,z=pts[:,0],pts[:,2]
    signed=np.sum(x*np.roll(z,-1)-z*np.roll(x,-1))
    if abs(signed)<1e-10:raise ValueError('degenerate section')
    if signed<0:pts=pts[::-1]
    # Fix the loop start and direction so adjacent coordinate samples correspond.
    pts=np.roll(pts,-int(np.argmax(pts[:,0])),axis=0)
    pts=np.vstack((pts,pts[0]))
    d=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
    ok=np.r_[True,np.diff(d)>1e-12]
    at=np.arange(n)*float(d[-1])/n
    return np.column_stack([np.interp(at,d[ok],pts[ok,c]) for c in range(3)])

def loft(stations,curves,targets,method='cubic'):
    if method=='cubic':
        return PchipInterpolator(stations,curves,axis=0,extrapolate=False)(targets)
    if method=='linear':
        from scipy.interpolate import interp1d
        return interp1d(stations,curves,axis=0,bounds_error=True)(targets)
    raise ValueError(method)

def mesh_from_archive(path,spec):
    import vtk
    if file_sha(path)!=spec['source_archive_sha256']:raise ValueError('unpinned archive')
    with zipfile.ZipFile(path) as z:
        raw=z.read('wing.stl')
    if hashlib.sha256(raw).hexdigest()!=spec['geometry_sha256']:raise ValueError('untested source mesh')
    with tempfile.TemporaryDirectory() as tmp:
        f=Path(tmp)/'reference.stl';f.write_bytes(raw)
        read=vtk.vtkSTLReader();read.SetFileName(str(f));read.Update()
        model=vtk.vtkPolyData();model.DeepCopy(read.GetOutput())
    if model.GetNumberOfCells()<100:raise ValueError('unusable surface')
    return model

def errors(pred,ref,scale):
    d1=cKDTree(ref).query(pred)[0]/scale
    d2=cKDTree(pred).query(ref)[0]/scale
    q=np.r_[d1,d2]
    return {'symmetric_mean_fraction_of_input_span':float(q.mean()),'p95_fraction_of_input_span':float(np.quantile(q,.95))}

def open_surface_obj(path,points,scale):
    """Normalized open display surface; no caps, solid body or solver mesh."""
    p=points/scale
    with path.open('w') as f:
        f.write('# Normalized interior surface patch only; not solver-ready\n')
        for x,y,z in p.reshape(-1,3):f.write(f'v {x:.8f} {y:.8f} {z:.8f}\n')
        for i in range(len(p)-1):
            for j in range(p.shape[1]):
                n=(j+1)%p.shape[1]
                f.write(f'f {i*p.shape[1]+j+1} {i*p.shape[1]+n+1} {(i+1)*p.shape[1]+n+1} {(i+1)*p.shape[1]+j+1}\n')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--archives',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--preview',type=Path)
    a=ap.parse_args()
    # One public held-out reference, using only observed contour stations as input.
    spec=next(c for c in CASES if c['case']==61)
    model=mesh_from_archive(a.archives/'run_61.zip',spec)
    bounds=model.GetBounds();start,stop=bounds[2:4];span=stop-start
    stations=np.linspace(.10,.90,9)
    y=start+stations*span
    sections=np.array([closed_curve(model,k) for k in y])
    given=np.arange(0,9,2)
    hidden=np.arange(1,9,2)
    metrics={}
    for method in ('linear','cubic'):
        pred=loft(stations[given],sections[given],stations[hidden],method)
        metrics[method]=[dict(station=float(stations[i]),**errors(p,sections[i],span)) for p,i in zip(pred,hidden)]
    if a.preview:
        dense=loft(stations[given],sections[given],np.linspace(.10,.90,61))
        open_surface_obj(a.preview,dense,span)
    out={'case':61,'source_geometry_sha256':spec['geometry_sha256'],
         'scope':'geometry-only masked-station replay; not an independent family test or CFD validation of the generated surface',
         'observed_sections':int(len(given)),'hidden_sections':int(len(hidden)),'metrics':metrics,
         'comparison_to_voxel_model':'not scored: the voxel experiment uses a different observation mask',
         'cfd_validation':'pending exact generated geometry mesh, solver fields and convergence receipt'}
    a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print({m:sum(r['symmetric_mean_fraction_of_input_span'] for r in v)/len(v) for m,v in metrics.items()})

if __name__=='__main__':main()
