"""Evaluate voxel and procedural field predictions under the same native reference."""
import argparse,json
from pathlib import Path
import numpy as np
from cfd_validation import CASES,boundary_condition,coefficient_error,coordinate_sha,load_case,score,summaries

def compare(spec,archive, voxel, loft):
    x,p,u=load_case(archive,spec)
    condition=boundary_condition(spec)
    identity={'case':spec['case'],'geometry_sha256':spec['geometry_sha256'],
              'coordinate_sha256':coordinate_sha(x),'condition':condition}
    reports={}
    for route,path in (('voxel',voxel),('procedural',loft)):
        # Sidecar must be supplied by the predictor, not invented from array sizes.
        prediction=json.loads(path.with_suffix('.json').read_text())
        declared=prediction['identity']
        r={'coefficient_absolute_errors':coefficient_error(
            spec['aerodynamic_conditions'],prediction['coefficients'],identity,declared)}
        if path.suffix=='.npz':
            with np.load(path,allow_pickle=False) as data:
                values=(data['xyz'],data['pressure_pa'],data['velocity_mps'])
                r['optional_field_diagnostics']={'field_error':score((x,p,u),values,identity,declared),
                                                  'spatial_means':summaries(*values[1:])}
        reports[route]=r
    return {'identity':identity,'paths':reports,
            'scope':'field predictions on one known native civilian mesh, not a solver run on generated geometry'}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',type=int,required=True)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--voxel',type=Path,required=True)
    p.add_argument('--procedural',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    spec=next((r for r in CASES if r['case']==args.case and r['publisher_split']=='evaluation'),None)
    if spec is None: p.error('comparison must use a pinned publisher-evaluation case')
    out=compare(spec,args.archive,args.voxel,args.procedural)
    args.output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
