"""Turn one public half-wing into an unlabeled civilian-shape research fixture."""
import hashlib,json,zipfile,sys
from pathlib import Path
import vtk
from vtk.util.numpy_support import vtk_to_numpy,numpy_to_vtk
import numpy as np
from scipy.ndimage import label,gaussian_filter,binary_fill_holes
root=Path(__file__).resolve().parent.parent
case=int(sys.argv[1])
record=next(r for r in json.loads((root/'civilian_wing_condition_labels.json').read_text()) if r['case']==case)
d=root/'civil-graft-batch'/f'case-{case}'
d.mkdir(parents=True,exist_ok=True)
a=(root/f'run_{case}.zip') if record['publisher_split']=='evaluation' else (root/'release-pilot'/f'run_{case}.zip')
with zipfile.ZipFile(a) as z: raw=z.read('wing.stl')
assert hashlib.sha256(raw).hexdigest()==record['geometry_sha256']
source=d/'native-wing.stl';source.write_bytes(raw)
r=vtk.vtkSTLReader();r.SetFileName(str(source));r.Update()
wing=r.GetOutput(); assert r.GetErrorCode()==0 and wing.GetNumberOfPolys()>10000
bounds=wing.GetBounds();assert bounds[2]>-1e-5 and bounds[3]>.8
o=np.array([-.063,-1.548,-.234]); end=np.array([2.52,1.548,.486])
s=.009; dims=tuple(int(x) for x in np.ceil((end-o)/s).astype(int)+1)
x,y,z=np.ogrid[:dims[0],:dims[1],:dims[2]]
x=x*s+o[0];y=y*s+o[1];z=z*s+o[2]
img=vtk.vtkImageData();img.SetDimensions(dims);img.SetOrigin(o);img.SetSpacing(s,s,s)
# Native half-wing, translated as a whole. The mirrored half does not alter its shape.
xf=vtk.vtkTransform();xf.Translate(.64,0,0)
tr=vtk.vtkTransformPolyDataFilter();tr.SetTransform(xf);tr.SetInputData(wing);tr.Update()
st=vtk.vtkPolyDataToImageStencil();st.SetInputData(tr.GetOutput())
st.SetOutputOrigin(*o);st.SetOutputSpacing(s,s,s);st.SetOutputWholeExtent(img.GetExtent())
to=vtk.vtkImageStencilToImage();to.SetInputConnection(st.GetOutputPort());to.SetInsideValue(1);to.SetOutsideValue(0);to.SetOutputScalarTypeToUnsignedChar();to.Update()
half=vtk_to_numpy(to.GetOutput().GetPointData().GetScalars()).reshape(dims,order='F').astype(bool)
# Reflect around the sampled centerline with coordinates, not an array midpoint assumption.
k=np.rint((-(np.arange(dims[1])*s+o[1])-o[1])/s).astype(int)
pair=half|half[:,np.clip(k,0,dims[1]-1),:]
assert pair.sum()>1000 and np.count_nonzero(pair[:,(np.arange(dims[1])*s+o[1])<-.4,:])>500
# Rounded-nose cylindrical body with a smoothly narrowing aft silhouette.
radius=.124*np.sqrt(np.clip(1-((x-.31)/.31)**2,0,1))
radius=np.where(x>=.31,.124,radius)
aft=np.clip((x-1.63)/.79,0,1)
radius*=np.cos(aft*np.pi/2)
body=(x>0)&(x<2.42)&(y*y+z*z<=radius*radius)
# Conventional horizontal pair and vertical fin; these are generic geometric shapes, not tuned surfaces.
span=np.abs(y); fy=np.clip(span/.49,0,1)
hcord=.415-.217*fy
ht=(x-(1.82+.16*fy))/hcord
h=(span<.49)&(ht>0)&(ht<1)&(np.abs(z-.032)<.024*np.sqrt(np.clip(4*ht*(1-ht),0,1))*(1-.45*fy))
vspan=np.clip(z/.39,0,1);vcord=.46-.28*vspan
vt=(x-(1.73+.20*vspan))/vcord
v=(z>=.014)&(z<.39)&(vt>0)&(vt<1)&(np.abs(y)<.031*np.sqrt(np.clip(4*vt*(1-vt),0,1))*(1-.40*vspan))
for n,m in [('wings',pair),('horizontal_tail',h),('fin',v)]:assert np.count_nonzero(m&body)>20,n
vol=binary_fill_holes(pair|body|h|v)
vox,n=label(vol);counts=np.bincount(vox.ravel());counts[0]=0
if n>1:
 main=int(np.argmax(counts)); lost=int(counts.sum()-counts[main])
 assert lost<=12,(n,lost)
 vol=vox==main
else:lost=0
smooth=gaussian_filter(vol.astype(np.float32),.7)
img.GetPointData().SetScalars(numpy_to_vtk(smooth.ravel(order='F'),deep=True))
mc=vtk.vtkFlyingEdges3D();mc.SetInputData(img);mc.SetValue(0,.5);mc.Update()
out=mc.GetOutput();assert out.GetNumberOfPolys()>10000
f=vtk.vtkFeatureEdges();f.SetInputData(out);f.FeatureEdgesOff();f.ManifoldEdgesOff();f.BoundaryEdgesOn();f.NonManifoldEdgesOn();f.Update()
assert f.GetOutput().GetNumberOfCells()==0
c=vtk.vtkPolyDataConnectivityFilter();c.SetInputData(out);c.SetExtractionModeToAllRegions();c.Update()
assert c.GetNumberOfExtractedRegions()==1
target=d/'Civilian-Airframe-Geometry-Pilot.stl'
w=vtk.vtkSTLWriter();w.SetFileName(str(target));w.SetInputData(out);w.SetFileTypeToBinary();assert w.Write()==1
np.savez_compressed(d/'civilian_airframe_geometry_xyz.npz',occupancy=vol,origin=o,spacing=s,axis_order='xyz',wing=pair,scaffold=body|h|v)
outm={'description':'Unlabeled civilian geometry fixture, native Emmi-Wing source wings with generic fuselage and conventional tail','wing_source_uri':'https://huggingface.co/datasets/mistralai/Emmi-Wing','source_case':case,'detached_raster_voxels_removed':lost,'source_license':'CC BY-NC 4.0','units':'illustrative source-coordinate scale; not build specifications','grid_shape':dims,'native_axes':'xyz','components':1,'boundary_and_nonmanifold_edges':0,'triangles':out.GetNumberOfPolys(),'wing_body_overlap_voxels':int(np.count_nonzero(pair&body)),'horizontal_body_overlap_voxels':int(np.count_nonzero(h&body)),'fin_body_overlap_voxels':int(np.count_nonzero(v&body)),'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'aero_labels':None,'training_eligible_for_conditioned_aero':False}
(d/'manifest.json').write_text(json.dumps(outm,indent=2)+'\n')
source.unlink()
print(outm,flush=True)
