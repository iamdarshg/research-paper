"""Native triangle surface rasterized into one normalized XYZ grid."""
import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy

N = 32
SHAPE = (N, N, N)
STL_RECIPE = "hilift-native-xyz-pilot-surface32-v1"

def raster_surface(path, *, kind):
    reader = {"stl": vtk.vtkSTLReader, "obj": vtk.vtkOBJReader}[kind]()
    reader.SetFileName(str(path))
    reader.Update()
    mesh = reader.GetOutput()
    if reader.GetErrorCode() or mesh.GetNumberOfPolys() < 1000:
        raise ValueError(f"Invalid native surface: {path}")
    bounds = np.array(mesh.GetBounds()).reshape(3, 2)
    scale = max(np.ptp(bounds, axis=1)) / (N-6)
    origin = bounds.mean(1) - scale * (N-1) / 2
    tri = vtk.vtkTriangleFilter()
    tri.SetInputData(mesh)
    tri.Update()
    poly = tri.GetOutput()
    vertices = vtk_to_numpy(poly.GetPoints().GetData()).astype("float64")
    faces = vtk_to_numpy(poly.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    occ = np.zeros(SHAPE, dtype=bool)

    def paint(points):
        q = np.floor((points-origin)/scale+.5).astype(int)
        if not np.all((0 <= q) & (q < N)):
            raise ValueError("Triangle points outside normalized XYZ box")
        occ[tuple(q.T)] = 1

    paint(vertices)
    triangles = vertices[faces]
    sizes = np.max(np.linalg.norm(triangles-np.roll(triangles,1,axis=1),axis=-1),axis=1)
    for (a,b,c), size in zip(triangles[sizes>scale*.45], sizes[sizes>scale*.45]):
        k = int(np.ceil(size/(scale*.38)))
        for i in range(k+1):
            j = np.arange(k-i+1)[:,None]
            paint(a+(b-a)*i/k+(c-a)*j/k)
    if occ.sum() <= 15 or np.any(np.ptp(np.argwhere(occ),axis=0) <= 2):
        raise ValueError("Degenerate voxel geometry")
    return occ, bounds
