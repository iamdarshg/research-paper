import numpy as np,sys; sys.path.insert(0,".")
from gd.descriptors import describe
d=describe(np.zeros((32,32,32),np.float32))
print("empty describe n_comp3d =",d["n_comp3d"])
