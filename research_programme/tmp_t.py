import numpy as np
from gd import desc_topo as T
v=np.zeros((32,32,32),np.uint8)
lo,hi,mid=8,24,16
v[lo:mid,lo:hi,lo:hi]=1
v[mid+1:hi,lo:hi,lo:hi]=1
lab,n,sizes=T.components(v)
print("n",n,"sizes",sizes)
print("slice sizes", (mid-lo), (hi-mid-1))
