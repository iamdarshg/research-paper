import numpy as np,sys
sys.path.insert(0,".")
from gd.connectivity import structural_stats
for shp in [(3,1,8,8,8),(3,8,8,8)]:
    v=np.zeros(shp,np.uint8); v.reshape(-1)[:2]=1
    print(shp,"-> occ_mean",structural_stats(v)["occ_mean"])
# empty must NOT count as single
e=np.zeros((2,1,8,8,8),np.uint8)
print("empty frac_single:",structural_stats(e)["frac_single_component"])
