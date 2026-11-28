import numpy as np, sys
sys.path.insert(0,".")
from gd import grammar
def iou(a,b):
    a=a>0.5; b=b>0.5
    u=(a|b).sum()
    return float((a&b).sum()/u) if u else 1.0
g = dict(k=4, phase=0.0, r_hub=3.0, r_max=10.0, arm_w=2.0,
         h_hub=2.0, occ_target=0.05, z0=16.0, cy=15.5, cx=15.5)
v = grammar.render_grammar(g, res=32)
plan = v.max(axis=2) > 0.5
print("plan sum", int(plan.sum()))
print("IoU(plan, rot90) =", round(iou(plan, np.rot90(plan)),4))
ys,xs = np.nonzero(plan)
print("centroid y,x =", round(ys.mean(),3), round(xs.mean(),3))
print("bbox y", ys.min(), ys.max(), " x", xs.min(), xs.max())
# quadrant occupancy - a 4-fold object has equal quadrants
for qy in (0,1):
    for qx in (0,1):
        sub = plan[qy*16:(qy+1)*16, qx*16:(qx+1)*16]
        print("quad",qy,qx,int(sub.sum()))
# print an ascii planform
for i in range(0,32,1):
    print("".join("#" if plan[i,j] else "." for j in range(32)))
