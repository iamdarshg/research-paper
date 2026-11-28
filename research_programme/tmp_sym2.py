import numpy as np, sys
sys.path.insert(0,".")
from gd import grammar
c=15.5
g = {"k": 4, "occ": 0.01, "cy": c, "cx": c, "r_hub": 3.0, "r_max": 13.0,
     "h_hub": 3.0, "dz_arm": 0.0, "arm_w": 1.6, "phase": 0.0, "z0": c}
v = grammar.render_grammar(g, 32)
plan = v.max(2) > 0.5
print("occ achieved:", round(float(v.mean()),5), " target 0.01")
print("plan sum", int(plan.sum()))
for a in (1,2,3):
    r=np.rot90(plan,a)
    iou=(r&plan).sum()/max((r|plan).sum(),1e-9)
    print("rot",a,"iou",round(float(iou),4))
print()
for i in range(32):
    print("".join("#" if plan[i,j] else "." for j in range(32)))
