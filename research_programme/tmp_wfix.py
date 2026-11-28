p="gd/blindness_control.py"
s=open(p,encoding="utf-8").read()
old="    w = max(1, int(round(width * span)))"
assert old in s
new="    # `width` is in VOXELS, not a fraction of the span. The fractional form made every\n    # width >= 1 remove the entire object, which silently degenerated the control into\n    # "delete everything" at all six settings.\n    w = max(1, int(width))"
s=s.replace(old,new)
open(p,"w",encoding="utf-8").write(s)
print("width bug fixed")
