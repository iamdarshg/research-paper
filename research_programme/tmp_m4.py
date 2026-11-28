s=open("gd/stage_a.py",encoding="utf-8").read()
old='        "frac_single_component": float((ncomp <= 1).mean()),'
assert old in s
new='''        # CONVENTION (reviewer M4): an empty volume has n_comp3d == 0, and `<= 1` therefore
        # counts it as "single component". That is wrong on a validity axis -- an empty output
        # is the worst possible geometry, not a topologically valid one -- and it disagreed
        # with gd/connectivity.py, which uses == 1. Both modules now use == 1.
        "frac_single_component": float((ncomp == 1).mean()),
        "empty_frac": float((flat.sum(1) == 0).mean()),'''
s=s.replace(old,new)
open("gd/stage_a.py","w",encoding="utf-8").write(s)
print("stage_a frac_single convention fixed to ==1, empty_frac added")
