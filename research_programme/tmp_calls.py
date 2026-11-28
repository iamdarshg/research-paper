import re
for p in ("gd/connectivity.py","gd/repair.py","gd/robust.py","gd/blindness.py","gd/capacity.py"):
    s=open(p,encoding="utf-8").read()
    n=s.count("aggregate_posterior(")
    print(p, "aggregate_posterior calls:", n)
    for m in re.finditer(r"aggregate_posterior\([^)]*\)", s):
        print("   ", m.group(0))
