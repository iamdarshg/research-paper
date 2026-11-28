import re
# deterministically seed each rebuild/refit call
for p,fn in [("gd/connectivity.py","def rebuild(model, X, device):"),
             ("gd/repair.py","def refit(model, X, device):"),
             ("gd/robust.py","def refit(model, X, device):"),
             ("gd/capacity.py",None)]:
    s=open(p,encoding="utf-8").read()
    n=s.count("aggregate_posterior(model, Xtr, device)")
    s=s.replace("aggregate_posterior(model, Xtr, device)",
                "aggregate_posterior(model, Xtr, device, seed=POSTERIOR_SEED)")
    if n:
        # define a module-level constant after imports
        if "POSTERIOR_SEED" not in s.split("aggregate_posterior")[0]:
            anchor = s.find("\nHERE =")
            if anchor < 0: anchor = s.find("\nDATA =")
            ins = ("\n# The aggregate posterior is a *sample*; every reported statistic must come from\n"
                   "# the SAME draw or the numbers are not reproducible. See stage_a.aggregate_posterior.\n"
                   "POSTERIOR_SEED = 20261128\n")
            s = s[:anchor] + ins + s[anchor:]
    open(p,"w",encoding="utf-8").write(s)
    print(p,"patched",n)
