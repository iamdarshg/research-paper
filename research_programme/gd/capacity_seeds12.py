import subprocess, sys, time
for s in (1, 2):
    out = f"capacity_s{s}.json"
    t0 = time.time()
    print(f"=== seed {s} -> {out}", flush=True)
    r = subprocess.run([sys.executable, "gd/capacity.py", "--seed", str(s), "--out", out],
                       capture_output=True, text=True)
    print(r.stdout[-4000:], flush=True)
    if r.returncode != 0:
        print("STDERR", r.stderr[-3000:], flush=True)
    print(f"seed {s} done in {(time.time()-t0)/60:.1f} min rc={r.returncode}", flush=True)
print("ALL DONE", flush=True)
