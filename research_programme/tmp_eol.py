import glob, os
for p in ["gd/desc_topo.py","gd/sec_desc_topo.py","gd/desc_ablation.py","gd/topo_yield.py","tests/test_desc_topo.py","manuscript/main.tex","gd/build_paper.py","gd/verify_numbers.py"]:
    b=open(p,"rb").read()
    crlf=b.count(b"\r\n"); lf=b.count(b"\n")
    print(f"{p:32s} bytes={len(b):7d} crlf={crlf:6d} lf={lf:6d} bare_lf={lf-crlf:6d}")
