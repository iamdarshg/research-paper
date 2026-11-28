import pymupdf,re
d=pymupdf.open("manuscript/main.pdf")
txt="\n".join(d[i].get_text() for i in range(len(d)))
for probe in ["Surface reconstrucTion","Sparse Representation","Connectivity-Preserving",
              "Topology-Aware","Topological Discrepancies"]:
    print(("OK   " if probe in txt else "MISS "), probe)
tex=open("manuscript/main.tex",encoding="utf-8").read()
for k in ["jignasu2024stitch","li2025sparc3d","guo2025autoconnect","hu2024topologyaware"]:
    print("cited in tex:",k, tex.count(k))
