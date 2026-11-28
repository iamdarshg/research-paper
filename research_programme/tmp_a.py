import pymupdf
d=pymupdf.open("manuscript/main.pdf")
txt="\n".join(d[i].get_text() for i in range(len(d)))
for p in ["Jignasu","Sparc3D","Auto-Connect","Topology-Aware","Hu, Jiangbei","Guo, Jingfeng"]:
    print(("OK   " if p in txt else "MISS "), p)
