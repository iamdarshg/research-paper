import pymupdf
d=pymupdf.open("manuscript/main.pdf")
for i in range(16,23):
    t=d[i].get_text()
    for line in t.split("\n"):
        if any(s in line for s in ("Sparc","Zhihao","Topology-Aware","Auto-Connect","Jiangbei","Jingfeng","Anatomica","Behandish")):
            print(i+1,"|",line.strip()[:100])
