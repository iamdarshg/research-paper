import pymupdf
d=pymupdf.open("manuscript/main.pdf")
txt="\n".join(d[i].get_text() for i in range(len(d)))
for probe in ["Behandish","STITCH","Anatomica","Sparc3D","Auto-Connect","0.805","0.570","0.077"]:
    print(("OK   " if probe in txt else "MISS "), probe)
