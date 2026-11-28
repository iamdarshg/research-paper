import pymupdf
d=pymupdf.open("manuscript/main.pdf")
print("pymupdf pages:",len(d))
for i in range(len(d)):
    t=[l for l in d[i].get_text().split("\n") if l.strip()][:1]
    print(i+1,"|",(t[0] if t else "")[:88])
