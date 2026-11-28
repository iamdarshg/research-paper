import pymupdf
d=pymupdf.open("manuscript/main.pdf")
print("pages:",len(d))
for i in (0,1,5):
    t=d[i].get_text()
    print("=== page",i+1,"===")
    print(t[:1100])
