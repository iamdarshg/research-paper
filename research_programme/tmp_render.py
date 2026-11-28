import pymupdf
d=pymupdf.open("manuscript/main.pdf")
for i in (7,10,11):
    p=d[i]
    pix=p.get_pixmap(dpi=110)
    pix.save(f"tmp_page{i+1}.png")
    print("saved",i+1,pix.width,pix.height)
