import zlib,re
b=open("manuscript/main.pdf","rb").read()
tot=0
for m in re.finditer(rb"stream\r?\n",b):
    s=m.end(); e=b.find(b"endstream",s)
    if e<0: continue
    try: d=zlib.decompress(b[s:e])
    except Exception: continue
    tot += d.count(b"/Page")-d.count(b"/Pages")
print("pages:",tot,"bytes:",len(b))
