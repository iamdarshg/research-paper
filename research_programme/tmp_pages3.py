import zlib,re
b=open("manuscript/main.pdf","rb").read()
total=0
for m in re.finditer(rb"stream\r?\n",b):
    s=m.end(); e=b.find(b"endstream",s)
    if e<0: continue
    try: d=zlib.decompress(b[s:e])
    except Exception: continue
    if b"/Type" in d:
        c=d.count(b"/Page")-d.count(b"/Pages")
        total+=c
        if c: print("objstm contributes",c)
print("total pages via ObjStm:",total)
