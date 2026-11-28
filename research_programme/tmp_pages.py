import zlib,re,sys
b=open("manuscript/main.pdf","rb").read()
n=0
for m in re.finditer(rb"stream\r?\n",b):
    s=m.end()
    e=b.find(b"endstream",s)
    if e<0: continue
    try: d=zlib.decompress(b[s:e])
    except Exception: continue
    n+=d.count(b"/Type /Page")-d.count(b"/Type /Pages")
print("pages:",n,"bytes:",len(b))
