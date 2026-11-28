import sys
try:
    import fitz
except ImportError:
    print("NO_PYMUPDF"); sys.exit(2)
d=fitz.open("manuscript/main.pdf")
print("pages",len(d))
for i in range(len(d)):
    t=d[i].get_text()
    head=[l for l in t.split("\n") if l.strip()][:2]
    print(i+1, "|", " / ".join(head)[:110])
