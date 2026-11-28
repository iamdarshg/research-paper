import pymupdf,re
d=pymupdf.open("manuscript/main.pdf")
txt="\n".join(d[i].get_text() for i in range(len(d)))
nums=re.findall(r"^\[(\d+)\]",txt,re.M)
print("max ref number:",max(int(n) for n in nums) if nums else None,"count",len(nums))
for p in ["Behandish","Jignasu","Kadry","Li, Zhihao","Guo"]:
    print(("OK   " if p in txt else "MISS "), p)
