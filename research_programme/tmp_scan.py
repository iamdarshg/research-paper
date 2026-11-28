src=open("manuscript/main.tex",encoding="utf-8").read()
for kw in ["arrangement","Proposition","confusion","TP","descriptor"]:
    idx=[i for i in range(len(src)) if src.startswith(kw,i)]
    print(kw, "count=",len(idx), "first lines:", [src[:i].count("\n")+1 for i in idx[:6]])
