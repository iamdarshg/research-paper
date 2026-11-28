s=open("manuscript/main.tex",encoding="utf-8").read().split("\n")
for a,b in [(105,132),(220,232)]:
    print("--- lines",a,"to",b,"---")
    for i in range(a,min(b,len(s))): print(i+1,":",s[i])
