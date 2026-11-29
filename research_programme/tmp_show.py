s=open("manuscript/main.tex",encoding="utf-8").read().split("\n")
i=[n for n,l in enumerate(s) if "blindness is fixable" in l][0]
print("\n".join(f"{n+1:5d}| {l}" for n,l in enumerate(s[i:i+48], start=i)))
