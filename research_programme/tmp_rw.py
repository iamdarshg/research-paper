s=open("manuscript/main.tex",encoding="utf-8").read()
i=s.find("Topological validity of generated 3D shapes")
print(repr(s[i-1200:i+1700]))
