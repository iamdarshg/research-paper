s=open("manuscript/main.tex",encoding="utf-8").read()
i=s.find(r"\section{Dataset}")
j=s.find(r"\section{Results}")
print(s[i:j])
