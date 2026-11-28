s=open("manuscript/main.tex",encoding="utf-8").read()
i=s.find(r"\section{Limitations}")
j=s.find(r"\section{Conclusion}")
print(s[i:j])
