s=open("manuscript/main.tex",encoding="utf-8").read()
i=s.find(r"\title{")
j=s.find(r"\section{Introduction}")
print(s[i:j])
