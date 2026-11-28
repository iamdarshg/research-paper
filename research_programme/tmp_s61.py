s=open("manuscript/main.tex",encoding="utf-8").read()
i=s.find("\\subsection{Reconstruction already destroys")
j=s.find("\\subsection{The failure is representational")
print(s[i:j])
