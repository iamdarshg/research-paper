s=open("manuscript/main.tex",encoding="utf-8").read()
i=s.find(r"\subsection{The failure is representational")
j=s.find(r"\subsection{The defect survives a matched-occupancy control}")
print(s[i:j])
