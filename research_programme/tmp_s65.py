s=open("manuscript/main.tex",encoding="utf-8").read()
i=s.find(r"\subsection{The corruption is real but cheaply repairable}")
j=s.find(r"\subsection{The historical collapse narrative")
print(s[i:j])
