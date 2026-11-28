s=open("manuscript/main.tex",encoding="utf-8").read()
i=s.find(r"\subsection{A one-voxel slit is invisible")
j=s.find(r"\subsection{The corruption is real but cheaply repairable}")
print(s[i:j])
