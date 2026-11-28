import re
s=open("manuscript/main.tex",encoding="utf-8").read()
for pat in ["seed $0$","six clusters","6 clusters","seed 0","\\ref{fig:census}","partial"]:
    hits=[s[:m.start()].count("\n")+1 for m in re.finditer(re.escape(pat),s)]
    print(f"{pat!r}: {hits}")
