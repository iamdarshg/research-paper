p="manuscript/main.tex"
s=open(p,encoding="utf-8").read()
bad="`gd/connectivity.py` did not seed"
assert bad in s
s=s.replace(bad,r"\texttt{gd/connectivity.py} did not seed")
assert "`" not in s.split(r"\end{document}")[0].replace(r"``","").replace(r"''",""), "stray backtick remains"
open(p,"w",encoding="utf-8").write(s)
print("backtick fixed")
