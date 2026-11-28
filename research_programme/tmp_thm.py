p="manuscript/main.tex"
s=open(p,encoding="utf-8").read()
old=r"\usepackage{amsmath,amssymb}"
assert old in s
new=r"""\usepackage{amsmath,amssymb}
\usepackage{amsthm}
\newtheorem{proposition}{Proposition}"""
s=s.replace(old,new,1)
open(p,"w",encoding="utf-8").write(s)
print("amsthm + proposition env added")
