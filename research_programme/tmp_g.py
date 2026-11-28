import re
src=open("manuscript/main.tex",encoding="utf-8").read()
for m in re.finditer(r"[Gg]rammar", src):
    ln=src[:m.start()].count("\n")+1
    print(ln, src[max(0,m.start()-90):m.start()+110].replace("\n"," "))
