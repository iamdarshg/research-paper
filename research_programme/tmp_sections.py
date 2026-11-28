import re
src=open("manuscript/main.tex",encoding="utf-8").read()
for m in re.finditer(r"\\(section|subsection|paragraph)\{([^}]*)\}", src):
    print(src[:m.start()].count("\n")+1, m.group(1), "|", m.group(2))
