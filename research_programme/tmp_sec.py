s=open("manuscript/main.tex",encoding="utf-8").read()
import re
for m in re.finditer(r"\\(section|subsection)\{([^}]*)\}",s):
    print(m.start(), m.group(1), m.group(2)[:70])
