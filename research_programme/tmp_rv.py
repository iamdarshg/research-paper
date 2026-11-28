import re
s=open("REVIEWER_FINDINGS_1.md",encoding="utf-8").read()
print("chars",len(s))
for m in re.finditer(r"^(#{1,4})\s*(.+)$",s,re.M):
    print(len(m.group(1))*"  "+m.group(2)[:120])
