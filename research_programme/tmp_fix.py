import re
p="gd/grammar.py"
s=open(p,encoding="utf-8").read()
s=s.replace("        live = orb.ravel()\n        rank = {}","        live = orb3.ravel()\n        rank = {}")
s=s.replace("            live = orb.ravel()\n            want2","            live = orb3.ravel()\n            want2")
open(p,"w",encoding="utf-8").write(s)
print("live=orb3 count:", s.count("orb3.ravel()"))
print("live=orb count:", s.count("orb.ravel()"))
