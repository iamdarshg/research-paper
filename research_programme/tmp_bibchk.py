import re,os
tex=open("manuscript/main.tex",encoding="utf-8").read()
bib=open("manuscript/refs.bib",encoding="utf-8").read()
keys=set(re.findall(r"@\w+\{([^,]+),",bib))
cited=set()
for m in re.finditer(r"\\cite[pt]?\{([^}]*)\}",tex):
    for k in m.group(1).split(","): cited.add(k.strip())
missing=sorted(cited-keys)
uncited=sorted(keys-cited)
print("bib entries:",len(keys))
print("cited:",len(cited))
print("MISSING (cited but absent):",missing)
print("uncited count:",len(uncited))
print("uncited sample:",uncited[:8])
