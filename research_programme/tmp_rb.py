p="gd/connectivity.py"
s=open(p,encoding="utf-8").read()
i=s.find("def rebuild")
print(s[i:i+760])
