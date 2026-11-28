s=open("gd/stage_a.py",encoding="utf-8").read()
i=s.find("def aggregate_posterior")
print(s[i:i+700])
