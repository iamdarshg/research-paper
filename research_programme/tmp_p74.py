s=open("MATH_NOTES.md",encoding="utf-8").read()
i=s.find("7.4")
print(s[max(0,i-2500):i+2600])
