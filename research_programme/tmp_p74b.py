s=open("MATH_NOTES.md",encoding="utf-8").read()
i=s.find("Proposition 7.4")
print(s[max(0,i-200):i+900])
