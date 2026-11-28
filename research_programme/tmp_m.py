s=open("REVIEWER_FINDINGS_1.md",encoding="utf-8").read()
i=s.find("## M1 "); j=s.find("## MINOR findings")
t=s[i:j]
print(t[:11000])
