s=open("REVIEWER_FINDINGS_1.md",encoding="utf-8").read()
i=s.find("## C1"); j=s.find("## C2")
print(s[i:j])
