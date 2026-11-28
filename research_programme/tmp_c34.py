s=open("REVIEWER_FINDINGS_1.md",encoding="utf-8").read()
i=s.find("## C3"); j=s.find("## M1 ")
print(s[i:j][:9000])
