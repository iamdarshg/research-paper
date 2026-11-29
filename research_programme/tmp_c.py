s=open("CLAIMS_EVIDENCE_MATRIX.md",encoding="utf-8").read()
i=s.index("## C17")
print(s[i:i+2800])
