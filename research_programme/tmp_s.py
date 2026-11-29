s=open("CLAIMS_EVIDENCE_MATRIX.md",encoding="utf-8").read()
i=s.index("# Limitations register")
print(s[i:i+1200])
