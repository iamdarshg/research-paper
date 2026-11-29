s=open("gd/verify_numbers.py",encoding="utf-8").read()
i=s.index("    checks = build_checks()")
print(s[i-700:i+900])
