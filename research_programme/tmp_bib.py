s=open("manuscript/refs.bib",encoding="utf-8").read()
i=s.find("{")
print(s[max(0,i-260):i+900])
print("\n--- entry types ---")
import re
print(sorted(set(re.findall(r"@(\w+)\{",s))))
print("n entries",len(re.findall(r"@\w+\{",s)))
