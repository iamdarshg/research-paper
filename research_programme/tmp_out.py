s=open("manuscript/main.tex",encoding="utf-8").read().split(chr(10))
# print lines 830..900 to find the exact insertion point in 6.5
for i in range(855, 900):
    print(f"{i+1:5d}| {s[i]}")
