s=open("gd/verify_numbers.py",encoding="utf-8").read().split("\n")
for i in range(144,156):
    print(f"{i+1:5d}| {s[i]}")
