import json,os
print("=== artefacts present ===")
for f in sorted(os.listdir("data")):
    if f.endswith(".json"):
        print(" ",f, os.path.getsize(os.path.join("data",f)))
