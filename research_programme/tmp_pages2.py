import re
b=open("manuscript/main.pdf","rb").read()
print("raw /Type /Page occurrences:", b.count(b"/Type /Page"), b.count(b"/Type/Page"))
print("Count entries:", re.findall(rb"/Count\s+(\d+)", b)[:12])
print("has ObjStm:", b.count(b"ObjStm"))
