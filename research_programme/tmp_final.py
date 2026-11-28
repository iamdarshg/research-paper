import pymupdf
d=pymupdf.open("manuscript/main.pdf")
print("pages:",len(d))
# confirm the new table values and lifted claims appear
txt="\n".join(d[i].get_text() for i in range(len(d)))
for probe in ["0.993","0.949","0.570","0.8047","99.74","13.5%","behandish","Proposition 1",
              "0.71","0.710","arm-dependent"]:
    print(("OK   " if probe in txt else "MISS "), probe)
