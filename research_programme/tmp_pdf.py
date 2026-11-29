import fitz
d=fitz.open("manuscript/main.pdf")
for pno in range(d.page_count):
    t=d[pno].get_text()
    if "blindness is fixable" in t:
        print("page", pno+1)
        i=t.index("blindness is fixable")
        print(t[i:i+1500])
        break
