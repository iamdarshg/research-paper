import io
p = 'gen_bib.py'
t = io.open(p, encoding='utf-8').read()
old = '    ("bac2021scikitdimension", "2109.02596", None, None, None),'
new = ('    ("bac2021scikitdimension", "2109.02596", None, None, None),\n'
       '    ("gomtsyan2019geomle", "1904.06151", None, None, None),')
assert old in t and 'gomtsyan' not in t
t = t.replace(old, new)
io.open(p, 'w', encoding='utf-8', newline='\n').write(t)
print("patched")
