import io
p = 'PRIOR_ART_MATRIX.md'
t = io.open(p, encoding='utf-8').read()
old = 'DOI 10.1109/ICCV48922.2021.**00670**'
new = 'DOI 10.1109/ICCV48922.2021.00670'
assert old in t
t = t.replace(old, new)
io.open(p, 'w', encoding='utf-8', newline='\n').write(t)
print('fixed DOI rendering')

# confirm the two phrase hits are negations
for f in ['NOVELTY_VERDICT.md', 'LIT_SUMMARY.md']:
    s = io.open(f, encoding='utf-8').read()
    for m in __import__('re').finditer(r'novel mechanism', s, __import__('re').I):
        print(f, '->', repr(s[max(0,m.start()-40):m.end()+10]))
