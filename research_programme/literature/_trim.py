import io, re
p = 'LIT_SUMMARY.md'
t = io.open(p, encoding='utf-8').read()
old = '`. Nothing is inferred from titles.'
new = '`. Nothing inferred from titles.'
assert old in t
t = t.replace(old, new)
io.open(p, 'w', encoding='utf-8', newline='\n').write(t)
print('words:', len(re.findall(r'\S+', t)))
