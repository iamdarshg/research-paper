import io, re

t = io.open('verified_refs.bib', encoding='utf-8').read()

# Strict per-entry split: each entry must be '@article{key,' ... balanced '}'
entries = re.findall(r'@article\{([^,]+),(.*?)\n\}\n', t, re.S)
print("entries matched by strict pattern:", len(entries))

bad = []
for key, body in entries:
    d = 0
    for c in body:
        d += (c == '{') - (c == '}')
    if d != 0:
        bad.append((key, 'unbalanced', d))
    # required fields
    for req in ('author', 'title', 'year'):
        if not re.search(r'^\s*%s\s*=\s*\{' % req, body, re.M):
            bad.append((key, 'missing ' + req, None))
    # no stray '@' inside a field body
    if '@' in body:
        bad.append((key, 'stray @', None))

print("problems:", bad if bad else "none  OK")

# no entry should be empty
for key, body in entries:
    if len(body.strip()) < 40:
        print("SUSPICIOUSLY SHORT:", key)

# check every entry ends with a note or doi/eprint (traceability marker)
nonote = [k for k, b in entries if 'Verified via' not in b]
print("entries without a verification note:", nonote if nonote else "none  OK")

# author field sanity: no empty authors, no lone commas
for key, body in entries:
    m = re.search(r'^\s*author\s*=\s*\{(.*?)\},\s*$', body, re.M)
    if not m:
        print("NO AUTHOR FIELD:", key); continue
    a = m.group(1)
    if a.strip() == '' or a.startswith(',') or a.endswith(',') or ',,' in a:
        print("MALFORMED AUTHORS:", key, repr(a[:80]))
print("\nDone.")
