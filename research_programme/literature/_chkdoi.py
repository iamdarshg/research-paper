import io, json, re, os
A = json.load(open('_api/ALL_VERIFIED.json', encoding='utf-8'))
# every DOI that the arXiv API itself returned for our records
arxiv_dois = {}
for k, r in A.items():
    if r.get('doi'):
        arxiv_dois[r['doi'].lower()] = (k, r['title'])
print("DOIs supplied by the arXiv API for verified records:", len(arxiv_dois))
for d,(k,t) in sorted(arxiv_dois.items()):
    print("   %-38s <- %s" % (d, k))

bib = io.open('verified_refs.bib', encoding='utf-8').read()
bib_dois = {d.lower() for d in re.findall(r'^\s*doi\s*=\s*\{([^}]+)\}', bib, re.M)}
print("\nbib dois:", len(bib_dois))
unexplained = bib_dois - set(arxiv_dois) - {'10.1016/j.cad.2023.103609','10.1038/s41586-024-07566-y'}
print("bib dois with NO traceable source:", unexplained if unexplained else "none  OK")
