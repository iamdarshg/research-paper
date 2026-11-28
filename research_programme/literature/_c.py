import io, re
for f, subs in [
    ('NOVELTY_VERDICT.md', [
        ('`verified_refs.bib` (134 entries), `PRIOR_ART_MATRIX.md` (102 tabulated\npapers)',
         '`verified_refs.bib` (135 entries), `PRIOR_ART_MATRIX.md` (103 tabulated\npapers)'),
    ]),
    ('LIT_SUMMARY.md', [
        ('134 verified references (`verified_refs.bib`, 132 arXiv + 2 Crossref, all read back',
         '135 verified references (`verified_refs.bib`, 133 arXiv + 2 Crossref, all read back'),
        ('102 papers in `PRIOR_ART_MATRIX.md`', '103 papers in `PRIOR_ART_MATRIX.md`'),
    ]),
]:
    t = io.open(f, encoding='utf-8').read()
    for old, new in subs:
        if old in t:
            t = t.replace(old, new); print('OK  ', f, '<-', old[:45])
        else:
            print('MISS', f, '|', old[:70])
    io.open(f, 'w', encoding='utf-8', newline='\n').write(t)
