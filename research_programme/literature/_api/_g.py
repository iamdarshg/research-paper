import json, sys, io
sys.path.insert(0, '.')
from arx import fetch_ids
rows = fetch_ids(['1904.06151'])
json.dump(rows, open('ids_batch8.json','w',encoding='utf-8'), ensure_ascii=False, indent=1)
out = io.open('_got.txt','w',encoding='utf-8')
for r in rows:
    out.write('%s | %s\nA: %s\nJR: %s\nABS: %s\n' % (r['arxiv_id'], r['title'], '; '.join(r['authors'][:6]), r.get('journal_ref',''), r['abstract'][:400]))
out.close()
print('fetched', len(rows))
