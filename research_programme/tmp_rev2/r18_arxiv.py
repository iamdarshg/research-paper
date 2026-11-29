"""PROBE H: arXiv novelty sweep for 2025-2026 work on (i) metric blindness to topology in
generative 3D evaluation, and (ii) a joint connectivity+novelty statistic.

Uses the public arXiv API (export.arxiv.org).  Queries are phrased as boolean all:"phrase"
groups so results are reproducible.  Prints id, date, title for every hit.
"""
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

NS = {"a": "http://www.w3.org/2005/Atom"}

QUERIES = [
    ('connectivity-metric-blind', 'all:"connectivity" AND all:"occupancy" AND all:"voxel" '
                                  'AND all:"generative" AND all:"evaluation"'),
    ('topology-eval-3dgen', 'all:"topological" AND all:"evaluation metric" AND all:"3D generation"'),
    ('component-count-eval', 'all:"connected component" AND all:"generative" AND all:"volumetric"'),
    ('metric-blind', 'all:"metric" AND all:"blind" AND all:"topology"'),
    ('fragmentation-vae', 'all:"fragmented" AND all:"VAE" AND all:"3D shape"'),
    ('novelty-memorization-shape', 'all:"memorization" AND all:"3D shape generation" AND '
                                   'all:"novelty"'),
    ('single-component-gate', 'all:"single connected component" AND all:"generative"'),
    ('occupancy-iou-blind', 'all:"IoU" AND all:"topological" AND all:"insensitive"'),
]


def q(expr, n=25):
    url = ("http://export.arxiv.org/api/query?search_query=" + urllib.parse.quote(expr) +
           f"&start=0&max_results={n}&sortBy=submittedDate&sortOrder=descending")
    for attempt in range(3):
        try:
            return urllib.request.urlopen(url, timeout=90).read()
        except Exception as e:  # noqa: BLE001
            print("   retry", attempt, e)
            time.sleep(4)
    return None


seen = {}
for tag, expr in QUERIES:
    print("=" * 78)
    print(tag, "|", expr)
    raw = q(expr, 25)
    if raw is None:
        print("  FAILED")
        continue
    root = ET.fromstring(raw)
    tot = root.find("{http://a9.com/-/spec/opensearch/1.1/}totalResults")
    print("  totalResults:", tot.text if tot is not None else "?")
    for e in root.findall("a:entry", NS):
        aid = e.find("a:id", NS).text.rsplit("/", 1)[-1]
        title = " ".join(e.find("a:title", NS).text.split())
        pub = e.find("a:published", NS).text[:10]
        seen[aid] = (pub, title)
        print(f"  {aid:<14} {pub}  {title[:110]}")
    time.sleep(3)

print("\n" + "=" * 78)
print("ALL HITS SORTED BY DATE (2025-2026 only)")
for aid, (pub, title) in sorted(seen.items(), key=lambda kv: kv[1][0], reverse=True):
    if pub >= "2025-01-01":
        print(f"  {pub}  {aid:<14} {title[:130]}")