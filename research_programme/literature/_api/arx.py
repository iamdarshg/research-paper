"""arXiv/Crossref metadata fetcher for citation verification.

Writes compact JSON per batch. Authoritative: arXiv Atom API + Crossref REST API.
Usage:
  python arx.py ids 2512.05394 2306.05562 ...
  python arx.py search "query string" [max_results]
  python arx.py doi 10.2514/1.J066320 ...
"""
import io
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def get(url, tries=4):
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "lit-verify/1.0 (research)"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(3 * (i + 1))
    raise RuntimeError(f"failed {url}: {last}")


def parse_atom(xml_text):
    out = []
    root = ET.fromstring(xml_text)
    for e in root.findall("a:entry", NS):
        aid = e.findtext("a:id", "", NS)
        m = re.search(r"abs/(.+)$", aid)
        out.append(
            {
                "arxiv_id": m.group(1) if m else aid,
                "title": " ".join((e.findtext("a:title", "", NS) or "").split()),
                "published": e.findtext("a:published", "", NS),
                "updated": e.findtext("a:updated", "", NS),
                "authors": [a.findtext("a:name", "", NS) for a in e.findall("a:author", NS)],
                "abstract": " ".join((e.findtext("a:summary", "", NS) or "").split()),
                "comment": " ".join((e.findtext("arxiv:comment", "", NS) or "").split()),
                "journal_ref": " ".join((e.findtext("arxiv:journal_ref", "", NS) or "").split()),
                "doi": e.findtext("arxiv:doi", "", NS),
                "primary": (e.find("arxiv:primary_category", NS).get("term")
                            if e.find("arxiv:primary_category", NS) is not None else ""),
                "categories": [c.get("term") for c in e.findall("a:category", NS)],
            }
        )
    return out


def fetch_ids(ids, chunk=40):
    all_rows = []
    for i in range(0, len(ids), chunk):
        part = ids[i:i + chunk]
        url = "http://export.arxiv.org/api/query?id_list=%s&max_results=%d" % (
            ",".join(part), len(part) + 5)
        all_rows.extend(parse_atom(get(url)))
        time.sleep(3)
    return all_rows


def fetch_search(q, max_results=25, sort="relevance"):
    url = (
        "http://export.arxiv.org/api/query?search_query=%s&start=0&max_results=%d&sortBy=%s"
        % (urllib.parse.quote(q), max_results, sort)
    )
    return parse_atom(get(url))


def fetch_doi(dois):
    out = []
    for d in dois:
        url = "https://api.crossref.org/works/" + urllib.parse.quote(d)
        try:
            j = json.loads(get(url))
            m = j["message"]
            out.append(
                {
                    "doi": m.get("DOI"),
                    "title": (m.get("title") or [""])[0],
                    "container": (m.get("container-title") or [""])[0],
                    "volume": m.get("volume", ""),
                    "issue": m.get("issue", ""),
                    "page": m.get("page", ""),
                    "publisher": m.get("publisher", ""),
                    "year": (m.get("issued", {}).get("date-parts") or [[None]])[0][0],
                    "authors": [
                        (a.get("family", "") + ", " + a.get("given", "")).strip(", ")
                        for a in m.get("author", [])
                    ],
                    "type": m.get("type", ""),
                }
            )
        except Exception as e:  # noqa: BLE001
            out.append({"doi": d, "ERROR": str(e)})
        time.sleep(1)
    return out


def dump(name, obj):
    path = os.path.join(HERE, name)
    with io.open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    print("WROTE", path, "n=", len(obj) if hasattr(obj, "__len__") else "?")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "ids":
        dump("ids_%s.json" % sys.argv[2][:40].replace(".", "_").replace("/", "_"),
             fetch_ids(sys.argv[2:]))
    elif mode == "search":
        dump("search_%s.json" % re.sub(r"\W+", "_", sys.argv[2])[:60],
             fetch_search(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 25))
    elif mode == "doi":
        dump("doi_%s.json" % re.sub(r"\W+", "_", sys.argv[2])[:40], fetch_doi(sys.argv[2:]))