"""Audit the deliverables against the verified metadata.

1. Every arXiv id / DOI mentioned in the three markdown files must exist in
   ALL_VERIFIED.json / ALL_DOIS.json.
2. Every backticked citation key or arXiv id in the markdown must appear in the bib.
3. Every bib entry must correspond to a verified record.
"""
import io
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
LIT = os.path.dirname(HERE)

A = json.load(open(os.path.join(HERE, "ALL_VERIFIED.json"), encoding="utf-8"))
D = json.load(open(os.path.join(HERE, "ALL_DOIS.json"), encoding="utf-8"))
VERIFIED_IDS = set(A.keys())
VERIFIED_DOIS = {k.lower() for k in D}

bib = io.open(os.path.join(LIT, "verified_refs.bib"), encoding="utf-8").read()
bib_ids = set(re.findall(r"^\s*eprint\s*=\s*\{([^}]+)\}", bib, re.M))
bib_dois = {d.lower() for d in re.findall(r"^\s*doi\s*=\s*\{([^}]+)\}", bib, re.M)}
bib_keys = set(re.findall(r"@article\{([^,]+),", bib))

print("bib: %d keys, %d eprints, %d dois" % (len(bib_keys), len(bib_ids), len(bib_dois)))

# --- bib against verified corpus ---
bad = bib_ids - VERIFIED_IDS
print("\n[1] bib eprints NOT in verified corpus:", bad if bad else "none  OK")
bad2 = {d for d in bib_dois if d not in VERIFIED_DOIS and not d.startswith("10.48550")}
print("[2] bib dois NOT in verified corpus:", bad2 if bad2 else "none  OK")

# --- markdown references ---
files = ["PRIOR_ART_MATRIX.md", "NOVELTY_VERDICT.md", "LIT_SUMMARY.md"]
md_ids = set()
md_keys = set()
for f in files:
    t = io.open(os.path.join(LIT, f), encoding="utf-8").read()
    for m in re.findall(r"\b(\d{4}\.\d{4,5})\b", t):
        md_ids.add(m)
    for m in re.findall(r"`([a-z]+\d{4}[a-z0-9]*)`", t):
        md_keys.add(m)
    for m in re.findall(r"\(([a-z]+\d{4}[a-z0-9]*)\)", t):
        md_keys.add(m)
    for m in re.findall(r"DOI (10\.\d{4,9}/[^\s,)\]]+)", t):
        m = m.rstrip(".,);")
        md_ids.add("DOI:" + m)

arxiv_in_md = {x for x in md_ids if not x.startswith("DOI:")}
doi_in_md = {x[4:].lower() for x in md_ids if x.startswith("DOI:")}

print("\n[3] arXiv ids cited in markdown:", len(arxiv_in_md))
missing_arxiv = sorted(x for x in arxiv_in_md if x not in VERIFIED_IDS)
print("    NOT in verified corpus:", missing_arxiv if missing_arxiv else "none  OK")

print("\n[4] DOIs cited in markdown:", len(doi_in_md))
missing_doi = sorted(x for x in doi_in_md if x not in VERIFIED_DOIS)
print("    NOT in verified corpus:", missing_doi if missing_doi else "none  OK")

print("\n[5] citation keys used in markdown:", len(md_keys))
missing_keys = sorted(x for x in md_keys if x not in bib_keys)
print("    NOT in bib:", missing_keys if missing_keys else "none  OK")

print("\n[6] bib keys never cited in markdown:", len(bib_keys - md_keys))
print("   (expected: ancillary references carried in the bib only)")

# --- forbidden-claim scan ---
print("\n[7] scan for unhedged overclaim phrases:")
for f in files:
    t = io.open(os.path.join(LIT, f), encoding="utf-8").read()
    for pat in ["we are the first", "first to show", "novel mechanism",
                "we introduce the first", "no prior work"]:
        if pat.lower() in t.lower():
            print("   HIT", f, repr(pat))
print("   done")

print("\n[8] deliverable sizes:")
for f in files + ["verified_refs.bib"]:
    p = os.path.join(LIT, f)
    t = io.open(p, encoding="utf-8").read()
    print("   %-24s %7d bytes  %5d words" % (f, len(t.encode("utf-8")), len(re.findall(r"\S+", t))))