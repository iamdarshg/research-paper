"""Probe I: check remaining numeric prose claims against committed artefacts."""
import json, os, numpy as np, sys

D = os.path.join(os.path.dirname(__file__), "..", "data")
def J(n): return json.load(open(os.path.join(D, n), encoding="utf-8"))

out = []
def say(*a): out.append(" ".join(str(x) for x in a))

ca = J("connectivity_all3.json")
say("connectivity_all3 top keys:", list(ca.keys())[:12])

# ---- distinct-array fraction & mean pairwise IoU range across arms
def scan_rows(obj, path="", acc=None):
    acc = acc if acc is not None else []
    if isinstance(obj, dict):
        ks = set(obj.keys())
        if {"frac_single", "distinct_frac"} <= ks or {"distinct_frac", "mean_pair_iou"} <= ks:
            acc.append((path, obj))
        for k, v in obj.items():
            scan_rows(v, path + "/" + str(k), acc)
    return acc

rows = scan_rows(ca)
say("rows with distinct_frac:", len(rows))
vals = []
for p, r in rows:
    if "distinct_frac" in r and isinstance(r["distinct_frac"], (int, float)):
        vals.append((p, r.get("arm"), r.get("k", r.get("width")), r["distinct_frac"],
                     r.get("mean_pair_iou")))
if vals:
    df = [v[3] for v in vals]
    say("distinct_frac across all recorded rows: n=%d min=%.6f max=%.6f" % (len(df), min(df), max(df)))
    mp = [v[4] for v in vals if v[4] is not None]
    if mp:
        say("mean_pair_iou: min=%.6f max=%.6f" % (min(mp), max(mp)))
    for v in sorted(vals, key=lambda t: t[3])[:4]: say("  lowest distinct:", v)
    for v in sorted(vals, key=lambda t: t[3])[-4:]: say("  highest distinct:", v)

# ---- yield / gate corpus row, 128 held-out shapes
ty = J("topo_yield.json")
say("\ntopo_yield keys:", list(ty.keys())[:14])
say("topo_yield json dump (trimmed):")
s = json.dumps(ty, indent=1)
say(s[:2600])

tg = J("topo_gate.json")
say("\ntopo_gate summary:", json.dumps(tg.get("summary"), indent=1))
for k in tg:
    if k != "summary":
        say("gate key:", k, "->", type(tg[k]).__name__)

print("\n".join(out))