"""PROBE B: re-derive Table 6 (capacity), Table 7 (resolution) and Table 3/4 (blindness)
directly from the JSON artefacts and compare against the values typeset in main.tex.

gd/verify_numbers.py only checks that a STRING appears somewhere in the paper, so a wrong
row/label mapping passes it.  Here the mapping itself is checked.

Tables are read out of the .tex source so the comparison is against what the PDF actually
prints, not against a template.
"""
import json
import os
import re

PROG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(PROG, "data")
TEXDIR = os.path.join(PROG, "manuscript")


def load(n):
    return json.load(open(os.path.join(DATA, n)))


def tex(n):
    return open(os.path.join(TEXDIR, n), encoding="utf-8").read()


print("=" * 78)
print("TABLE 6  capacity_all3.json")
print("=" * 78)
C = load("capacity_all3.json")
print("top keys:", list(C.keys())[:20])
print(json.dumps({k: C[k] for k in list(C)[:3]}, indent=1)[:1200])