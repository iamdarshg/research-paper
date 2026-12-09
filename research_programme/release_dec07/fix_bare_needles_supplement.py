"""Scope the supplement's bare numeric needles, the same defect fixed for the manuscript.

The manuscript had 23 bare numeric needles that pinned nothing (round 113). The
supplement still had 7. Each is replaced by the surrounding phrase that carries the
claim, verified against the rendered supplement PDF before the edit is accepted.

Note the supplement's own tabular renderings: rows appear as "93.8 % (30/32)", so the
replacement strings must match that spacing (space before %), not the prose spacing.
"""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
GATE = HERE / 'compile_and_verify.py'
PDF = HERE / 'supplement-working.pdf'

REPLACEMENTS = {
    '80.0': '4,840 epochs, 80.0 % label round-trip',
    '27.5': '27.5 % connected (n=40)',
    '0.241': 'the generated population reaches 0.241',
    '0.395': 'The self-test gives 0.395',
    '0.511': 'scores 0.132 and 0.511 on the same aligned metric',
    '93.8': 'Steering, six-arm class 93.8 %',
    '87.5': '(55/70) 67.1\u201387.5 %',
}


def load(mod_path):
    spec = importlib.util.spec_from_file_location('_gate', str(mod_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    rendered = ' '.join(' '.join(pg.get_text().split()) for pg in pymupdf.open(PDF))
    absent = [v for v in REPLACEMENTS.values() if v not in rendered]
    if absent:
        raise SystemExit(f'NOT IN RENDERED TEXT: {absent!r}')

    src = GATE.read_text(encoding='utf-8')
    changed = 0
    for old, new in REPLACEMENTS.items():
        if repr(old) in src:
            src = src.replace(repr(old), repr(new), 1)
            changed += 1
    GATE.write_text(src, encoding='utf-8')

    mod = load(GATE)
    sup = list(mod.DOCS['supplement-working'])
    bare = [n for n in sup if re.fullmatch(r'[\d.]+%?|[\d.]+%?[\u2013-][\d.]+%?', n.strip())]
    if bare:
        raise SystemExit(f'bare needles remain in supplement: {bare!r}')

    man = len(mod.DOCS['manuscript-working'])
    src = GATE.read_text(encoding='utf-8')
    src = re.sub(r"REQUIRED = \{[^}]*\}",
                 f"REQUIRED = {{'manuscript-working': {man}, 'supplement-working': {len(sup)}}}", src)
    GATE.write_text(src, encoding='utf-8')
    print(f'replaced {changed} bare supplement needles; counts now {man}/{len(sup)}')


if __name__ == '__main__':
    main()