"""Replace bare numeric needles with sentence-scoped ones.

A needle that is only a number ('0.273', '80.0') pins nothing: any unrelated
sentence containing the token satisfies it, so a mutated claim can still pass.
This is the exact hazard recorded in project memory ("presence-of-string is not
pinning"). Each bare needle is replaced by the surrounding phrase that carries the
claim, taken from the rendered PDF.

Fails loudly if a replacement string is not present in the rendered text.
"""
from __future__ import annotations

import importlib.util
import pymupdf
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
GATE = HERE / 'compile_and_verify.py'
PDF = HERE / 'manuscript-working.pdf'

# bare needle -> sentence-scoped replacement, verified against the rendered text
REPLACEMENTS = {
    '80.0': 'that is 80.0%',
    '27.5': 'far above the 27.5% at unit sampling temperature',
    '77.5': 'containing the 77.5% reached by real latents',
    '0.241': 'the generated population reaches 0.241',
    '0.395': 'The self-test gives 0.395',
    '0.511': 'scores 0.132 and 0.511 on the same aligned metric',
    '14.6': '(11 of 40, 95% interval 14.6',
    '64.4': '32 of 40 = 80.0% (95% interval 64.4',
    '0.71': 'Density did not replicate at n=40 (median 0.71%',
    '0.424': 'scores 0.424 (median 0.412) over forty draws',
    '0.412': 'scores 0.424 (median 0.412) over forty draws',
    '76.7': '23 = 76.7% are single-component',
    '57.7': 'exact 95% interval 57.7',
    '0.352': 'average 0.352 against the 0.395 self-test',
    '0.621': 'generated population\u2019s favour (0.450 against 0.621',
    '0.450': 'generated population\u2019s favour (0.450 against 0.621',
    '2.09': 'of 2.09%, with a 10th percentile',
    '67.1': 'an independent confirmation block (67.1',
    '0.318': 'at 0.85 it falls to 0.318',
    '0.479': 'rises from 0.295 to 0.479',
    '96500': 'twenty further unused seeds (96500',
    '12\u201374': 'intervals are wide (12\u201374%',
    '3\u201356': 'against 3\u201356% at 1.0',
}


def load(module_path):
    spec = importlib.util.spec_from_file_location('_gate', str(module_path))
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
        token_old = repr(old)
        token_new = repr(new)
        if token_old in src:
            src = src.replace(token_old, token_new, 1)
            changed += 1
    GATE.write_text(src, encoding='utf-8')

    needles = list(load(GATE).DOCS['manuscript-working'])
    bare = [n for n in needles if re.fullmatch(r'[\d.]+%?|[\d.]+%?[\u2013-][\d.]+%?', n.strip())]
    if bare:
        raise SystemExit(f'bare needles remain: {bare!r}')

    man, sup = len(needles), len(load(GATE).DOCS['supplement-working'])
    src = GATE.read_text(encoding='utf-8')
    src = re.sub(r"REQUIRED = \{[^}]*\}",
                 f"REQUIRED = {{'manuscript-working': {man}, 'supplement-working': {sup}}}", src)
    GATE.write_text(src, encoding='utf-8')
    print(f'replaced {changed} bare needles; counts now {man}/{sup}')


if __name__ == '__main__':
    main()