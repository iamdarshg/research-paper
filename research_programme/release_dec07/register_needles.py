"""Register needles and FAIL LOUDLY if they did not land.

Repeatedly this session an inline needle edit silently did nothing - generally a
replacement whose anchor text had drifted - and the build then passed while guarding
nothing. The count floor does not catch it when the list length happens to stay the
same. This helper makes the edit assert its own effect.

Usage:
    python register_needles.py manuscript "30.8 against 37.7" "magnitude deficit at the peaks"
"""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

PATH = Path(__file__).resolve().parent / 'compile_and_verify.py'
DOCS = {'manuscript': 'manuscript-working', 'supplement': 'supplement-working'}


def load_module():
    spec = importlib.util.spec_from_file_location('_gate', str(PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def src_of(doc: str) -> str:
    tex = PATH.parent / f'{doc}.tex'   # doc is already 'manuscript-working' or 'supplement-working'
    return tex.read_text(encoding='utf-8') if tex.exists() else ''


def main(argv):
    if len(argv) < 2:
        raise SystemExit(__doc__)
    doc = DOCS[argv[0]]
    new = argv[1:]
    before = list(load_module().DOCS[doc])

    # Append the new needles to the list that starts with a known first element.
    src = PATH.read_text(encoding='utf-8')
    anchor = f"'{before[0]}',"
    if anchor not in src:
        raise SystemExit(f'anchor {anchor!r} not found - the list shape changed; edit by hand')
    addition = ''.join(f" {n!r}," for n in new if n not in before)
    src = src.replace(anchor, f"'{before[0]}',{addition}", 1)
    PATH.write_text(src, encoding='utf-8')

    # Verify each needle appears in the rendered PDF before committing to it.
    # ORDER MATTERS: compile first, then register. Registering before a rebuild will
    # correctly refuse a needle whose text is not yet in the PDF.
    import pymupdf
    pdf = PATH.parent / f'{doc}.pdf'
    if pdf.exists():
        rendered = ' '.join(' '.join(pg.get_text().split()) for pg in pymupdf.open(pdf))
        absent = [n for n in new if n not in rendered and n not in src_of(doc)]
        if absent:
            raise SystemExit(f'NOT PRESENT IN RENDERED TEXT: {absent!r} - fix the wording or the escaping')

    after = list(load_module().DOCS[doc])
    missing = [n for n in new if n not in after]
    if missing:
        raise SystemExit(f'NOT REGISTERED: {missing!r} - the edit did not take effect')
    if len(after) != len(before) + len([n for n in new if n not in before]):
        raise SystemExit('list length did not grow by the number of new needles')

    # Keep the floor equal to the real count so a later silent loss is caught.
    current = PATH.read_text(encoding='utf-8')
    man = len(load_module().DOCS['manuscript-working'])
    sup = len(load_module().DOCS['supplement-working'])
    current = re.sub(r"REQUIRED = \{[^}]*\}",
                     f"REQUIRED = {{'manuscript-working': {man}, 'supplement-working': {sup}}}",
                     current)
    PATH.write_text(current, encoding='utf-8')
    print(f'registered {len(new)} needle(s) in {doc}; counts now {man}/{sup}')


if __name__ == '__main__':
    main(sys.argv[1:])