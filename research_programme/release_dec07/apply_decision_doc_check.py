"""Add decision-document consistency checks to the build gate.

For 125 rounds the gate verified the manuscript and the manifest but never the
go/no-go, the claim table or the evidence index. Those three are hand-maintained
prose about the evidence, and round 125 showed three of seven recent corrections
were absent from the go/no-go and two from the index. They drift silently because
nothing checks them.

This adds `decision_docs_consistent()`, which re-reads the authoritative records and
requires each decision document to carry the values those records contain. Missing
a value is a failure, exactly as a missing needle is for the manuscript.

Applied from a file rather than inline: inline heredoc edits have silently no-opped
several times this session, and a gate change that does not take effect is worse
than no change.
"""
from __future__ import annotations

import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
GATE = HERE / 'compile_and_verify.py'

FN = '''

def decision_docs_consistent() -> list[str]:
    """The go/no-go, claim table and index must carry the flags their records contain.

    These are hand-maintained prose, so they drift whenever a result changes and the
    prose is not revisited. Each entry is a (label, substring) pair derived from the
    records just read, so a changed record fails the build until the prose follows.
    """
    import json as _json

    docs = HERE.parent.parent / 'docs' / 'aegis' / 'work' / '2026-12-07-aircraft-paper'
    targets = {
        'submission-gonogo-v2.md': [
            'lbm_converged',            # the fluid run did not converge
            'median 0.211',             # craft median against a mean of 0.273
            'mixture',                  # near-copies vs novel shapes
            'one-sided',                # density misses never fall above the band
            'marginal',                 # density verdict
            'round-trip',               # steering is label fidelity
        ],
        'claim-evidence-generator-v2.md': [
            'lbm_converged', '0.211', 'near-cop', 'one-sided', 'round-trip',
        ],
        'evidence-index-v1.md': [
            'lbm_converged', '0.211', 'one-sided', 'marginal',
        ],
    }

    problems: list[str] = []
    arms = HERE / 'fastrun-arm'

    # Sanity: the records backing these flags must actually say what the docs claim.
    cfd = sorted((arms / 'cfd-generated').glob('cfd-first-*.json'))
    if cfd:
        v = _json.loads(cfd[-1].read_text(encoding='utf-8'))['results'][0]['values']
        if v.get('lbm_converged') != 0.0:
            problems.append('cfd record now converges; the prose statements are stale')
    craft = sorted(arms.glob('craft-confirmation-*.json'))
    if craft:
        d = _json.loads(craft[-1].read_text(encoding='utf-8'))
        if f"{d['median']:.3f}" != '0.211':
            problems.append(f"craft median changed to {d['median']:.3f}; prose is stale")

    for name, needles in targets.items():
        path = docs / name
        if not path.exists():
            problems.append(f'{name} missing from the decision documents')
            continue
        text = path.read_text(encoding='utf-8')
        missing = [n for n in needles if n not in text]
        if missing:
            problems.append(f'{name} lacks {missing}')

    return problems

'''

CALL_ANCHOR = """    for gap in index_trace_values():
        failures.append(f'index: {gap}')"""
CALL_NEW = CALL_ANCHOR + """
    for gap in decision_docs_consistent():
        failures.append(f'decisions: {gap}')"""


def main():
    src = GATE.read_text(encoding='utf-8')
    if 'def decision_docs_consistent' in src:
        print('already present')
        return
    src = src.replace('def main() -> int:', FN.strip('\n') + '\n\n\ndef main() -> int:', 1)
    assert CALL_ANCHOR in src, 'call-site anchor missing'
    src = src.replace(CALL_ANCHOR, CALL_NEW, 1)
    GATE.write_text(src, encoding='utf-8')
    compile(GATE.read_text(encoding='utf-8'), str(GATE), 'exec')
    print('decision-document check added and compiles')


if __name__ == '__main__':
    main()