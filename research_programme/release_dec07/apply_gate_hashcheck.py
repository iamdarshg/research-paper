"""Insert manifest hash verification into compile_and_verify.py.

Written as a script file rather than an inline heredoc because the audit trail should
show exactly what was inserted. Note the entry format: pinned run files are
{"bytes", "sha256"} dicts, scripts are bare hash strings, and comparing the wrong
shape produced 31 spurious "mismatches" earlier in this session.
"""
from pathlib import Path

PATH = Path(__file__).resolve().parent / 'compile_and_verify.py'
FUNC = '''

def manifest_hash_mismatches() -> list[str]:
    """Every pinned hash must still match the file on disk.

    Run files are stored as {"bytes", "sha256"}; scripts as bare hash strings.
    Comparing the wrong shape reports dozens of false mismatches, so the shape is
    resolved explicitly here rather than inferred.
    """
    import hashlib as _hashlib
    import json as _json

    here = HERE
    man = _json.loads((here / 'generator-manifest.json').read_text(encoding='utf-8'))
    bad: list[str] = []

    def check(label, path, entry):
        if not path.exists():
            bad.append(f'{label} missing')
            return
        expected = entry['sha256'] if isinstance(entry, dict) else entry
        actual = _hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            bad.append(f'{label} hash mismatch (rebuild the manifest)')

    for name, ent in man['scripts'].items():
        check(name, here / name, ent)
    for run, d in man['runs'].items():
        for f, ent in d.get('files', {}).items():
            check(f'{run}/{f}', here / run / f, ent)
    return bad

'''

CALL = """    for gap in manifest_coverage():
        failures.append(f'manifest: {gap} not pinned')
    for gap in manifest_hash_mismatches():
        failures.append(f'manifest: {gap}')"""


def main():
    src = PATH.read_text(encoding='utf-8')
    if 'def manifest_hash_mismatches' in src:
        print('already present')
        return
    anchor = 'def main() -> int:'
    assert anchor in src, 'main() anchor missing'
    src = src.replace(anchor, FUNC.strip('\n') + '\n\n\n' + anchor, 1)
    old_call = """    for gap in manifest_coverage():
        failures.append(f'manifest: {gap} not pinned')"""
    assert old_call in src, 'call-site anchor missing'
    src = src.replace(old_call, CALL, 1)
    PATH.write_text(src, encoding='utf-8')
    compile(src, str(PATH), 'exec')
    print('hash verification inserted and compiles')


if __name__ == '__main__':
    main()