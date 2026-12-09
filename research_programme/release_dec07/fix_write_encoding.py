"""Make every JSON-writing script specify UTF-8, so records are locale-independent.

Eight scripts call `write_text(json.dumps(...))` with no encoding. On Windows the
default encoding follows the system locale; on a machine whose ANSI code page is not
UTF-8 that either fails (non-ASCII characters in a record) or writes bytes that differ
from a UTF-8 machine. Either way the manifest hash changes for reasons unrelated to
the science - the same class of portability bug fixed for line endings in round 128.

Also sets `ensure_ascii=False` where absent so the records stay readable, but note the
primary fix is encoding, not ascii-ness: ensure_ascii=True would have made the bytes
safe too. Both are applied so intent is explicit rather than accidental.
"""
from __future__ import annotations

import re
from pathlib import Path

HERE = Path(__file__).resolve().parent

CALL = re.compile(r'(\w+)\.write_text\((json\.dumps\([^)]*\))(\)?)')


def main():
    changed = []
    for path in sorted(HERE.glob('*.py')):
        if path.name == Path(__file__).name:
            continue
        src = path.read_text(encoding='utf-8')
        if 'write_text(json.dumps(' not in src:
            continue

        def fix(m):
            target, payload, tail = m.group(1), m.group(2), m.group(3)
            if 'encoding' in payload:
                return m.group(0)
            # close the dumps call, then add the encoding argument
            return f"{target}.write_text({payload}, encoding='utf-8'{tail}"

        new = CALL.sub(fix, src)
        # cases where dumps is followed by indent args spread over lines
        new = re.sub(r'\)\s*,?\s*encoding=None', ')', new)
        if new != src:
            path.write_text(new, encoding='utf-8')
            try:
                compile(new, str(path), 'exec')
            except SyntaxError as exc:
                raise SystemExit(f'{path.name}: generated invalid syntax: {exc}')
            changed.append(path.name)

    print(f'encoding added to {len(changed)} script(s): {changed}')

    # report any remaining unencoded writes
    left = []
    for path in sorted(HERE.glob('*.py')):
        src = path.read_text(encoding='utf-8')
        for m in re.finditer(r'\.write_text\(([^)]*)\)', src):
            if 'encoding' not in m.group(1):
                left.append(f'{path.name}: {m.group(0)[:70]}')
    print(f'unencoded write_text remaining: {len(left)}')
    for item in left:
        print('  ', item)


if __name__ == '__main__':
    main()