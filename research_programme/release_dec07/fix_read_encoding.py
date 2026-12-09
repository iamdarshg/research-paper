"""Give every text read an explicit UTF-8 encoding.

Round 129 fixed unencoded *writes*. Reads are the mirror risk: a script that reads a
file without an encoding uses the platform default, which on Windows may be cp1252. It
passes today only because the files it happens to read are ASCII; one en-dash in a
record or a doc changes that.

This rewrites `x.read_text()` to `x.read_text(encoding='utf-8')` and
`open(p)` / `open(p, 'r')` to carry the same, then compiles every touched file. It
refuses to proceed if any file fails to parse - the previous automated fix broke a
script by double-adding a keyword, and a fixer that can silently corrupt source is
worse than the defect.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKIP = {Path(__file__).name}

READ_TEXT = re.compile(r"\.read_text\(\)")
OPEN_READ = re.compile(r"\bopen\(([^()]*?)(\))")


def fix_reads(src: str) -> str:
    src = READ_TEXT.sub(".read_text(encoding='utf-8')", src)

    def open_fix(m):
        args, close = m.group(1), m.group(2)
        if 'encoding' in args or any(flag in args for flag in ("'rb'", '"rb"', "'wb'", '"wb"')):
            return m.group(0)
        # only plain text reads: open(path) or open(path, 'r')
        if re.search(r",\s*['\"]r['\"]\s*$", args):
            args = re.sub(r",\s*['\"]r['\"]\s*$", "", args)
        return f"open({args}, encoding='utf-8'{close}"

    return OPEN_READ.sub(open_fix, src)


def main():
    changed, failed = [], []
    for path in sorted(HERE.glob('*.py')):
        if path.name in SKIP:
            continue
        original = path.read_text(encoding='utf-8')
        if 'read_text()' not in original:
            continue
        updated = fix_reads(original)
        if updated == original:
            continue
        try:
            ast.parse(updated)
        except SyntaxError as exc:
            failed.append(f'{path.name}: {exc}')
            continue
        path.write_text(updated, encoding='utf-8')
        changed.append(path.name)

    print(f'updated {len(changed)} script(s)')
    if failed:
        raise SystemExit('REFUSED to write invalid syntax:\n  ' + '\n  '.join(failed))

    remaining = []
    for path in sorted(HERE.glob('*.py')):
        src = path.read_text(encoding='utf-8')
        if 'read_text()' in src:
            remaining.append(path.name)
    print(f'scripts still containing an unencoded read_text(): {remaining or "none"}')


if __name__ == '__main__':
    main()