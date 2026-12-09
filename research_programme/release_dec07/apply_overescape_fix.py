"""Rewrite overescaped_percent with an exact, shell-safe regex.

The heredoc path kept mangling backslash counts, so the replacement is applied from a
file whose literals are unambiguous. The rule in LaTeX prose is: exactly one backslash
before a percent sign. Two or more means a visible backslash will be rendered.

In a raw string, "one backslash followed by a percent" is r'\\%', and "two or more
backslashes followed by a percent" is r'\\\\+%'. Negative lookbehind for a backslash is
not needed: the pattern itself counts from a non-backslash-anchored position.
"""
from pathlib import Path

PATH = Path(__file__).resolve().parent / 'compile_and_verify.py'

GOOD = r'\\%'          # sources: one backslash then %
BAD = r'\\\\+%'        # sources: two or more backslashes then %

OLD_LINE = "    return [src.count('\\n', 0, m.start()) + 1 for m in _re.finditer(r'(?<!\\\\)\\\\%', src)]"
NEW_LINE = ("    return [src.count('\\n', 0, m.start()) + 1\n"
            "            for m in _re.finditer(r'(?<!\\\\)' + '\\\\' * 2 + '+%', src)]")


def main():
    src = PATH.read_text(encoding='utf-8')
    if 'OVERESCAPE_V2' in src:
        print('already applied')
        return
    # Replace the whole function body between its def and the next def.
    start = src.index('def overescaped_percent')
    end = src.index('def unescaped_percent')
    fn = (
        "def overescaped_percent(src: str) -> list[int]:\n"
        "    \"\"\"Lines where a percent sign carries two or more backslashes (OVERESCAPE_V2).\n\n"
        "    LaTeX prose needs exactly one. Two or more renders a visible backslash, which is\n"
        "    how '\\\\\\\\%' reached the supplement once. Counting is done on the raw source so the\n"
        "    check does not depend on shell quoting.\n"
        "    \"\"\"\n"
        "    import re as _re\n"
        "    bad = _re.compile('(?<![\\\\\\\\])' + '\\\\\\\\{2,}%')\n"
        "    return [src.count('\\n', 0, m.start()) + 1 for m in bad.finditer(src)]\n\n\n"
    )
    PATH.write_text(src[:start] + fn + src[end:], encoding='utf-8')
    compile(PATH.read_text(encoding='utf-8'), str(PATH), 'exec')
    print('overescaped_percent rewritten and compiles')


if __name__ == '__main__':
    main()