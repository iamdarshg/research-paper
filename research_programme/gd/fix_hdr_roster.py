"""Make the acceptance document's header read the review tables instead of naming them.

The header said "revised after four adversarial reviews: A (4), B (20) and C (10). All
thirty-four are dispositioned below." Three things were typed there and all three are wrong: the
list omits reviewer 4, the word "and" is left where a series of four needs a comma, and
"thirty-four" is now 49. It also hard-codes each report's finding count, which is the number the
tables already carry.

Rewritten so each report and its count is derived from the parsed rows, with the same
"no placeholder survives" guarantee the rest of the document uses.
"""
import io
import os

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, "make_acceptance.py")

src = io.open(P, encoding="utf-8", newline="").read()
NL = "\r\n" if "\r\n" in src else "\n"
s = src.replace("\r\n", "\n")

OLD = (
    "**Date.** 2026-11-29, revised after four adversarial reviews: `REVIEWER_FINDINGS_1.md` "
    "(4 critical findings, C1--C4), `REVIEWER_FINDINGS_2.md` (20 findings, F1--F20) and "
    "`REVIEWER_FINDINGS_3.md` (10 findings, N1--N10). All thirty-four are dispositioned below. "
    "**Branch.** `research/identifiability-gap`."
)
NEW = (
    "**Date.** 2026-11-29, revised after four adversarial reviews, each of which is a separate "
    "file with its own findings and each of which is dispositioned below. **Branch.** "
    "`research/identifiability-gap`."
)
if OLD in s:
    s = s.replace(OLD, NEW, 1)
elif NEW in s:
    pass
else:
    raise SystemExit("header anchor not found; the typed sentence has changed shape again")

# Emit the per-review roster from the parsed rows, right before the completion checklist, so the
# counts cannot disagree with the tables they describe.
ANCHOR = "## Completion checklist"
assert s.count(ANCHOR) == 1, s.count(ANCHOR)

ROSTER = '''## Review roster

Parsed from the four disposition tables above, not typed. Each report, its finding count and the
id range it covers.

{roster_rows}

'''
assert ROSTER not in s
s = s.replace(ANCHOR, ROSTER + ANCHOR, 1)

# Build the roster text at generation time, after the tables have been parsed.
OLD_POST = '''    assert n_fixed + n_withdrawn + n_narrowed + n_open == n_findings
'''
NEW_POST = '''    assert n_fixed + n_withdrawn + n_narrowed + n_open == n_findings

    # The roster paragraph is assembled from the same parsed rows, so a finding added to a
    # table appears in the roster without anyone editing this file twice.
    _reports = [
        ("REVIEWER_FINDINGS_1.md", r1),
        ("REVIEWER_FINDINGS_2.md", r2),
        ("REVIEWER_FINDINGS_3.md", r3),
        ("REVIEWER_FINDINGS_FINAL.md", r4),
    ]
    _roster = []
    for _fn, _rows in _reports:
        if not _rows:
            raise SystemExit("no findings parsed for %s; refusing to emit a roster that skips it"
                             % _fn)
        _ids = [rw[0] for rw in _rows]
        _roster.append("| `%s` | %d | %s -- %s |" % (_fn, len(_rows), _ids[0], _ids[-1]))
    roster_rows = ("| report | findings | ids |\\n|---|---|---|\\n" + "\\n".join(_roster))
    _sum = sum(len(rw) for _fn, rw in _reports)
    assert _sum == n_findings, (_sum, n_findings)
    doc = doc.replace("{roster_rows}", roster_rows)
'''
assert s.count(OLD_POST) == 1, s.count(OLD_POST)
s = s.replace(OLD_POST, NEW_POST, 1)

# The roster is inserted into the template before substitution, so it must not be re-formatted by
# the f-string. Guard it: the placeholder must be gone when the document is written.
OLD_TAIL = '''    assert "@@N_" not in doc'''
NEW_TAIL = '''    assert "@@N_" not in doc
    assert "{roster_rows}" not in doc, "the review roster placeholder survived into the document"'''
if s.count(OLD_TAIL) == 1:
    s = s.replace(OLD_TAIL, NEW_TAIL, 1)

io.open(P, "w", encoding="utf-8", newline="").write(s.replace("\n", NL))

import py_compile

py_compile.compile(P, doraise=True)
print("header de-typed, roster added, compiles clean")