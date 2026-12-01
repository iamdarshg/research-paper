"""Fix two defects in the roster patch.

(1) The assert on the previous line already carried a message, so appending mine produced a
    three-argument assert: SyntaxError. Replace the whole statement instead of prefixing it.

(2) `{roster_rows}` inside the document template is an f-string substitution field, and the
    variable is not bound until after the f-string is built -- that is a NameError at run time,
    not a placeholder. The rest of this file uses @@NAME@@ for exactly this reason. Use that.
"""
import io
import os

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, "make_acceptance.py")

src = io.open(P, encoding="utf-8", newline="").read()
NL = "\r\n" if "\r\n" in src else "\n"
s = src.replace("\r\n", "\n")

BAD = ('    assert "{roster_rows}" not in doc, "the review roster placeholder survived into the '
       'document", "unsubstituted disposition count"\n')
GOOD = ('    assert "@@ROSTER@@" not in doc, "the review roster placeholder survived into the '
        'document"\n')
assert s.count(BAD) == 1, s.count(BAD)
s = s.replace(BAD, GOOD, 1)

# Roster goes through the @@NAME@@ channel like every other generated value.
assert s.count("doc = doc.replace(\"{roster_rows}\", roster_rows)") == 1
s = s.replace("doc = doc.replace(\"{roster_rows}\", roster_rows)",
              "doc = doc.replace(\"@@ROSTER@@\", roster_rows)", 1)

assert s.count("\n{roster_rows}\n") == 1, s.count("\n{roster_rows}\n")
s = s.replace("\n{roster_rows}\n", "\n@@ROSTER@@\n", 1)

io.open(P, "w", encoding="utf-8", newline="").write(s.replace("\n", NL))

import py_compile

py_compile.compile(P, doraise=True)
print("assert fixed, roster placeholder now @@ROSTER@@, compiles clean")