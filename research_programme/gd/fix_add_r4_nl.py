"""Normalise make_acceptance.py to LF while patching, then convert back to CRLF on write.

The clean fix for the CRLF anchor trap: read the target, remember its convention, normalise the
working copy to LF, do every string operation in LF space (where my literals are correct), then
translate back on write. No anchor needs to know about newlines, and no literal needs "\\r\\n"
sprinkled through it.

This rewrites the tail of add_r4_table.py to use that approach.
"""
import io
import os

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.join(HERE, "add_r4_table.py")

s = io.open(GEN, encoding="utf-8", newline="").read()

# 1. Normalise on read and remember the convention.
OLD_READ = '''s = io.open(P, encoding="utf-8", newline="").read()
NL = "\\r\\n" if "\\r\\n" in s else "\\n"'''
NEW_READ = '''s = io.open(P, encoding="utf-8", newline="").read()
NL = "\\r\\n" if "\\r\\n" in s else "\\n"
# Work in LF space, so no anchor has to embed the file's line ending; convert back on write.
s = s.replace("\\r\\n", "\\n")'''
if OLD_READ in s:
    s = s.replace(OLD_READ, NEW_READ, 1)
elif NEW_READ in s:
    pass
else:
    raise SystemExit("read anchor not found")

# 2. Write back in the file's own convention.
OLD_WRITE = '''io.open(P, "w", encoding="utf-8", newline="").write(s)'''
NEW_WRITE = '''io.open(P, "w", encoding="utf-8", newline="").write(s.replace("\\n", NL))'''
assert s.count(OLD_WRITE) == 1, s.count(OLD_WRITE)
s = s.replace(OLD_WRITE, NEW_WRITE, 1)

# 3. The block join must produce LF, since the whole working copy is LF now.
OLD_JOIN = 'block = NL.join(lines)'
NEW_JOIN = 'block = "\\n".join(lines)'
assert s.count(OLD_JOIN) == 1, s.count(OLD_JOIN)
s = s.replace(OLD_JOIN, NEW_JOIN, 1)

io.open(GEN, "w", encoding="utf-8", newline="").write(s)
print("add_r4_table.py now normalises to LF and restores the original convention on write")
