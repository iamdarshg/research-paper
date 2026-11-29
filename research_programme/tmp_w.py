p="gd/build_paper.py"
s=open(p,encoding="utf-8").read()
old='''    # 3b. Verify every reported number against its artefact, and abort on mismatch.'''
new='''    # 3b. Verify every reported number against its artefact, and abort on mismatch.
    #     The strict verifier refuses matches that are substrings of a longer number: the
    #     first version reported a value of 0% as verified because `0\\%` occurs inside
    #     `100\\%`, which is the kind of silent pass that makes a verifier worse than none.'''
if old in s:
    s = s.replace(old, new, 1)
    print("annotated 3b")
else:
    print("3b comment not found; searching for verify call")

s = s.replace('"verify_numbers.py"', '"verify_numbers_strict.py"')
open(p,"w",encoding="utf-8").write(s)
print("verify_numbers_strict wired:", '"verify_numbers_strict.py"' in s)
print("old verifier still referenced:", s.count('"verify_numbers.py"'))
