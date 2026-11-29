p="tmp_mut_topo.py"
s=open(p,encoding="utf-8").read()
s=s.replace('"test_suite_is_exactly_silent_when_projection_is_the_identity",',
            '"test_suite_responds_on_every_removal_case",')
open(p,"w",encoding="utf-8").write(s)
print("retargeted mutation 2")
