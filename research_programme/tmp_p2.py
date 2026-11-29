p="tmp_mut_topo.py"
s=open(p,encoding="utf-8").read()
s=s.replace('            src = original.decode("utf-8")',
            '            # The repository checks out CRLF (core.autocrlf=true), so anchors written\n'
            '            # with bare LF never match.  Normalise before searching and re-encode after.\n'
            '            src = original.decode("utf-8").replace("\\r\\n", "\\n")')
s=s.replace('            TARGET.write_text(src.replace(old, new, 1), encoding="utf-8")',
            '            mutated = src.replace(old, new, 1)\n'
            '            TARGET.write_bytes(mutated.replace("\\n", "\\r\\n").encode("utf-8"))')
open(p,"w",encoding="utf-8").write(s)
print("patched mutation script")
