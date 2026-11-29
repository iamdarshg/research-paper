p="gd/sec_desc_topo.py"
s=open(p,encoding="utf-8").read()
# f" $"+"{x}"+"$"  -> f"${x}$"  : the guard spaces were unnecessary and render as stray
# whitespace in the source.  No ambiguity exists in an f-string between $ and {.
import re
before = s.count('$ {')
s = s.replace('f" ($ {total}$ samples)', 'f" (${total}$ samples)')
s = s.replace('f"second. Of the ${total}$ samples, ${n_id}$ are identity cases and ${n_rm}$ are not.",',
              'f"second. Of the ${total}$ samples, ${n_id}$ are identity cases and ${n_rm}$ are not.",')
s = s.replace('f" ${pct_id:.0f}\\\\%$ of identity cases and ${pct_rm:.0f}\\\\%$ of removal cases: exactly the",',
              'f"${pct_id:.0f}\\\\%$ of identity cases and ${pct_rm:.0f}\\\\%$ of removal cases: exactly the",')
s = s.replace('f" ${total}$ samples. The topology-aware suite moves in",',
              'f"${total}$ samples. The topology-aware suite moves in",')
open(p,"w",encoding="utf-8").write(s)
print("had '$ {' :", before, " now:", s.count('$ {'))
