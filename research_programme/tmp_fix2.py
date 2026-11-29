p="gd/sec_desc_topo.py"
s=open(p,encoding="utf-8").read()

s = s.replace(
 '        "The shipped suite is identical in $100\\\\%$ of all"\n'
 '        f"${total}$ samples. The topology-aware suite moves in",\n'
 '        f"${pct_id:.0f}\\\\%$ of identity cases and ${pct_rm:.0f}\\\\%$ of removal cases: exactly the",\n',
 '        "The shipped suite is identical in $100\\\\%$ of all"\n'
 '        f" ${total}$ samples. The topology-aware suite moves in",\n'
 '        f" {n_id} of ${n_id}$ identity cases and in ${n_rm}$ of ${n_rm}$ removal cases: exactly the",\n'
)

s = s.replace(
 '        "correlations. This is the one place in the paper where a proposed fix passes the test",\n'
 '        "we set for it.",\n',
 '        "correlations. Together with the joint gate of \\\\S\\\\ref{sec:results:repair}, these are",\n'
 '        "the two places where a fix we propose survives the test we set for it; everywhere",\n'
 '        "else we report a defect.",\n'
)

# blank line before the anchor so the paragraph does not run into the next subsection
s = s.replace('    block = build_paragraph(load())',
              '    block = build_paragraph(load()).rstrip("\\n") + "\\n\\n"')
open(p,"w",encoding="utf-8").write(s)
print("patched")
