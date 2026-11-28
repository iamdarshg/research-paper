import json
V=json.load(open("data/_priorart_verify.json",encoding="utf-8"))
NOTE=("Verified via arXiv API on 2026-11-28; arXiv id, title and author list read back "
      "from the API response.")
keys={
 "2412.18696":"jignasu2024stitch",
 "1904.13210":"behandish2019topological",
 "2506.11430":"guo2025autoconnect",
 "2511.20587":"kadry2025anatomica",
 "2401.17603":"hu2024topologyaware",
 "2505.14521":"li2025sparc3d",
}
blocks=[]
for aid,key in keys.items():
    v=V[aid]
    au=" and ".join(v["authors"])
    blocks.append(
f"""@article{{{key},
  author       = {{{au}}},
  title        = {{{v['title']}}},
  year         = {{{v['published'][:4]}}},
  eprint       = {{{aid}}},
  archivePrefix= {{arXiv}},
  journal      = {{arXiv preprint}},
  note         = {{{NOTE}}},
}}
""")
s=open("manuscript/refs.bib",encoding="utf-8").read()
add="\n% --- prior art on topological validity, added in response to reviewer finding C3 ---\n"+"\n".join(blocks)
open("manuscript/refs.bib","w",encoding="utf-8").write(s+add)
print("appended",len(blocks),"entries")
for k in keys.values(): print("  ",k)
