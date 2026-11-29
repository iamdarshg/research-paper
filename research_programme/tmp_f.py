p="tmp_docs.py"
s=open(p,encoding="utf-8").read()
s=s.replace('ROOT = os.path.dirname(HERE)','ROOT = HERE  # the doc lives beside this script, in research_programme/')
open(p,"w",encoding="utf-8").write(s)
print("fixed ROOT")
